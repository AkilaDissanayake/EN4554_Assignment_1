"""LoRA fine-tuning with the loss on assistant turns only (tool calls + final answers).

Assistant spans are found at the string level: for every assistant message i,
render(messages[:i], add_generation_prompt=True) is a prefix of
render(messages[:i+1]); the characters in between are that assistant turn.
Tokens whose character offsets fall inside those spans get labels, all others -100.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, PeftModel

from amp import amp_dtype, autocast
from tools import TOOL_SCHEMAS


@dataclass
class TrainConfig:
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    lr: float = 2e-4
    epochs: int = 2
    batch_size: int = 8
    grad_accum: int = 1
    warmup_ratio: float = 0.05
    max_len: int = 1024
    seed: int = 42
    precision: str = "auto"      # bf16 on A40, fp16 on T4
    out_dir: str = "results/lora_adapter"


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_base(model_id, dtype=torch.float32):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    return model.to(device()).eval(), tok


def render(tok, messages, add_generation_prompt=False):
    return tok.apply_chat_template(messages, tools=TOOL_SCHEMAS, tokenize=False,
                                   add_generation_prompt=add_generation_prompt)


def encode_example(tok, messages, max_len):
    full = render(tok, messages)
    spans = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        start_txt = render(tok, messages[:i], add_generation_prompt=True)
        end_txt = render(tok, messages[:i + 1])
        assert full.startswith(start_txt) and full.startswith(end_txt), "chat template is not prefix-consistent"
        spans.append((len(start_txt), len(end_txt)))
    enc = tok(full, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=max_len)
    labels = []
    for tid, (s, e) in zip(enc["input_ids"], enc["offset_mapping"]):
        inside = any(a <= s < b for a, b in spans) and e > s
        labels.append(tid if inside else -100)
    return {"input_ids": enc["input_ids"], "labels": labels}


class Collator:
    def __init__(self, pad_id):
        self.pad = pad_id

    def __call__(self, batch):
        L = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), L), self.pad)
        lab = torch.full((len(batch), L), -100)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            lab[i, :n] = torch.tensor(b["labels"])
            att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


def train_lora(cfg: TrainConfig, train_rows, log_every=10):
    """Returns the trained PeftModel (and saves the adapter to cfg.out_dir)."""
    set_seed(cfg.seed)
    model, tok = load_base(cfg.model_id, torch.float32)
    lcfg = LoraConfig(r=cfg.rank, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout,
                      target_modules=list(cfg.target_modules), task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    data = [encode_example(tok, r["messages"], cfg.max_len) for r in train_rows]
    n_sup = sum(sum(l != -100 for l in d["labels"]) for d in data)
    print(f"[train] {len(data)} examples, mean len {np.mean([len(d['input_ids']) for d in data]):.0f} tokens, "
          f"{n_sup} supervised tokens")
    g = torch.Generator().manual_seed(cfg.seed)
    dl = DataLoader(data, batch_size=cfg.batch_size, shuffle=True, generator=g, collate_fn=Collator(tok.pad_token_id))

    dev = device()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    total = math.ceil(len(dl) * cfg.epochs / cfg.grad_accum)
    sched = get_cosine_schedule_with_warmup(opt, int(cfg.warmup_ratio * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype(cfg.precision) == torch.float16)

    model.train()
    log, step, running, t0 = [], 0, 0.0, time.time()
    for ep in range(cfg.epochs):
        for i, batch in enumerate(dl):
            batch = {k: v.to(dev) for k, v in batch.items()}
            with autocast(cfg.precision):
                loss = model(**batch).loss / cfg.grad_accum
            scaler.scale(loss).backward()
            running += loss.item()
            if (i + 1) % cfg.grad_accum == 0 or (i + 1) == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                step += 1
                if not math.isfinite(running):
                    raise FloatingPointError("NaN/inf loss - lower lr")
                if step % log_every == 0 or step == total:
                    log.append({"step": step, "epoch": ep, "loss": running, "time_s": time.time() - t0})
                    print(f"[train] step {step}/{total} loss {running:.4f}")
                running = 0.0
    model.eval()
    os.makedirs(cfg.out_dir, exist_ok=True)
    model.save_pretrained(cfg.out_dir)
    with open(os.path.join(cfg.out_dir, "train_config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)
    with open(os.path.join(cfg.out_dir, "train_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    print(f"[train] done in {(time.time() - t0) / 60:.1f} min -> {cfg.out_dir}")
    return model, tok


def load_lora(cfg: TrainConfig):
    model, tok = load_base(cfg.model_id, torch.float32)
    model = PeftModel.from_pretrained(model, cfg.out_dir).eval()
    return model, tok
