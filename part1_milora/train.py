"""Model loading and the fp16 training loop (free-Colab T4 friendly).

Master weights are kept in fp32 and the forward pass runs under fp16 autocast
with a GradScaler: stable on a T4 (no bf16) and the 256M model fits easily.
"""
from __future__ import annotations

import json
import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoProcessor, get_cosine_schedule_with_warmup

try:
    from transformers import AutoModelForImageTextToText as _AutoVLM
except ImportError:  # older transformers
    from transformers import AutoModelForVision2Seq as _AutoVLM

from data import TrainCollator
from milora import build_peft_model, trainable_state_dict, load_trainable_state_dict


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_processor(cfg):
    return AutoProcessor.from_pretrained(cfg.model_id, size={"longest_edge": cfg.image_longest_edge})


def load_base_model(cfg, dtype=torch.float32):
    try:
        model = _AutoVLM.from_pretrained(cfg.model_id, dtype=dtype)
    except TypeError:  # transformers < 4.56 only knows torch_dtype
        model = _AutoVLM.from_pretrained(cfg.model_id, torch_dtype=dtype)
    return model.to(device())


def build_model(cfg):
    """Base model (fp32) + LoRA with the chosen initialisation."""
    set_seed(cfg.seed)                      # LoRA's random A init depends on it
    model = load_base_model(cfg, torch.float32)
    model = build_peft_model(model, cfg)
    return model


def load_trained(cfg):
    """Rebuild the adapted model of a finished run from its saved LoRA tensors."""
    model = build_model(cfg)
    sd = torch.load(os.path.join(cfg.run_dir, "adapter.pt"), map_location="cpu")
    load_trainable_state_dict(model, sd)
    model.eval()
    return model


def train(cfg, train_ds, processor, log_every: int = 10):
    """Fine-tune one configuration. Skips if the run already finished."""
    os.makedirs(cfg.run_dir, exist_ok=True)
    done_flag = os.path.join(cfg.run_dir, "adapter.pt")
    if os.path.exists(done_flag):
        print(f"[train] {cfg.run_name} already trained - loading")
        return load_trained(cfg)

    cfg.save(os.path.join(cfg.run_dir, "config.json"))
    model = build_model(cfg)
    model.print_trainable_parameters()
    dev = device()

    g = torch.Generator().manual_seed(cfg.seed)
    dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, generator=g,
                    collate_fn=TrainCollator(processor), num_workers=cfg.num_workers)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_steps = math.ceil(len(dl) * cfg.epochs / cfg.grad_accum)
    sched = get_cosine_schedule_with_warmup(opt, int(cfg.warmup_ratio * total_steps), total_steps)
    use_amp = cfg.fp16 and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model.train()
    log, step, t0 = [], 0, time.time()
    running = 0.0
    for epoch in range(cfg.epochs):
        for i, batch in enumerate(dl):
            batch = {k: v.to(dev) for k, v in batch.items()}
            with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss / cfg.grad_accum
            scaler.scale(loss).backward()
            running += loss.item()
            if (i + 1) % cfg.grad_accum == 0 or (i + 1) == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % log_every == 0 or step == total_steps:
                    log.append({"step": step, "epoch": epoch, "loss": running,
                                "lr": sched.get_last_lr()[0], "time_s": time.time() - t0})
                    print(f"[train] {cfg.run_name} step {step}/{total_steps} loss {running:.4f}")
                if not math.isfinite(running):
                    raise FloatingPointError("NaN/inf loss - lower cfg.lr")
                running = 0.0

    model.eval()
    with open(os.path.join(cfg.run_dir, "train_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    torch.save(trainable_state_dict(model), done_flag)
    print(f"[train] {cfg.run_name} done in {(time.time() - t0) / 60:.1f} min")
    return model


@torch.no_grad()
def check_identity_at_init(cfg, processor, example) -> float:
    """Max |logit difference| between the base model and the freshly initialised
    adapted model (eval mode, so no dropout). Should be ~1e-4 or less in fp32
    for pissa/milora/random (W_res + BA == W) and exactly 0 for lora (B = 0)."""
    from data import EvalCollator, move
    dev = device()
    base = load_base_model(cfg, torch.float32).eval()
    adapted = build_model(cfg).eval()
    batch = move(EvalCollator(processor)([example]), dev)
    a = base(**batch).logits
    b = adapted(**batch).logits
    diff = (a - b).abs().max().item()
    del base, adapted
    torch.cuda.empty_cache()
    return diff
