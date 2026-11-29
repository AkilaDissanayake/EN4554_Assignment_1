"""Loading the model and training it.

The model's own weights are kept in 32-bit for accuracy.
The heavy maths runs in 16-bit for speed: bf16 on an A40,
or fp16 with "loss scaling" on older GPUs such as a T4.
(Loss scaling stops very small fp16 numbers from turning into zero.)
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoProcessor, get_cosine_schedule_with_warmup

# Newer transformers versions renamed the class for image + text models.
try:
    from transformers import AutoModelForImageTextToText as _AutoVLM
except ImportError:  # older transformers
    from transformers import AutoModelForVision2Seq as _AutoVLM

from data import TrainCollator
from amp import amp_dtype, autocast
from milora import build_peft_model, trainable_state_dict, load_trainable_state_dict


def set_seed(seed: int):
    """Fix every random number generator, so a run can be repeated exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    """The GPU if there is one, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_processor(cfg):
    """The processor turns an image + text into model inputs.

    `longest_edge` sets the image size. SmolVLM cuts big images into 512-pixel
    tiles, so a smaller size means fewer tiles and faster runs.
    """
    return AutoProcessor.from_pretrained(cfg.model_id, size={"longest_edge": cfg.image_longest_edge})


def load_base_model(cfg, dtype=torch.float32):
    """The original SmolVLM model, with no adapters, on the GPU."""
    try:
        model = _AutoVLM.from_pretrained(cfg.model_id, dtype=dtype)
    except TypeError:  # transformers < 4.56 only knows the older name `torch_dtype`
        model = _AutoVLM.from_pretrained(cfg.model_id, torch_dtype=dtype)
    return model.to(device())


def build_model(cfg, base=None):
    """The original model (32-bit) plus adapters, started the way cfg.method says.

    If `base` (an already loaded original model) is given, a copy of it is used
    instead of loading from disk again. Loading from RunPod's network disk is slow.
    """
    set_seed(cfg.seed)                      # normal LoRA's random start depends on the seed
    model = copy.deepcopy(base) if base is not None else load_base_model(cfg, torch.float32)
    model = build_peft_model(model, cfg)
    return model


def load_trained(cfg):
    """Rebuild a finished run: build the model again, then load its saved adapters."""
    model = build_model(cfg)
    sd = torch.load(os.path.join(cfg.run_dir, "adapter.pt"), map_location="cpu")
    load_trainable_state_dict(model, sd)
    model.eval()
    return model


def train(cfg, train_ds, processor, log_every: int = 10):
    """Train one setting and save its adapters to cfg.run_dir/adapter.pt.

    If adapter.pt already exists, the run is not trained again. It is just loaded.
    """
    os.makedirs(cfg.run_dir, exist_ok=True)
    done_flag = os.path.join(cfg.run_dir, "adapter.pt")
    if os.path.exists(done_flag):
        print(f"[train] {cfg.run_name} already trained - loading")
        return load_trained(cfg)

    cfg.save(os.path.join(cfg.run_dir, "config.json"))   # keep a record of the settings
    model = build_model(cfg)
    model.print_trainable_parameters()
    dev = device()

    # Shuffle the training examples in an order fixed by the seed.
    g = torch.Generator().manual_seed(cfg.seed)
    dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, generator=g,
                    collate_fn=TrainCollator(processor), num_workers=cfg.num_workers)

    # Only the adapter tensors are trained. Everything else stays frozen.
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    # One optimiser step happens every `grad_accum` batches.
    total_steps = math.ceil(len(dl) * cfg.epochs / cfg.grad_accum)
    # Learning rate: rises for the first few steps (warm-up), then slowly falls to zero.
    sched = get_cosine_schedule_with_warmup(opt, int(cfg.warmup_ratio * total_steps), total_steps)
    # Loss scaling is only needed for fp16. With bf16 or 32-bit it is switched off.
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype(cfg.precision) == torch.float16)

    model.train()
    log, step, t0 = [], 0, time.time()
    running = 0.0                           # loss summed over the batches of one step
    for epoch in range(cfg.epochs):
        for i, batch in enumerate(dl):
            batch = {k: v.to(dev) for k, v in batch.items()}
            with autocast(cfg.precision):
                # Divide so that `grad_accum` small batches add up to one big batch.
                loss = model(**batch).loss / cfg.grad_accum
            scaler.scale(loss).backward()
            running += loss.item()
            # Update the weights every `grad_accum` batches (and after the last batch).
            if (i + 1) % cfg.grad_accum == 0 or (i + 1) == len(dl):
                scaler.unscale_(opt)
                # Cap very large updates so training stays stable.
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
                # Stop early if the loss broke (usually the learning rate is too high).
                if not math.isfinite(running):
                    raise FloatingPointError("NaN/inf loss - lower cfg.lr")
                running = 0.0

    model.eval()
    with open(os.path.join(cfg.run_dir, "train_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    # Saved last, so its presence means "this run finished training".
    torch.save(trainable_state_dict(model), done_flag)
    print(f"[train] {cfg.run_name} done in {(time.time() - t0) / 60:.1f} min")
    return model


@torch.no_grad()
def check_identity_at_init(cfg, processor, example, base=None) -> float:
    """Check that adding the adapter does not change the model before training.

    Runs one example through the original model and through the model with fresh
    adapters, and returns the biggest difference in their outputs.
    - Normal LoRA: exactly 0, because B starts at zero.
    - PiSSA / MiLoRA / random: about 0.0001 or less (tiny rounding differences),
      because frozen weight + adapter = original weight.

    Pass `base` (the original model in 32-bit) to avoid loading it from disk again.
    """
    from data import EvalCollator, move
    dev = device()
    own_base = base is None
    if own_base:
        base = load_base_model(cfg, torch.float32)
    base.eval()
    adapted = build_model(cfg, base=base).eval()   # eval mode switches dropout off
    batch = move(EvalCollator(processor)([example]), dev)
    a = base(**batch).logits
    b = adapted(**batch).logits
    diff = (a - b).abs().max().item()
    del adapted
    if own_base:
        del base
    torch.cuda.empty_cache()
    return diff
