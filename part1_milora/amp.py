"""Picks the 16-bit number format for the GPU.

bf16 on GPUs that support it (A40, A100, RTX 30xx/40xx): no loss scaling needed.
fp16 on older GPUs (T4). None on CPU (full 32-bit).
"""
import torch


def amp_dtype(precision: str = "auto"):
    if precision == "fp32" or not torch.cuda.is_available():
        return None
    if precision == "bf16" or (precision == "auto" and torch.cuda.is_bf16_supported()):
        return torch.bfloat16
    return torch.float16


def autocast(precision: str = "auto"):
    dt = amp_dtype(precision)
    return torch.autocast("cuda", dtype=dt or torch.float16, enabled=dt is not None)
