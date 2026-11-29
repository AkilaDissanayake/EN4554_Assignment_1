"""Sets up the adapter for each method: LoRA, PiSSA, MiLoRA or random.

Background
----------
LoRA adds a small trainable update B @ A next to each frozen weight matrix W.
Normal LoRA starts with A random and B = 0, so the update starts at zero.

The other three methods start the adapter from a piece of W itself.
We split W with an SVD (a standard way to break a matrix into ranked directions):

    W = U S V^T        S holds the "strength" of each direction, largest first

    PiSSA  : the adapter starts with the r strongest directions
    MiLoRA : the adapter starts with the r weakest directions   (the paper)
    random : the adapter starts with r randomly picked directions (a fair check, paper Table 6)

The chosen piece W_sub is moved out of W and into the adapter:

    frozen weight  <-  W - W_sub
    adapter B @ A  =   W_sub

So frozen weight + adapter = W exactly, and the model gives the same output
before training. Only the starting point of the adapter differs.

How the code does it
--------------------
1. Wrap the model with the normal peft LoRA library.
2. For every adapted layer, overwrite A, B and the frozen weight as above.
All three SVD methods share this code. Only the chosen directions differ,
which keeps the comparison fair.

Saving
------
W_sub does not depend on the SVD's random sign choices, so running the set-up
again with the same method and seed gives the same frozen weight. A saved run
therefore only needs to store the small adapter tensors.
"""
from __future__ import annotations

import math
import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer


def build_peft_model(model, cfg):
    """Add LoRA adapters to `model` and start them the way cfg.method says."""
    lcfg = LoraConfig(
        r=cfg.rank,                      # size of the adapter
        lora_alpha=cfg.alpha,            # the adapter's output is scaled by alpha / r
        lora_dropout=cfg.dropout,
        target_modules=cfg.target_modules,  # which layers get an adapter (see config.py)
        bias="none",
        init_lora_weights=True,          # normal LoRA start; replaced below for the SVD methods
    )
    model = get_peft_model(model, lcfg)
    if cfg.method != "lora":
        init_svd_adapters(model, cfg.method, seed=cfg.seed)
    return model


def select_indices(n_sv: int, r: int, method: str, generator: torch.Generator) -> torch.Tensor:
    """Which r directions to give the adapter.

    Directions are numbered from strongest (0) to weakest (n_sv - 1).
    """
    if r > n_sv:
        raise ValueError(f"rank {r} > number of singular values {n_sv}")
    if method == "pissa":
        return torch.arange(0, r)                    # the r strongest
    if method == "milora":
        return torch.arange(n_sv - r, n_sv)          # the r weakest
    if method == "random":
        return torch.randperm(n_sv, generator=generator)[:r].sort().values  # r at random
    raise ValueError(method)


@torch.no_grad()
def init_svd_adapters(model, method: str, seed: int = 0, adapter: str = "default") -> dict:
    """Start every adapter from a piece of its weight matrix (see the top of this file).

    Returns a few numbers per layer, e.g. what share of the weight went into the adapter.
    """
    gen = torch.Generator().manual_seed(seed)        # only used by the "random" method
    stats = {}
    for name, module in model.named_modules():
        # Skip everything that is not an adapted layer.
        if not isinstance(module, LoraLayer) or adapter not in module.lora_A:
            continue
        base = module.get_base_layer()
        W = base.weight                               # shape (out, in)
        dtype, device = W.dtype, W.device
        r = module.r[adapter]
        scale = module.scaling[adapter]               # alpha / r, applied to B @ A in the forward pass

        # Split W into ranked directions. Done in 32-bit for accuracy,
        # on the GPU if the model is there (much faster than the CPU).
        Wf = W.detach().float()
        U, S, Vh = torch.linalg.svd(Wf, full_matrices=False)
        idx = select_indices(S.numel(), r, method, gen).to(S.device)

        # Share each direction's strength equally between B and A,
        # and divide out `scale` so that scale * (B @ A) equals the chosen piece exactly.
        s_sqrt = S[idx].sqrt() / math.sqrt(scale)
        B = U[:, idx] * s_sqrt                        # shape (out, r)
        A = s_sqrt[:, None] * Vh[idx, :]              # shape (r, in)

        module.lora_A[adapter].weight.data.copy_(A.to(module.lora_A[adapter].weight.dtype))
        module.lora_B[adapter].weight.data.copy_(B.to(module.lora_B[adapter].weight.dtype))

        # Remove the chosen piece from the frozen weight, so frozen + adapter = W.
        W_sub = scale * (B @ A)
        base.weight.data.copy_((Wf - W_sub).to(dtype).to(device))

        stats[name] = {
            "shape": tuple(W.shape),
            "sv_used_mean": S[idx].mean().item(),     # average strength of the chosen directions
            "sv_all_mean": S.mean().item(),           # average strength of all directions
            # share of the weight's total "energy" (sum of squared strengths) given to the adapter
            "energy_frac": (S[idx] ** 2).sum().item() / (S ** 2).sum().item(),
        }
    if not stats:
        raise RuntimeError("No LoRA layers found - check target_modules")
    return stats


def summarize_init(stats: dict) -> dict:
    """Average, largest and smallest share of each weight given to the adapter."""
    fr = [v["energy_frac"] for v in stats.values()]
    return {"n_layers": len(fr), "mean_energy_frac": sum(fr) / len(fr),
            "max_energy_frac": max(fr), "min_energy_frac": min(fr)}


# ----------------------------------------------------------------------------
# Saving and loading only the trainable adapter tensors (a few MB, not the whole model)
# ----------------------------------------------------------------------------
def trainable_state_dict(model) -> dict:
    """All tensors that were trained (the adapters), copied to the CPU."""
    return {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}


def load_trainable_state_dict(model, sd: dict):
    """Copy saved adapter tensors back into a freshly built model.

    The model must be built with the same method and seed first, so that its
    frozen weights match (see "Saving" at the top of this file).
    """
    missing = []
    params = dict(model.named_parameters())
    for k, v in sd.items():
        if k not in params:
            missing.append(k)
            continue
        params[k].data.copy_(v.to(params[k].dtype).to(params[k].device))
    if missing:
        raise KeyError(f"{len(missing)} keys not in model, e.g. {missing[:3]}")


@torch.no_grad()
def effective_weights(model, adapter: str = "default") -> dict:
    """The weight each adapted layer really uses: frozen weight + scale * (B @ A).

    Used by analysis.py to see how much each weight changed during training.
    Returned in 32-bit on the CPU.
    """
    out = {}
    for name, module in model.named_modules():
        if isinstance(module, LoraLayer) and adapter in module.lora_A:
            W = module.get_base_layer().weight.float().cpu()
            A = module.lora_A[adapter].weight.float().cpu()
            B = module.lora_B[adapter].weight.float().cpu()
            out[name] = W + module.scaling[adapter] * (B @ A)
    return out
