"""SVD-based LoRA initialisation: MiLoRA, PiSSA and a random-subspace control.

MiLoRA (Wang et al., NAACL 2025), Sec. 3:
    W = U S V^T  =  W_p (top m-r components, frozen)  +  W_m (bottom r components)
    W_m = (U_m sqrt(S_m)) (sqrt(S_m) V_m^T) = B A
The LoRA factors are initialised with B, A and the frozen base weight is replaced
by the residual W - scale * B A, so the model output is unchanged at step 0.

Implementation: wrap the model with ordinary peft LoRA, then overwrite every
LoRA layer's A, B and base weight in place. PiSSA ("pissa") and the random
control ("random", paper Table 6) use exactly the same code path with a
different choice of singular indices, which keeps the comparison fair.

Note on reloading: W_m = U_m S_m V_m^T is unique (independent of SVD sign
choices), so re-running `init_svd_adapters` with the same method and seed
reproduces the same residual base weight. Saved checkpoints therefore only
need the trainable LoRA tensors.
"""
from __future__ import annotations

import math
import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer


def build_peft_model(model, cfg):
    """Wrap `model` with LoRA on cfg.target_modules and apply the chosen init."""
    lcfg = LoraConfig(
        r=cfg.rank,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        target_modules=cfg.target_modules,
        bias="none",
        init_lora_weights=True,          # LoRA default; overwritten below for SVD methods
    )
    model = get_peft_model(model, lcfg)
    if cfg.method != "lora":
        init_svd_adapters(model, cfg.method, seed=cfg.seed)
    return model


def select_indices(n_sv: int, r: int, method: str, generator: torch.Generator) -> torch.Tensor:
    """Indices of the singular components (descending order) used for init."""
    if r > n_sv:
        raise ValueError(f"rank {r} > number of singular values {n_sv}")
    if method == "pissa":
        return torch.arange(0, r)
    if method == "milora":
        return torch.arange(n_sv - r, n_sv)
    if method == "random":
        return torch.randperm(n_sv, generator=generator)[:r].sort().values
    raise ValueError(method)


@torch.no_grad()
def init_svd_adapters(model, method: str, seed: int = 0, adapter: str = "default") -> dict:
    """Overwrite A, B and the base weight of every LoRA layer. Returns per-layer stats."""
    gen = torch.Generator().manual_seed(seed)
    stats = {}
    for name, module in model.named_modules():
        if not isinstance(module, LoraLayer) or adapter not in module.lora_A:
            continue
        base = module.get_base_layer()
        W = base.weight                               # (out, in)
        dtype, device = W.dtype, W.device
        r = module.r[adapter]
        scale = module.scaling[adapter]               # alpha / r

        U, S, Vh = torch.linalg.svd(W.detach().float().cpu(), full_matrices=False)
        idx = select_indices(S.numel(), r, method, gen)
        s_sqrt = S[idx].sqrt() / math.sqrt(scale)     # so that scale * B A == W_sub
        B = U[:, idx] * s_sqrt                        # (out, r)
        A = s_sqrt[:, None] * Vh[idx, :]              # (r, in)

        module.lora_A[adapter].weight.data.copy_(A.to(module.lora_A[adapter].weight.dtype))
        module.lora_B[adapter].weight.data.copy_(B.to(module.lora_B[adapter].weight.dtype))
        W_sub = scale * (B @ A)
        base.weight.data.copy_((W.detach().float().cpu() - W_sub).to(dtype).to(device))

        stats[name] = {
            "shape": tuple(W.shape),
            "sv_used_mean": S[idx].mean().item(),
            "sv_all_mean": S.mean().item(),
            "energy_frac": (S[idx] ** 2).sum().item() / (S ** 2).sum().item(),
        }
    if not stats:
        raise RuntimeError("No LoRA layers found - check target_modules")
    return stats


def summarize_init(stats: dict) -> dict:
    """Average fraction of each weight's spectral energy placed in the adapter."""
    fr = [v["energy_frac"] for v in stats.values()]
    return {"n_layers": len(fr), "mean_energy_frac": sum(fr) / len(fr),
            "max_energy_frac": max(fr), "min_energy_frac": min(fr)}


# ----------------------------------------------------------------------------
# Saving / loading only the trainable tensors
# ----------------------------------------------------------------------------
def trainable_state_dict(model) -> dict:
    return {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}


def load_trainable_state_dict(model, sd: dict):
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
    """W_eff = W_base(current) + scale * B A for every LoRA layer (fp32, cpu)."""
    out = {}
    for name, module in model.named_modules():
        if isinstance(module, LoraLayer) and adapter in module.lora_A:
            W = module.get_base_layer().weight.float().cpu()
            A = module.lora_A[adapter].weight.float().cpu()
            B = module.lora_B[adapter].weight.float().cpu()
            out[name] = W + module.scaling[adapter] * (B @ A)
    return out
