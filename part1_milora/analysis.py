"""Mechanism analysis and result aggregation.

* subspace_overlap  : vision analogue of MiLoRA Table 7 / Figure 2. For every
  adapted layer, how much does the learned update dW = W_eff - W_0 live in the
  principal (top-r) vs. minor (bottom-r) singular subspace of the original W_0?
* singular_spectra  : normalised singular-value spectra of the original weights,
  text model vs. vision encoder (bonus: are a vision encoder's minor components
  "noise" as well?).
* collect_results / summary_table / tradeoff_plot : aggregate metrics.json files.
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import torch

from milora import effective_weights

_PEFT_PREFIX = "base_model.model."


def original_weights(base_model, names) -> dict:
    """Original W_0 for the given peft module names (taken from an un-adapted model)."""
    mods = dict(base_model.named_modules())
    out = {}
    for n in names:
        key = n[len(_PEFT_PREFIX):] if n.startswith(_PEFT_PREFIX) else n
        out[n] = mods[key].weight.detach().float().cpu()
    return out


def _short(name: str) -> tuple[str, int, str]:
    tower = "vision" if "vision_model" in name else "text"
    m = re.search(r"layers\.(\d+)\.", name)
    return tower, int(m.group(1)) if m else -1, name.split(".")[-1]


@torch.no_grad()
def subspace_overlap(adapted_model, base_model, r: int, seed: int = 0) -> list[dict]:
    W_eff = effective_weights(adapted_model)
    W0 = original_weights(base_model, W_eff.keys())
    g = torch.Generator().manual_seed(seed)
    rows = []
    for name, We in W_eff.items():
        W = W0[name]
        dW = We - W
        dnorm = dW.norm().item()
        if dnorm == 0:
            continue
        Uw, Sw, Vhw = torch.linalg.svd(W, full_matrices=False)
        Ud, Sd, Vhd = torch.linalg.svd(dW, full_matrices=False)
        Ud_r, Vd_r = Ud[:, :r], Vhd[:r].T
        d = Uw.shape[1]
        # Table 7: ||U_dW^T W V_dW||_F and amplification ||dW||_F / that
        proj_W = (Ud_r.T @ W @ Vd_r).norm().item()
        # random r-dim subspace baseline for the same quantity
        Q1, _ = torch.linalg.qr(torch.randn(W.shape[0], r, generator=g))
        Q2, _ = torch.linalg.qr(torch.randn(W.shape[1], r, generator=g))
        proj_rand = (Q1.T @ W @ Q2).norm().item()
        # Figure 2: subspace similarity phi(A,B) = ||A^T B||_F^2 / r
        sim_top = ((Ud_r.T @ Uw[:, :r]).norm() ** 2 / r).item()
        sim_bottom = ((Ud_r.T @ Uw[:, d - r:]).norm() ** 2 / r).item()
        # fraction of dW energy inside W's top-r / bottom-r left subspace
        e_top = ((Uw[:, :r].T @ dW).norm() ** 2 / dnorm ** 2).item()
        e_bot = ((Uw[:, d - r:].T @ dW).norm() ** 2 / dnorm ** 2).item()
        tower, layer, mod = _short(name)
        rows.append({"name": name, "tower": tower, "layer": layer, "module": mod,
                     "dW_norm": dnorm, "W_norm": W.norm().item(),
                     "proj_W_on_dW": proj_W, "proj_W_random": proj_rand,
                     "amplification": dnorm / max(proj_W, 1e-12),
                     "sim_top": sim_top, "sim_bottom": sim_bottom, "sim_random": r / d,
                     "energy_top": e_top, "energy_bottom": e_bot})
    return rows


@torch.no_grad()
def singular_spectra(base_model, pattern: str) -> dict[str, np.ndarray]:
    rx = re.compile(pattern)
    out = {}
    for name, mod in base_model.named_modules():
        if rx.match(name) and hasattr(mod, "weight") and mod.weight.dim() == 2:
            s = torch.linalg.svdvals(mod.weight.detach().float().cpu()).numpy()
            out[name] = s / s.max()
    return out


def spectrum_stats(spectra: dict, r: int) -> list[dict]:
    """Per-layer: effective rank (entropy) and energy in the bottom-r components."""
    rows = []
    for name, s in spectra.items():
        p = s ** 2 / (s ** 2).sum()
        eff_rank = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
        tower, layer, mod = _short(name)
        rows.append({"name": name, "tower": tower, "layer": layer, "module": mod,
                     "dim": len(s), "eff_rank_frac": eff_rank / len(s),
                     "bottom_r_energy": float(p[-r:].sum()), "top_r_energy": float(p[:r].sum())})
    return rows


# ----------------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------------
def collect_results(out_root: str):
    import pandas as pd
    rows = []
    base_path = os.path.join(out_root, "base", "metrics.json")
    base = json.load(open(base_path)) if os.path.exists(base_path) else None
    for p in sorted(glob.glob(os.path.join(out_root, "runs", "*", "metrics.json"))):
        run_dir = os.path.dirname(p)
        cfg = json.load(open(os.path.join(run_dir, "config.json")))
        m = json.load(open(p))
        row = {"run": cfg["run_name"], "method": cfg["method"], "placement": cfg["placement"],
               "rank": cfg["rank"], "seed": cfg["seed"], **m}
        if base is not None:
            for k, v in base.items():
                if k.endswith("/score"):
                    row[k.replace("/score", "/delta")] = m.get(k, np.nan) - v
        rows.append(row)
    return pd.DataFrame(rows), base


def summary_table(df, cols=None):
    """mean ± std over seeds, grouped by method/placement/rank."""
    if cols is None:
        cols = [c for c in df.columns if "/" in c and not c.endswith("n_tokens")]
    g = df.groupby(["placement", "rank", "method"])[cols]
    mean, std, n = g.mean(), g.std(), g.size()
    out = mean.round(2).astype(str) + " ± " + std.round(2).fillna(0).astype(str)
    out["n_seeds"] = n
    return out


def tradeoff_plot(df, target="textvqa_val", retention=("vqav2_val", "docvqa_val"), ax=None):
    """x: target-task gain, y: mean retention change (higher-right is better)."""
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    colors = {"lora": "tab:blue", "pissa": "tab:red", "milora": "tab:green", "random": "tab:gray"}
    df = df.copy()
    df["retention_delta"] = df[[f"{r}/delta" for r in retention]].mean(1)
    for method, d in df.groupby("method"):
        ax.scatter(d[f"{target}/delta"], d["retention_delta"], label=method,
                   color=colors.get(method), alpha=0.5)
        ax.errorbar(d[f"{target}/delta"].mean(), d["retention_delta"].mean(),
                    xerr=d[f"{target}/delta"].std(), yerr=d["retention_delta"].std(),
                    fmt="o", ms=10, color=colors.get(method), mec="k", capsize=3)
    ax.axhline(0, lw=0.8, color="k")
    ax.set_xlabel(f"{target} gain over base (points)")
    ax.set_ylabel("mean retention change over base (points)")
    ax.legend()
    return ax
