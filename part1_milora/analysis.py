"""Explains the results, and gathers them into tables and plots.

* subspace_overlap : our version of the paper's Table 7 and Figure 2.
  For every adapted layer, where did training change the weight?
  On its strongest directions, or on its weakest ones?
* singular_spectra : how the strength of the directions is spread out in each
  weight, for the language part vs. the image part (the bonus question:
  are the weakest directions of the image part also unimportant?).
* collect_results / summary_table / tradeoff_plot : read every run's
  metrics.json and turn them into a table and a plot.

Words used below
----------------
W   : the original weight matrix, before training.
dW  : the change made by training (weight after training - W).
SVD : a standard way to split a matrix into ranked directions, strongest first.
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import torch

from milora import effective_weights

# peft adds this to the front of every layer name when it wraps a model.
_PEFT_PREFIX = "base_model.model."


def original_weights(base_model, names) -> dict:
    """The original weight W of each named layer, taken from a model without adapters."""
    mods = dict(base_model.named_modules())
    out = {}
    for n in names:
        key = n[len(_PEFT_PREFIX):] if n.startswith(_PEFT_PREFIX) else n
        out[n] = mods[key].weight.detach().float().cpu()
    return out


def _short(name: str) -> tuple[str, int, str]:
    """Split a long layer name into (part, layer number, layer type).

    e.g. "...text_model.layers.3.self_attn.q_proj" -> ("text", 3, "q_proj")
    """
    tower = "vision" if "vision_model" in name else "text"
    m = re.search(r"layers\.(\d+)\.", name)
    return tower, int(m.group(1)) if m else -1, name.split(".")[-1]


@torch.no_grad()
def subspace_overlap(adapted_model, base_model, r: int, seed: int = 0) -> list[dict]:
    """For every adapted layer, measure where the training change dW landed.

    Returns one row per layer with these numbers:
      energy_top / energy_bottom : share of dW that lies on W's r strongest /
                                   r weakest directions (0 to 1)
      sim_top / sim_bottom       : how closely dW's main directions line up with
                                   W's strongest / weakest ones (paper Figure 2, 0 to 1)
      sim_random                 : what sim_* would be by pure chance
      proj_W_on_dW, amplification: the two numbers from the paper's Table 7
    """
    W_eff = effective_weights(adapted_model)            # weights after training
    W0 = original_weights(base_model, W_eff.keys())     # weights before training
    g = torch.Generator().manual_seed(seed)
    rows = []
    for name, We in W_eff.items():
        W = W0[name]
        dW = We - W                                      # what training changed
        dnorm = dW.norm().item()
        if dnorm == 0:                                   # untouched layer: nothing to measure
            continue
        Uw, Sw, Vhw = torch.linalg.svd(W, full_matrices=False)    # W's directions
        Ud, Sd, Vhd = torch.linalg.svd(dW, full_matrices=False)   # dW's directions
        Ud_r, Vd_r = Ud[:, :r], Vhd[:r].T                # dW's r main directions
        d = Uw.shape[1]                                  # number of directions in W

        # Table 7: how much of W lies along dW's main directions,
        # and how much bigger dW is than that ("amplification").
        proj_W = (Ud_r.T @ W @ Vd_r).norm().item()
        # The same number for r random directions, as a point of comparison.
        Q1, _ = torch.linalg.qr(torch.randn(W.shape[0], r, generator=g))
        Q2, _ = torch.linalg.qr(torch.randn(W.shape[1], r, generator=g))
        proj_rand = (Q1.T @ W @ Q2).norm().item()

        # Figure 2: how closely two sets of directions line up, from 0 (not at all) to 1 (exactly).
        sim_top = ((Ud_r.T @ Uw[:, :r]).norm() ** 2 / r).item()
        sim_bottom = ((Ud_r.T @ Uw[:, d - r:]).norm() ** 2 / r).item()

        # Share of the change that falls on W's r strongest / r weakest directions.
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
    """For each layer whose name matches `pattern`: the strength of every direction,
    strongest first, divided by the strongest (so the first value is 1)."""
    rx = re.compile(pattern)
    out = {}
    for name, mod in base_model.named_modules():
        if rx.match(name) and hasattr(mod, "weight") and mod.weight.dim() == 2:
            s = torch.linalg.svdvals(mod.weight.detach().float().cpu()).numpy()
            out[name] = s / s.max()
    return out


def spectrum_stats(spectra: dict, r: int) -> list[dict]:
    """A few summary numbers per layer.

    eff_rank_frac   : roughly, what share of the directions really matter (0 to 1).
                      Low means a few strong directions carry almost everything.
    top_r_energy    : share of the weight held by the r strongest directions.
    bottom_r_energy : share held by the r weakest directions (what MiLoRA trains).
    """
    rows = []
    for name, s in spectra.items():
        p = s ** 2 / (s ** 2).sum()                         # each direction's share
        eff_rank = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
        tower, layer, mod = _short(name)
        rows.append({"name": name, "tower": tower, "layer": layer, "module": mod,
                     "dim": len(s), "eff_rank_frac": eff_rank / len(s),
                     "bottom_r_energy": float(p[-r:].sum()), "top_r_energy": float(p[:r].sum())})
    return rows


# ----------------------------------------------------------------------------
# Gathering results into one table
# ----------------------------------------------------------------------------
def collect_results(out_root: str):
    """Read every finished run into one table (one row per run).

    Also adds "<test>/delta" columns: the change from the original model's score.
    Returns (table, original model's scores).
    """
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
    """One row per method: "average ± spread" over the seeds, for each column."""
    if cols is None:
        cols = [c for c in df.columns if "/" in c and not c.endswith("n_tokens")]
    g = df.groupby(["placement", "rank", "method"])[cols]
    mean, std, n = g.mean(), g.std(), g.size()
    out = mean.round(2).astype(str) + " ± " + std.round(2).fillna(0).astype(str)
    out["n_seeds"] = n
    return out


def tradeoff_plot(df, target="textvqa_val", retention=("vqav2_val", "docvqa_val"), ax=None):
    """Learning vs. forgetting on one plot.

    x axis: gain on the main task (TextVQA) over the original model.
    y axis: average change on the memory tests (VQAv2, DocVQA).
    Small dots are single runs; big dots with bars are the average and spread per method.
    Top right is best.
    """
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
    ax.axhline(0, lw=0.8, color="k")                    # no change in memory
    ax.set_xlabel(f"{target} gain over base (points)")
    ax.set_ylabel("mean retention change over base (points)")
    ax.legend()
    return ax
