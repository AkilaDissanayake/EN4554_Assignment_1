"""Redraw the two Part 1 report figures in the report's colour scheme.

The numbers are copied from the outputs of Ran/milora_vlm.ipynb
(cell 16: summary table, mean ± std over 3 seeds; cell 22: subspace overlap, seed 0).
Run from the report folder:  python make_figures.py
"""
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 8.5,
    "axes.titleweight": "normal",
    "axes.labelsize": 8,
    "axes.edgecolor": "#5f646e",
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e3e7ec",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "xtick.color": "#3c4048",
    "ytick.color": "#3c4048",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
})

TITLE = "black"
METHODS = ["LoRA", "MiLoRA", "PiSSA", "Random"]
COLORS = {"LoRA": "#2f6db5", "MiLoRA": "#1a9850", "PiSSA": "#d0453a", "Random": "#8c939c"}

# ---------------------------------------------------------------- Figure 1 data
# (mean, std) over seeds 0, 1, 2; language-decoder adapters, rank 16
textvqa_gain = {"LoRA": (2.37, 0.49), "MiLoRA": (2.59, 0.28), "PiSSA": (2.75, 0.62), "Random": (1.75, 0.33)}
vqav2_delta = {"LoRA": (-6.49, 0.36), "MiLoRA": (-6.18, 1.06), "PiSSA": (-4.87, 2.38), "Random": (-7.57, 2.10)}
kl = {
    "VQAv2": {"LoRA": (12.44, 0.11), "MiLoRA": (12.24, 0.17), "PiSSA": (13.73, 0.92), "Random": (12.44, 0.24)},
    "DocVQA": {"LoRA": (4.43, 0.05), "MiLoRA": (4.42, 0.13), "PiSSA": (5.24, 0.33), "Random": (4.50, 0.19)},
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1, 1.05]})

for m in METHODS:
    (x, xe), (y, ye) = textvqa_gain[m], vqav2_delta[m]
    ax1.errorbar(x, y, xerr=xe, yerr=ye, fmt="o", ms=5, color=COLORS[m], ecolor=COLORS[m],
                 elinewidth=1, capsize=2.5, mec="white", mew=0.7, label=m, zorder=3)
ax1.set_xlabel("TextVQA gain over base (points)")
ax1.set_ylabel("VQAv2 change (points)")
ax1.set_title("(a) Learning vs. forgetting", color=TITLE, loc="left")
ax1.legend(loc="lower right", ncol=2, handletextpad=0.3, columnspacing=0.8)

w = 0.19
xs = np.arange(len(kl))
for i, m in enumerate(METHODS):
    vals = [kl[t][m][0] for t in kl]
    errs = [kl[t][m][1] for t in kl]
    ax2.bar(xs + (i - 1.5) * w, vals, w, yerr=errs, color=COLORS[m], label=m, capsize=1.8, linewidth=0,
            error_kw=dict(elinewidth=0.8, ecolor="#2b2f36"), zorder=3)
    for xx, v in zip(xs + (i - 1.5) * w, vals):
        ax2.text(xx, v + 0.95, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8, color="#3c4048")
ax2.set_xticks(xs, list(kl))
ax2.set_ylabel("KL to base (nats / token)")
ax2.set_ylim(0, 16.5)
ax2.grid(axis="x", visible=False)
ax2.set_title("(b) Shift from the base model (lower is better)", color=TITLE, loc="left")

fig.tight_layout(w_pad=2.0)
fig.savefig("figures/fig_results.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 2 data
# share of ||ΔW||_F^2 in the top-r / bottom-r singular subspaces of W0 (seed 0, mean over 30 layers)
modules = ["q", "k", "v", "o", "gate", "up", "down"]
energy_top = {
    "LoRA":   [0.041, 0.085, 0.095, 0.030, 0.010, 0.013, 0.034],
    "MiLoRA": [0.022, 0.022, 0.025, 0.016, 0.008, 0.009, 0.010],
    "PiSSA":  [0.538, 0.794, 0.776, 0.534, 0.305, 0.302, 0.725],
    "Random": [0.055, 0.175, 0.139, 0.054, 0.025, 0.026, 0.045],
}
energy_bottom = {
    "LoRA":   [0.028, 0.137, 0.093, 0.033, 0.010, 0.010, 0.047],
    "MiLoRA": [0.484, 0.784, 0.765, 0.479, 0.290, 0.289, 0.736],
    "PiSSA":  [0.013, 0.032, 0.024, 0.015, 0.007, 0.008, 0.015],
    "Random": [0.014, 0.048, 0.049, 0.016, 0.012, 0.011, 0.018],
}
# chance level r/d: d = 576 for q/o/gate/up/down inputs, 192 for k/v outputs
chance = [16 / 576, 16 / 192, 16 / 192, 16 / 576, 16 / 576, 16 / 576, 16 / 576]

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), sharey=True)
xs = np.arange(len(modules))
for ax, data, title in [(axes[0], energy_top, r"(a) Share of $\Delta W$ on the top-$r$ directions of $W_0$"),
                        (axes[1], energy_bottom, r"(b) Share of $\Delta W$ on the bottom-$r$ directions of $W_0$")]:
    for i, m in enumerate(METHODS):
        ax.bar(xs + (i - 1.5) * w, data[m], w, color=COLORS[m], label=m, linewidth=0, zorder=3)
    for j, c in enumerate(chance):
        ax.hlines(c, j - 0.45, j + 0.45, colors="#2b2f36", linestyles=(0, (2, 1.5)), lw=0.8, zorder=4)
    ax.set_xticks(xs, modules)
    ax.set_ylim(0, 0.85)
    ax.grid(axis="x", visible=False)
    ax.set_title(title, color=TITLE, loc="left")
axes[0].set_ylabel(r"share of $\|\Delta W\|_F^2$")
handles, labels = axes[0].get_legend_handles_labels()
handles.append(plt.Line2D([], [], color="#2b2f36", ls=(0, (2, 1.5)), lw=0.8))
labels.append("chance ($r/d$)")
fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0),
           handletextpad=0.4, columnspacing=1.4, handlelength=1.4)
fig.tight_layout(w_pad=1.5, rect=(0, 0, 1, 0.9))
fig.savefig("figures/fig_subspace.pdf")
plt.close(fig)
print("wrote figures/fig_results.pdf and figures/fig_subspace.pdf")
