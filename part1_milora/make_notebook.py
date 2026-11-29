"""Builds milora_vlm.ipynb (run: python make_notebook.py)."""
import json

CELLS = []


def md(s):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": s.strip("\n")})


md(r"""
# Part 1: Does MiLoRA forget less on a vision model?

**The paper.** MiLoRA (Wang et al., NAACL 2025) is a way to fine-tune a model cheaply.
It trains only the "least important" directions of each weight matrix.
The paper says this makes the model forget less of what it already knew.

**The evidence.** In the paper (Table 8), the model forgets least with MiLoRA:
- MiLoRA: 2.54
- LoRA: 3.24
- PiSSA: 6.07

Lower is better. The paper only tested this on text.

**Our question.** Does the same thing happen on a model that reads images?

**Our hypothesis.**
- We teach SmolVLM to read text in photos (TextVQA).
- Then we check how well it still does on other picture tasks (VQAv2 and DocVQA).
- We expect MiLoRA to lose less on those other tasks than LoRA or PiSSA.
- We also expect it to learn TextVQA about as well.

**What we compare.**

| Method | What it trains |
|---|---|
| LoRA | Random new directions (the normal method) |
| PiSSA | The most important directions |
| MiLoRA | The least important directions |
| Random | Randomly picked directions (a fair check) |
""")

md(r"""
## 0. Setup

This cell sets the folders and hides harmless messages.
- Results go to `part1_milora/results/`.
- Downloaded models go to the pod's fast local disk (`/root/.cache/huggingface`).
  The `/workspace` network disk is slow for many small files, and downloads there can break.
  Local downloads are lost when the pod stops, but they only take a minute or two to download again.
- Some tools print harmless warnings, so this cell hides them.
""")

code(r"""
import os, sys
CODE_DIR = os.path.abspath(".")                    # this folder: part1_milora
REPO_DIR = os.path.dirname(CODE_DIR)
OUT_ROOT = os.path.join(CODE_DIR, "results")
if os.environ.get("RUNPOD_POD_ID"):                # on RunPod: download to the fast local disk
    os.environ["HF_HOME"] = "/root/.cache/huggingface"
else:
    os.environ.setdefault("HF_HOME", os.path.join(REPO_DIR, ".hf_cache"))
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, REPO_DIR)                       # for parallel.py
os.makedirs(OUT_ROOT, exist_ok=True)

from parallel import quiet
quiet()                                            # hide harmless warnings (see parallel.py)

print("code     :", CODE_DIR)
print("results  :", OUT_ROOT)
print("downloads:", os.environ["HF_HOME"])
""")

md(r"""
Install the Python packages. You only need to do this once per pod.
If the output says "you may need to restart the kernel", choose **Kernel → Restart Kernel**, then run all cells again.
""")

code(r"""
%pip install -q --no-cache-dir --root-user-action=ignore -r ../requirements.txt
""")

md(r"""
Load the code and pick the settings.
- `SEEDS`: we repeat each run 3 times with different random starts. This shows how much results vary by chance.
- `PARALLEL`: how many training runs share the GPU at once. 4 suits an A40 (48 GB).
- `RUN_BONUS`: also run the bonus experiment from section 7.
""")

code(r"""
import gc, json, torch, pandas as pd
import matplotlib.pyplot as plt
import transformers, peft
from config import Config, TEXT_TARGETS, VISION_TARGETS
from data import load_subsets
from train import load_processor, load_base_model, load_trained, check_identity_at_init
from evaluate import evaluate_model
from milora import init_svd_adapters, summarize_init
from amp import amp_dtype
import analysis
from parallel import run_jobs, python_job, report, usable_cpus

pd.set_option("display.width", 200)

METHODS = ["lora", "pissa", "milora", "random"]
SEEDS = [0, 1, 2]
RANK = 16
PARALLEL = 4
RUN_BONUS = True
# CPU cores for loading images, shared between the parallel runs (at most 4 per run)
CPUS = usable_cpus()
WORKERS = max(1, min(4, CPUS // PARALLEL - 1))

def free():
    gc.collect(); torch.cuda.empty_cache()

base_cfg = Config(out_root=OUT_ROOT, rank=RANK)
processor = load_processor(base_cfg)

display(pd.Series({
    "GPU": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (very slow)",
    "16-bit format": str(amp_dtype()).replace("torch.", ""),
    "torch / transformers / peft": f"{torch.__version__} / {transformers.__version__} / {peft.__version__}",
    "methods": ", ".join(METHODS),
    "seeds": ", ".join(map(str, SEEDS)),
    "rank": RANK,
    "runs at once": PARALLEL,
    "CPU cores (image loaders per run)": f"{CPUS} ({WORKERS})",
    "bonus runs": RUN_BONUS,
}, name="setting").to_frame())
""")

md(r"""
## 1. Data

We use small parts of each dataset, so every run is quick.
The same examples are used in every run.

| Use | Dataset | Split | Examples |
|---|---|---|---|
| Training | TextVQA | train | 3000 |
| Main test | TextVQA | validation | 500 |
| Memory test 1 | VQAv2 | validation | 500 |
| Memory test 2 | DocVQA | validation | 300 |

The model never trains on VQAv2 or DocVQA.
We only use them to see how much it forgets.

The first time, this downloads the data. It can take 15 to 30 minutes.
After that it loads from disk.
""")

code(r"""
subsets = load_subsets(base_cfg)
train_ds = subsets["textvqa_train"]
eval_sets = {k: subsets[k] for k in ["textvqa_val", "vqav2_val", "docvqa_val"]}
display(pd.DataFrame([{"dataset": k, "examples": len(v)} for k, v in subsets.items()]).set_index("dataset"))

ex = train_ds[0]
print("One training example:")
display(ex["image"].resize((256, int(256 * ex["image"].height / ex["image"].width))))
print("Question:", ex["question"])
print("Answers :", ", ".join(ex["answers"][:5]))
""")

md(r"""
## 2. Quick checks

**Check 1.** Before training, adding the adapter must not change the model at all.
The numbers below should be close to zero (around 0.0001 or smaller).

**Check 2.** How much of each weight matrix does the adapter start with?
- PiSSA should start with a large share.
- MiLoRA should start with a tiny share.
""")

code(r"""
import copy
from peft import LoraConfig, get_peft_model
base32 = load_base_model(base_cfg)            # load once from disk, then copy in memory (much faster)
rows = []
for m in METHODS:
    cfg = Config(out_root=OUT_ROOT, rank=RANK, method=m)
    diff = check_identity_at_init(cfg, processor, eval_sets["textvqa_val"][0], base=base32)
    free()
    share = float("nan")                      # normal LoRA starts at zero, so it has no share
    if m != "lora":
        tmp = get_peft_model(copy.deepcopy(base32),
                             LoraConfig(r=RANK, lora_alpha=RANK, target_modules=base_cfg.target_modules))
        share = 100 * summarize_init(init_svd_adapters(tmp, m))["mean_energy_frac"]
        del tmp; free()
    rows.append({"method": m,
                 "check 1: biggest output change before training": f"{diff:.1e}",
                 "check 1 passed": diff < 1e-2,
                 "check 2: share of each weight in the adapter (%)": share})
del base32; free()
display(pd.DataFrame(rows).set_index("method"))
""")

md(r"""
## 3. Starting point

Test the original model before any training.
Every later score is compared with these numbers.
""")

code(r"""
base_model = load_base_model(base_cfg).eval()
base_metrics = evaluate_model(base_model, processor, eval_sets, base_cfg, os.path.join(OUT_ROOT, "base"))
del base_model; free()          # give the GPU back to the training runs
display(pd.DataFrame({"original model score": base_metrics}).round(2))
""")

md(r"""
## 4. Main experiment

We train once for each method and each seed.
Everything else stays the same: data, rank, learning rate and number of steps.

After training we measure three things:
- **TextVQA score.** Did it learn the new task?
- **VQAv2 and DocVQA scores.** How much did it forget?
- **Change from the original model.** How different are its answers now? (This matches Table 8 in the paper.)

There are 4 methods × 3 seeds = 12 runs, plus 3 bonus runs.
They run `PARALLEL` at a time on one GPU, each as a separate program.
The bonus runs train the image part, which needs much more GPU memory, so they run afterwards, 2 at a time.
Each run's full output is saved in `results/logs/`.
""")

code(r"""
def make_job(m, s, place):
    cfg = Config(out_root=OUT_ROOT, rank=RANK, method=m, seed=s, placement=place)
    return python_job(cfg.run_name, "run_experiment.py",
                      {"method": m, "seed": s, "placement": place, "rank": RANK,
                       "out_root": OUT_ROOT, "num_workers": WORKERS},
                      cwd=CODE_DIR, done_file=os.path.join(cfg.run_dir, "metrics.json"))

logs = os.path.join(OUT_ROOT, "logs")
# 1) Main runs: language part, every method and seed.
status = run_jobs([make_job(m, s, "text") for s in SEEDS for m in METHODS],
                  max_parallel=PARALLEL, log_dir=logs)
# 2) Bonus runs: image part, at most 2 at a time because they need more GPU memory.
if RUN_BONUS:
    status.update(run_jobs([make_job(m, 0, "vision") for m in ["lora", "milora", "pissa"]],
                           max_parallel=min(2, PARALLEL), log_dir=logs))
report(status)          # stops here with a clear message if a run failed
""")

md(r"""
## 5. Results

How to read the table:
- `score` is accuracy, out of 100.
- `delta` is the change from the original model. Negative means it got worse.
- `kl_to_base` shows how far the answers moved from the original model. Lower means it forgot less.
- With more than one seed, each cell shows average ± spread.
""")

code(r"""
df, base = analysis.collect_results(OUT_ROOT)
cols = ["textvqa_val/score", "textvqa_val/delta",
        "vqav2_val/score", "vqav2_val/delta", "vqav2_val/kl_to_base", "vqav2_val/ce_to_base",
        "docvqa_val/score", "docvqa_val/delta", "docvqa_val/kl_to_base", "docvqa_val/ce_to_base"]
print("original model:", {k: round(v, 2) for k, v in base.items()})
display(analysis.summary_table(df[df.placement == "text"], cols))
""")

md(r"""
The plot puts both goals on one picture:
- Further right means it learned TextVQA better.
- Higher up means it forgot less.
- The best method sits top right.
""")

code(r"""
fig, ax = plt.subplots(figsize=(6, 4.5))
analysis.tradeoff_plot(df[df.placement == "text"], ax=ax)
ax.set_title("Learning vs. forgetting (SmolVLM-256M, rank %d)" % RANK)
fig.tight_layout(); fig.savefig(os.path.join(OUT_ROOT, "tradeoff.png"), dpi=200)
""")

md("The training loss over time. It shows which method learns fastest.")

code(r"""
fig, ax = plt.subplots(figsize=(6, 4))
for m in METHODS:
    p = os.path.join(Config(out_root=OUT_ROOT, rank=RANK, method=m, seed=SEEDS[0]).run_dir, "train_log.json")
    if os.path.exists(p):
        log = json.load(open(p)); ax.plot([r["step"] for r in log], [r["loss"] for r in log], label=m)
ax.set_xlabel("training step"); ax.set_ylabel("training loss"); ax.legend()
fig.savefig(os.path.join(OUT_ROOT, "loss.png"), dpi=200)
""")

md(r"""
## 6. Why does it happen?

The paper explains its result in Table 7 and Figure 2.
MiLoRA's changes stay away from the most important directions of each weight.
We check whether the same is true here.

How to read the table:
- `energy_top` is the share of the change that lands on the most important directions.
- `energy_bottom` is the share that lands on the least important ones.
- If the paper's idea holds, MiLoRA has a low `energy_top` and a high `energy_bottom`.
""")

code(r"""
base_fp32 = load_base_model(base_cfg).eval()
ov = []
for m in METHODS:
    cfg = Config(out_root=OUT_ROOT, rank=RANK, method=m, seed=SEEDS[0])
    if not os.path.exists(os.path.join(cfg.run_dir, "adapter.pt")): continue
    model = load_trained(cfg)
    rows = analysis.subspace_overlap(model, base_fp32, RANK)
    for r in rows: r["method"] = m
    ov += rows
    del model; free()
ov = pd.DataFrame(ov)
ov.to_csv(os.path.join(OUT_ROOT, "subspace_overlap.csv"), index=False)
display(ov.groupby(["method", "module"])[["energy_top", "energy_bottom", "sim_top", "sim_bottom", "amplification"]].mean().round(3))
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, col, title in zip(axes, ["energy_top", "energy_bottom"],
                          ["Share on most important directions", "Share on least important directions"]):
    for m, d in ov.groupby("method"):
        d = d.groupby("layer")[col].mean(); ax.plot(d.index, d.values, label=m)
    ax.set_title(title); ax.set_xlabel("layer"); ax.set_yscale("log")
axes[0].set_ylabel("share of the change"); axes[0].legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT_ROOT, "subspace_energy.png"), dpi=200)
""")

md(r"""
## 7. Bonus: does the idea also hold for the image part?

SmolVLM has two parts:
- An image part, which looks at the picture.
- A language part, which writes the answer.

So far we only trained the language part, like the paper did.

MiLoRA assumes the least important directions hold little useful knowledge.
In the image part, they might hold fine detail instead, like small letters.
Reading small letters is exactly what TextVQA and DocVQA need.

We test this in two steps:
1. Compare how the weights of the two parts are spread out.
2. Train the image part only, with LoRA, MiLoRA and PiSSA, then compare forgetting.
   These runs already happened in section 4 (when `RUN_BONUS = True`).
""")

code(r"""
spec = pd.DataFrame(
    analysis.spectrum_stats(analysis.singular_spectra(base_fp32, TEXT_TARGETS), RANK) +
    analysis.spectrum_stats(analysis.singular_spectra(base_fp32, VISION_TARGETS), RANK))
display(spec.groupby("tower")[["eff_rank_frac", "top_r_energy", "bottom_r_energy"]].describe().T.round(4))

fig, ax = plt.subplots(figsize=(6, 4))
for tower, pat, c in [("language part", TEXT_TARGETS, "tab:blue"), ("image part", VISION_TARGETS, "tab:orange")]:
    for i, s in enumerate(analysis.singular_spectra(base_fp32, pat).values()):
        ax.plot(torch.linspace(0, 1, len(s)), s, color=c, alpha=0.15, label=tower if i == 0 else None)
ax.set_yscale("log"); ax.set_xlabel("direction (most to least important)")
ax.set_ylabel("strength, relative to the strongest"); ax.legend()
fig.savefig(os.path.join(OUT_ROOT, "spectra.png"), dpi=200)
""")

md(r"""
Results for both parts side by side.
Rows marked `vision` trained the image part, and rows marked `text` trained the language part.
""")

code(r"""
df, base = analysis.collect_results(OUT_ROOT)
display(analysis.summary_table(df, cols))
""")

nb = {"cells": CELLS, "metadata": {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    lines = c["source"].split("\n")
    c["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]
with open("milora_vlm.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("wrote milora_vlm.ipynb with", len(CELLS), "cells")
