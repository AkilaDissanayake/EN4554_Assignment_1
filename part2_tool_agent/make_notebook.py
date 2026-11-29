"""Builds tool_agent.ipynb (run: python make_notebook.py)."""
import json

CELLS = []
md = lambda s: CELLS.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                               "outputs": [], "source": s.strip("\n")})

md(r"""
# Part 2: Teaching a small model to use tools

**The goal.** We build a small assistant that can use tools.
Then we fine-tune it with LoRA and check whether it gets better.

**How the assistant works.**
1. It reads the user's request.
2. It decides whether to use a tool.
3. If it uses one, we run the tool and give it the result.
4. It repeats this until it gives a plain answer, or until it has taken 4 steps.

**The model.** Qwen2.5-0.5B-Instruct, a small chat model that already knows the tool format.

**The tools.** The weather and price tools use made-up data.
This forces the model to call the tool, because it cannot know the answer.

| Tool | What it does |
|---|---|
| `calculator` | Does exact arithmetic |
| `convert_units` | Converts length, weight, volume and temperature |
| `get_weather` | Looks up today's weather in a city (made up) |
| `get_price` | Looks up a product's price and stock (made up) |
""")

md(r"""
## 0. Setup

This cell sets the folders and hides harmless messages.
- Results go to `part2_tool_agent/results/`.
- Downloaded models go to the pod's fast local disk (`/root/.cache/huggingface`).
  The `/workspace` network disk is slow for many small files, and downloads there can break.
  Local downloads are lost when the pod stops, but they only take a minute or two to download again.
- Some tools print harmless warnings, so this cell hides them.
""")

code(r"""
import os, sys
CODE_DIR = os.path.abspath(".")                    # this folder: part2_tool_agent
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

code(r"""
import json, torch, pandas as pd
from collections import Counter
from tools import run_tool
from agent import parse_tool_calls
import dataset
from train import set_seed
from evaluate import summarize, per_category, failure_table, failures_frame
from parallel import run_jobs, python_job, report

# Show long text in tables without cutting it off too early.
pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 200)

SEED = 42
set_seed(SEED)
print("GPU :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none - this will be very slow")
print("Seed:", SEED)
""")

md(r"""
## 1. Try the tools

Each line calls one tool directly. The last line checks that we can read a tool call written by the model.
""")

code(r"""
checks = [
    ("calculator",    {"expression": "(12.5 * 4) / 3"}),
    ("convert_units", {"value": 10, "from_unit": "km", "to_unit": "miles"}),
    ("get_weather",   {"city": "Colombo"}),
    ("get_price",     {"product": "Zorblax Headphones"}),
]
display(pd.DataFrame([{"tool": n, "inputs": json.dumps(a), "result": json.dumps(run_tool(n, a))} for n, a in checks]))

calls, status = parse_tool_calls('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>')
print("Reading a model's tool call:", status, calls)
""")

md(r"""
## 2. Data

We make the examples from fill-in-the-blank sentence patterns.

- **Training set:** 600 examples.
- **Test set:** 100 examples.
- The test set uses different wording from the training set.
- It also includes some cities and products the model never saw in training.
- All 100 test requests are different from each other, and none appears in the training set.
- About 1 in 6 requests need no tool at all. This checks that the model knows when not to use one.

| Type of request | Train | Test |
|---|---|---|
| Weather | 110 | 16 |
| Unit conversion | 110 | 16 |
| Arithmetic | 110 | 16 |
| Price | 90 | 12 |
| Weather in two cities (two tool calls) | 40 | 8 |
| Price × quantity (price, then calculator) | 40 | 8 |
| No tool needed | 100 | 24 |
""")

code(r"""
train_rows, test_rows = dataset.build(seed=0)
dataset.save_jsonl(train_rows, f"{OUT_ROOT}/data/train.jsonl")
dataset.save_jsonl(test_rows, f"{OUT_ROOT}/data/test.jsonl")
counts = pd.DataFrame({"train": Counter(r["category"] for r in train_rows),
                       "test": Counter(r["category"] for r in test_rows)})
counts.loc["total"] = counts.sum()
print("Number of examples of each type:")
display(counts)

print("Five test requests and the tool calls we expect:")
display(pd.DataFrame([{"type": r["category"], "request": r["user"],
                       "expected calls": "; ".join(f"{c['name']}({json.dumps(c['arguments'])})"
                                                   for c in r["expected_calls"]) or "(no tool)"}
                      for r in test_rows[:5]]))
""")

md(r"""
## 3. Test before, and train with LoRA, at the same time

Two jobs run side by side on the GPU:

| Job | What it does |
|---|---|
| `baseline` | Runs the original model on the 100 test requests |
| `lora` | Trains with LoRA, then runs the trained model on the same 100 requests |

**How LoRA training works here.** The model only learns from its own replies: the tool calls and the final answers.
It does not learn from the user's words or the tool results.

**Settings.** Rank 16, learning rate 0.0002, 2 passes over the data, batch size 8.

Both jobs take about 10 to 15 minutes on an A40. Full output of each job is saved in `results/logs/`.

""")

code(r"""
jobs = [python_job(stage, "run_part2.py", {"stage": stage, "out_root": OUT_ROOT, "seed": SEED},
                   cwd=CODE_DIR, done_file=f"{OUT_ROOT}/eval_{stage}.json")
        for stage in ["baseline", "lora"]]
status = run_jobs(jobs, max_parallel=2, log_dir=f"{OUT_ROOT}/logs")
report(status)          # stops here with a clear message if a job failed

base_recs = json.load(open(f"{OUT_ROOT}/eval_baseline.json"))
lora_recs = json.load(open(f"{OUT_ROOT}/eval_lora.json"))
""")

md(r"""
## 4. Before vs. after

We measure four things. All are percentages, and higher is better.

| Measure | Question it answers | Counted on |
|---|---|---|
| `call_validity` | Is the tool call written in the right format? | Requests that need a tool |
| `call_accuracy` | Did it pick the right tool with the right inputs? | Requests that need a tool |
| `abstention` | Did it answer directly without using a tool? | Requests that need no tool |
| `task_success` | Is the final answer correct? | All requests |
""")

code(r"""
table = pd.DataFrame({"before (baseline)": summarize(base_recs), "after (LoRA)": summarize(lora_recs)}).T
scores = table[["call_validity", "call_accuracy", "abstention", "task_success"]].astype(float)
scores.loc["change"] = scores.loc["after (LoRA)"] - scores.loc["before (baseline)"]
display(scores.round(1))
print(f"Counted on: {int(table['n_tool'].iloc[0])} requests that need a tool, "
      f"{int(table['n_no_tool'].iloc[0])} that need none, {int(table['n'].iloc[0])} in total.")
table.to_csv(f"{OUT_ROOT}/summary.csv")
""")

md("The same scores, split by type of request. A blank cell means that score does not apply to that type. `n` is the number of test requests.")

code(r"""
display(pd.concat({"before": per_category(base_recs), "after": per_category(lora_recs)}, axis=1))
""")

md(r"""
## 5. What went wrong?

Each failed request gets one label:

| Label | Meaning |
|---|---|
| `no_call` | It needed a tool but did not use one |
| `wrong_format` | It tried to call a tool but wrote the call wrongly |
| `wrong_tool` | It used the wrong tool, or the wrong number of tools |
| `wrong_argument` | It used the right tool with the wrong inputs |
| `max_steps` | It kept calling tools and never finished |
| `ignored_result` | It called the tool correctly but gave a wrong final answer |
| `unnecessary_call` | It used a tool when none was needed |
| `wrong_answer` | It needed no tool, but its answer was wrong |

The table shows how many failures of each kind LoRA fixed, did not fix, and newly caused.
""")

code(r"""
display(failure_table(base_recs, lora_recs))
""")

md("Failures of the original model (first 12):")

code(r"""
display(failures_frame(base_recs, n=12))
""")

md("Failures of the fine-tuned model (first 12, or all of them if there are fewer):")

code(r"""
display(failures_frame(lora_recs, n=12))
""")

nb = {"cells": CELLS, "metadata": {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    lines = c["source"].split("\n")
    c["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]
with open("tool_agent.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("wrote tool_agent.ipynb with", len(CELLS), "cells")
