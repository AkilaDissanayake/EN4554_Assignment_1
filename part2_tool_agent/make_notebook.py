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

Run this notebook on a RunPod GPU pod. See the main README for how to start one.

This cell sets the folders:
- Results go to `part2_tool_agent/results/`.
- The downloaded model goes to `.hf_cache/` in the repo.
""")

code(r"""
import os, sys
CODE_DIR = os.path.abspath(".")                    # this folder: part2_tool_agent
REPO_DIR = os.path.dirname(CODE_DIR)
OUT_ROOT = os.path.join(CODE_DIR, "results")
os.environ.setdefault("HF_HOME", os.path.join(REPO_DIR, ".hf_cache"))
sys.path.insert(0, CODE_DIR)
os.makedirs(OUT_ROOT, exist_ok=True)
print("code   :", CODE_DIR)
print("results:", OUT_ROOT)
""")

md("Install the Python packages. You only need to do this once per pod.")

code(r"""
%pip install -q -r ../requirements.txt
""")

code(r"""
import json, torch, pandas as pd
from collections import Counter
from tools import run_tool
from agent import Agent, parse_tool_calls
import dataset
from train import TrainConfig, load_base, train_lora, load_lora, set_seed, device
from evaluate import run_eval, summarize, per_category, failure_table, show_failures

SEED = 42
set_seed(SEED)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none - this will be very slow")
""")

md(r"""
## 1. Try the tools

Each line calls one tool directly. The last line checks that we can read a tool call written by the model.
""")

code(r"""
print(run_tool("calculator", {"expression": "(12.5 * 4) / 3"}))
print(run_tool("convert_units", {"value": 10, "from_unit": "km", "to_unit": "miles"}))
print(run_tool("get_weather", {"city": "Colombo"}))
print(run_tool("get_price", {"product": "Zorblax Headphones"}))
print(parse_tool_calls('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'))
""")

md(r"""
## 2. Data

We make the examples from fill-in-the-blank sentence patterns.

- **Training set:** 600 examples.
- **Test set:** 100 examples.
- The test set uses different wording from the training set.
- It also includes some cities and products the model never saw in training.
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
print("train", len(train_rows), dict(Counter(r["category"] for r in train_rows)))
print("test ", len(test_rows), dict(Counter(r["category"] for r in test_rows)))
for r in test_rows[:5]:
    print("-", r["category"], "|", r["user"], "->", r["expected_calls"])
""")

md(r"""
## 3. Before fine-tuning

We run the original model on the 100 test requests.
This takes about 5 to 10 minutes.
""")

code(r"""
cfg = TrainConfig(out_dir=f"{OUT_ROOT}/lora_adapter", seed=SEED)
base_model, tok = load_base(cfg.model_id, torch.float16 if torch.cuda.is_available() else torch.float32)
base_path = f"{OUT_ROOT}/eval_baseline.json"
if os.path.exists(base_path):
    base_recs = json.load(open(base_path))
else:
    base_recs = run_eval(Agent(base_model, tok), test_rows, base_path)
print(summarize(base_recs))
del base_model; torch.cuda.empty_cache()
""")

md(r"""
## 4. Fine-tune with LoRA

The model only learns from its own replies: the tool calls and the final answers.
It does not learn from the user's words or the tool results.

**Settings.** Rank 16, learning rate 0.0002, 2 passes over the data, batch size 8.

This takes about 5 minutes on a fast GPU.
""")

code(r"""
if os.path.exists(os.path.join(cfg.out_dir, "adapter_model.safetensors")):
    lora_model, tok = load_lora(cfg)
else:
    lora_model, tok = train_lora(cfg, train_rows)
""")

md("Run the fine-tuned model on the same 100 test requests.")

code(r"""
lora_path = f"{OUT_ROOT}/eval_lora.json"
if os.path.exists(lora_path):
    lora_recs = json.load(open(lora_path))
else:
    lora_recs = run_eval(Agent(lora_model, tok), test_rows, lora_path)
""")

md(r"""
## 5. Before vs. after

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
display(table[["call_validity", "call_accuracy", "abstention", "task_success"]].round(1))
table.to_csv(f"{OUT_ROOT}/summary.csv")
""")

md("The same scores, split by type of request.")

code(r"""
display(pd.concat({"before": per_category(base_recs), "after": per_category(lora_recs)}, axis=1))
""")

md(r"""
## 6. What went wrong?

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

md("At least 10 failures from the original model:")

code(r"""
show_failures(base_recs, n=12)
""")

md("At least 10 failures from the fine-tuned model (or all of them, if there are fewer):")

code(r"""
show_failures(lora_recs, n=12)
""")

md(r"""
## 7. Notes for the write-up (1 page at most)

**What to include.**
- Model, tools, number of examples, LoRA settings and seed (42).
- The before vs. after table from section 5.
- The failure table from section 6.

**Question to discuss: could a better prompt alone have been enough?**
- Format mistakes might be fixed with a few examples in the prompt.
- Decision mistakes (when to use a tool, which inputs to give) usually need fine-tuning.
- To check, you can rerun the original model with 2 or 3 examples added to its instructions.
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
