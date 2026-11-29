# Part 2: Teaching a small model to use tools

**Goal.** Fine-tune Qwen2.5-0.5B-Instruct with LoRA so it uses tools correctly.
Then compare it before and after on the same 100 test requests.

**How to run.** Open `tool_agent.ipynb` on a RunPod GPU pod and run all cells.
The main [README](../README.md) explains how to start a pod.

## Files
| File | What it does |
|---|---|
| `tool_agent.ipynb` | The notebook. It runs everything. |
| `tools.py` | The four tools: calculator, unit converter, weather and price. Weather and prices are made up. |
| `agent.py` | The assistant loop: think, call a tool, read the result, repeat |
| `dataset.py` | Makes 600 training and 100 test requests. The test requests use different wording. |
| `train.py` | LoRA training. The model learns only from its own replies. |
| `evaluate.py` | The four scores, the failure labels, and what LoRA fixed or broke |
| `run_part2.py` | One job: test the original model, or train LoRA and test it. The notebook runs both at once. |
| `amp.py` | Picks the 16-bit number format for the GPU |
| `make_notebook.py` | Rebuilds the notebook from code |

## Default settings
- **LoRA:** rank 16, alpha 32.
- **Training:** learning rate 0.0002, 2 passes over the data, batch size 8, seed 42.
