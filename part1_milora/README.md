# Part 1: MiLoRA on SmolVLM-256M

**Question.** Does MiLoRA make a vision model forget less than LoRA or PiSSA?
The paper only tested this on text (its Table 8).

**How to run.** Open `milora_vlm.ipynb` on a RunPod GPU pod and run all cells.
The main [README](../README.md) explains how to start a pod.

## Files
| File | What it does |
|---|---|
| `milora_vlm.ipynb` | The notebook. It runs everything. |
| `config.py` | All settings for one training run |
| `milora.py` | Sets up the adapter for each method: LoRA, PiSSA, MiLoRA or random |
| `data.py` | Downloads the small dataset samples and prepares each batch |
| `train.py` | Loads the model and trains it |
| `evaluate.py` | Scores the answers and measures how much the model changed |
| `analysis.py` | Explains the results (the paper's Table 7) and makes tables and plots |
| `run_experiment.py` | Trains and tests one setting. The notebook starts several at once. |
| `amp.py` | Picks the 16-bit number format for the GPU |
| `make_notebook.py` | Rebuilds the notebook from code |

## Default settings
- **Model:** SmolVLM-256M-Instruct. Only the language part is trained, as in the paper.
- **Rank:** 16.
- **Training:** learning rate 0.0002, 1 pass over the data, batch size 16, 16-bit numbers.
- **Runs:** 4 methods × 3 seeds, plus 3 bonus runs, 4 at a time on one GPU.
- **Data:** the same examples in every run.

| Use | Dataset | Examples |
|---|---|---|
| Training | TextVQA (train) | 3000 |
| Main test | TextVQA (validation) | 500 |
| Memory test | VQAv2 (validation) | 500 |
| Memory test | DocVQA (validation) | 300 |
