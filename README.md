# EN4554 Assignment 1: LoRA

This repo has the code for both parts of the assignment.

| Part | Folder | What it does |
|---|---|---|
| 1 | [`part1_milora/`](part1_milora/) | Tests whether MiLoRA forgets less than LoRA on a small vision model (SmolVLM-256M) |
| 2 | [`part2_tool_agent/`](part2_tool_agent/) | Fine-tunes a small chat model (Qwen2.5-0.5B) to use tools, and compares it before and after |

Each folder has a notebook that runs everything from start to finish.

## Running on RunPod with an A40

The models are small, so one training run uses only part of an A40.
The notebooks therefore run several jobs on the GPU at the same time.

### 1. Start a pod
- **GPU:** 1 × A40 (48 GB).
- **Template:** RunPod PyTorch. PyTorch comes pre-installed.
- **Volume disk:** at least 50 GB. It is mounted at `/workspace`.
- **Container disk:** at least 30 GB. Downloaded models are stored here, because it is faster than the volume disk.
- **CPU:** more cores is better, because the cores prepare images for the parallel runs. Most A40 pods have 8 to 16.
- Files on the volume stay there when you stop the pod.

### 2. Get the code onto the pod
Open **Connect → Jupyter Lab**, then open a terminal and run:

```bash
cd /workspace
git clone <your-repo-url> LORA
```

If the repo is not on GitHub yet, you can drag and drop the folder into Jupyter Lab instead.

### 3. Run the notebooks
Both parts can run at the same time on one A40.

1. Open `part1_milora/milora_vlm.ipynb` and choose **Run → Run All Cells**.
2. While it runs, open `part2_tool_agent/tool_agent.ipynb` and do the same.

The first cell in each notebook installs the packages from `requirements.txt`.

### 4. Watching progress
- During training, a box in the notebook updates every 20 seconds.
- It shows each running job, its latest message and how much GPU memory is in use.
- Each job's full output is in `results/logs/`.

### 5. If the pod stops
Run the notebook again. Finished jobs are saved, so they are skipped.

### 6. When you are done
- Download the `results/` folders. Right-click a folder in Jupyter Lab to download it.
- Stop the pod. A stopped pod still costs a little for the volume disk. Delete the pod when you no longer need the files.

## Expected time on an A40

| Task | Time |
|---|---|
| Part 1, first download of the data | 15–30 min |
| Part 1, checks and the starting-point test | ~10 min |
| Part 1, 15 runs (4 methods × 3 seeds, plus 3 bonus runs), 4 at a time | ~45–75 min |
| Part 1, analysis and plots | ~10 min |
| Part 2, both jobs side by side | ~10–15 min |
| **Total, with both parts at the same time** | **about 1.5–2 hours** |

These are estimates. They were not measured on a real pod.

## Settings you may want to change
In Part 1's settings cell:

| Setting | Default | What it does |
|---|---|---|
| `PARALLEL` | 4 | Runs on the GPU at once. Lower it to 3 if you see "CUDA out of memory". |
| `SEEDS` | `[0, 1, 2]` | Repeats of each run. Use `[0]` for a quick first result. |
| `RUN_BONUS` | `True` | Also trains the image part (the bonus experiment) |

## Optional: faster downloads
Downloads from Hugging Face are faster with a free access token. In a terminal, run:

```bash
export HF_TOKEN=<your token>
```

## Notes
- The code picks the 16-bit number format by itself: bf16 on an A40, fp16 on older GPUs such as a T4. It still runs on the free Colab T4 the assignment was designed for, just more slowly.
- Random seeds are fixed, so results can be reproduced.
- Results, downloaded models and data are not saved in git. The `.gitignore` file lists them.
- `parallel.py` is the small helper that runs jobs side by side.
