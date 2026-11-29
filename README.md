# EN4554 Assignment 1: LoRA

This repo has the code for both parts of the assignment.

| Part | Folder | What it does |
|---|---|---|
| 1 | [`part1_milora/`](part1_milora/) | Tests whether MiLoRA forgets less than LoRA on a small vision model (SmolVLM-256M) |
| 2 | [`part2_tool_agent/`](part2_tool_agent/) | Fine-tunes a small chat model (Qwen2.5-0.5B) to use tools, and compares it before and after |

Each folder has a notebook that runs everything from start to finish.

## Running on RunPod

### 1. Start a pod
- Use the **RunPod PyTorch** template. PyTorch comes pre-installed.
- Pick a GPU with 16 GB of memory or more, for example an RTX 4090, RTX A5000 or RTX 3090.
- Give it a **volume disk of at least 40 GB**. The volume is mounted at `/workspace`.
- Files on the volume stay there when you stop the pod.

### 2. Get the code onto the pod
Open **Connect → Jupyter Lab**, then open a terminal and run:

```bash
cd /workspace
git clone <your-repo-url> LORA
```

If the repo is not on GitHub yet, you can drag and drop the folder into Jupyter Lab instead.

### 3. Run the notebooks
- Part 1: open `part1_milora/milora_vlm.ipynb` and choose **Run → Run All Cells**.
- Part 2: open `part2_tool_agent/tool_agent.ipynb` and do the same.

The first cell in each notebook installs the packages from `requirements.txt`.

### 4. If the pod stops
Run the notebook again. Finished training runs and tests are saved, so they are skipped.

### 5. When you are done
- Download the `results/` folders. Right-click a folder in Jupyter Lab to download it.
- Stop the pod. A stopped pod still costs a little for the volume disk. Delete the pod when you no longer need the files.

## Expected time (RTX 4090 or similar)

| Task | Time |
|---|---|
| Part 1, first download of the data | 15–30 min |
| Part 1, 4 methods × 1 seed | ~45–60 min |
| Part 1, 4 methods × 3 seeds | ~1.5–2 h |
| Part 1, bonus (image part) | ~30 min |
| Part 2, everything | ~15–20 min |

These are estimates. They were not measured on a real pod.

## Optional: faster downloads
Downloads from Hugging Face are faster with a free access token. In a terminal, run:

```bash
export HF_TOKEN=<your token>
```

## Notes
- The code uses 16-bit numbers (fp16) for speed. This works on every NVIDIA GPU, including the free Colab T4 the assignment was designed for.
- Random seeds are fixed, so results can be reproduced.
- Results, downloaded models and data are not saved in git. The `.gitignore` file lists them.
