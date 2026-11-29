"""Train and test one setting. The notebook starts several of these at once.

Example:
    python run_experiment.py --method milora --seed 0 --placement text --rank 16 --out_root results
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from amp import amp_dtype
from config import Config
from data import load_subsets
from evaluate import evaluate_model
from train import load_base_model, load_processor, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["lora", "pissa", "milora", "random"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--placement", default="text", choices=["text", "vision", "both"])
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--out_root", default="results")
    ap.add_argument("--num_workers", type=int, default=2)
    a = ap.parse_args()

    # Training the image part keeps much more in GPU memory than training the language part.
    # Use batches of 4 with 4 batches per update: the model still sees 16 examples per update,
    # so results are comparable, but it needs about half the GPU memory.
    small = a.placement != "text"
    cfg = Config(method=a.method, seed=a.seed, placement=a.placement, rank=a.rank,
                 out_root=a.out_root, num_workers=a.num_workers,
                 batch_size=4 if small else 8, grad_accum=4 if small else 2)
    # metrics.json is written last, so if it exists this run is completely finished.
    if os.path.exists(os.path.join(cfg.run_dir, "metrics.json")):
        print("already done:", cfg.run_name)
        return
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", "| run:", cfg.run_name)

    # The data was downloaded by the notebook. Here we only read it (must_exist=True).
    processor = load_processor(cfg)
    subsets = load_subsets(cfg, must_exist=True)
    eval_sets = {k: subsets[k] for k in ["textvqa_val", "vqav2_val", "docvqa_val"]}

    # 1. Train (skipped if this run's adapter was already saved).
    model = train(cfg, subsets["textvqa_train"], processor)
    # 2. Load an untouched copy of the original model, to measure how much the answers changed.
    base_ref = load_base_model(cfg, amp_dtype(cfg.precision) or torch.float32).eval()
    # 3. Test on all three test sets and save the scores.
    evaluate_model(model, processor, eval_sets, cfg, cfg.run_dir, base_model=base_ref)
    print("finished:", cfg.run_name)


if __name__ == "__main__":
    main()
