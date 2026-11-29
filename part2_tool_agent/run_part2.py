"""One stage of Part 2. The notebook runs both stages at the same time.

    python run_part2.py --stage baseline --out_root results   # test the original model
    python run_part2.py --stage lora     --out_root results   # train LoRA, then test it

Both stages read the data files written by the notebook (results/data/*.jsonl).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from agent import Agent
from amp import amp_dtype
from dataset import load_jsonl
from evaluate import run_eval, summarize
from train import TrainConfig, load_base, load_lora, train_lora


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["baseline", "lora"])
    ap.add_argument("--out_root", default="results")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    # The notebook writes the data files first, so both jobs use exactly the same requests.
    test_rows = load_jsonl(os.path.join(a.out_root, "data", "test.jsonl"))
    cfg = TrainConfig(out_dir=os.path.join(a.out_root, "lora_adapter"), seed=a.seed)
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", "| stage:", a.stage)

    if a.stage == "baseline":
        # The original model, with no training.
        out = os.path.join(a.out_root, "eval_baseline.json")
        model, tok = load_base(cfg.model_id, amp_dtype() or torch.float32)
    else:
        # Train LoRA, or load the adapter if training already finished.
        out = os.path.join(a.out_root, "eval_lora.json")
        if os.path.exists(os.path.join(cfg.out_dir, "adapter_model.safetensors")):
            model, tok = load_lora(cfg)
        else:
            train_rows = load_jsonl(os.path.join(a.out_root, "data", "train.jsonl"))
            model, tok = train_lora(cfg, train_rows)
    # Skip testing if the results file already exists.
    if os.path.exists(out):
        print("already done:", out)
        return
    recs = run_eval(Agent(model, tok), test_rows, out, verbose_every=10)
    print(json.dumps(summarize(recs), indent=1))


if __name__ == "__main__":
    main()
