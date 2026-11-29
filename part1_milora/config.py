"""Experiment configuration for Part 1 (MiLoRA on SmolVLM).

Every run is described by one Config. Change values here or override
fields in the notebook, e.g. ``cfg = Config(method="milora", seed=1)``.
"""
from dataclasses import dataclass, field, asdict
import json
import os


# Language-model linear layers (same placement as MiLoRA Table 11:
# q, k, v, o, gate, up, down).
TEXT_TARGETS = r".*text_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
# SigLIP vision-encoder linear layers (used for the vision-domain bonus).
VISION_TARGETS = r".*vision_model.*\.(q_proj|k_proj|v_proj|out_proj|fc1|fc2)$"

PLACEMENTS = {
    "text": TEXT_TARGETS,
    "vision": VISION_TARGETS,
    "both": rf"({TEXT_TARGETS})|({VISION_TARGETS})",
}


@dataclass
class Config:
    # --- model -------------------------------------------------------
    model_id: str = "HuggingFaceTB/SmolVLM-256M-Instruct"
    # Longest image side fed to the processor. SmolVLM tiles images into
    # 512px crops (64 tokens each); 1024 -> 4 crops + 1 global = ~320 tokens.
    # Keep it identical across all runs.
    image_longest_edge: int = 1024

    # --- adapter -----------------------------------------------------
    # "lora"    : standard LoRA (A random, B = 0)
    # "pissa"   : top-r (principal) singular components
    # "milora"  : bottom-r (minor) singular components
    # "random"  : r randomly chosen singular components (paper Table 6 control)
    method: str = "milora"
    placement: str = "text"           # "text" | "vision" | "both"
    rank: int = 16
    # Paper (Tables 10-11): LoRA alpha = 2r, PiSSA/MiLoRA alpha = r.
    # None -> follow the paper.
    alpha: float | None = None
    dropout: float = 0.05

    # --- data ----------------------------------------------------------
    n_train: int = 3000                # TextVQA train subset
    n_target_eval: int = 500           # TextVQA validation subset
    n_vqav2_eval: int = 500            # VQAv2 validation subset (retention)
    n_docvqa_eval: int = 300           # DocVQA validation subset (retention)
    data_seed: int = 1234              # fixed for ALL runs -> same subsets

    # --- training ------------------------------------------------------
    seed: int = 0                      # varies across repeated runs
    epochs: int = 1
    lr: float = 2e-4                   # paper's VLM setting (Table 11)
    batch_size: int = 8
    grad_accum: int = 2                # effective batch 16 (paper Table 11)
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    precision: str = "auto"            # "auto": bf16 if the GPU supports it (A40), else fp16 (T4)
    num_workers: int = 2

    # --- evaluation ------------------------------------------------------
    eval_batch_size: int = 16
    max_new_tokens: int = 16

    # --- io ------------------------------------------------------------
    out_root: str = "results"          # the notebook sets this to part1_milora/results

    def __post_init__(self):
        assert self.method in {"lora", "pissa", "milora", "random"}, self.method
        assert self.placement in PLACEMENTS, self.placement
        if self.alpha is None:
            self.alpha = 2 * self.rank if self.method == "lora" else float(self.rank)

    @property
    def target_modules(self) -> str:
        return PLACEMENTS[self.placement]

    @property
    def run_name(self) -> str:
        return f"{self.method}_{self.placement}_r{self.rank}_s{self.seed}"

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_root, "runs", self.run_name)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["run_name"] = self.run_name
        return d

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
