"""All settings for Part 1 (MiLoRA on SmolVLM).

One Config object describes one training run.
Change the defaults here, or set fields when you create one,
e.g. ``cfg = Config(method="milora", seed=1)``.
"""
from dataclasses import dataclass, field, asdict
import json
import os


# Which layers get an adapter. These are patterns matched against layer names.
#
# Language part: the attention layers (q, k, v, o) and the feed-forward layers
# (gate, up, down). This is the same choice as the paper (Table 11).
TEXT_TARGETS = r".*text_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
# Image part (the SigLIP image encoder). Only used for the bonus experiment.
VISION_TARGETS = r".*vision_model.*\.(q_proj|k_proj|v_proj|out_proj|fc1|fc2)$"

# The names you can use for Config.placement.
PLACEMENTS = {
    "text": TEXT_TARGETS,
    "vision": VISION_TARGETS,
    "both": rf"({TEXT_TARGETS})|({VISION_TARGETS})",
}


@dataclass
class Config:
    # --- model -------------------------------------------------------
    model_id: str = "HuggingFaceTB/SmolVLM-256M-Instruct"
    # Longest side of each image, in pixels. SmolVLM cuts images into 512-pixel tiles
    # (64 tokens each). At 1024: 4 tiles + 1 small overview = about 320 tokens.
    # Keep it the same in every run, or the results cannot be compared.
    image_longest_edge: int = 1024

    # --- adapter -----------------------------------------------------
    # Which method starts the adapter (see milora.py):
    #   "lora"   : normal LoRA (A random, B = 0)
    #   "pissa"  : the r strongest directions of each weight
    #   "milora" : the r weakest directions of each weight (the paper)
    #   "random" : r randomly picked directions (a fair check, paper Table 6)
    method: str = "milora"
    placement: str = "text"           # which part gets adapters: "text", "vision" or "both"
    rank: int = 16                    # adapter size r
    # The adapter's output is scaled by alpha / rank.
    # The paper uses alpha = 2 × rank for LoRA and alpha = rank for PiSSA and MiLoRA.
    # Leave it as None to follow the paper.
    alpha: float | None = None
    dropout: float = 0.05

    # --- data ----------------------------------------------------------
    n_train: int = 3000                # TextVQA training examples
    n_target_eval: int = 500           # TextVQA test examples (main task)
    n_vqav2_eval: int = 500            # VQAv2 test examples (memory test)
    n_docvqa_eval: int = 300           # DocVQA test examples (memory test)
    data_seed: int = 1234              # the same in every run, so every run sees the same examples

    # --- training ------------------------------------------------------
    seed: int = 0                      # changes between repeats of the same setting
    epochs: int = 1                    # passes over the training data
    lr: float = 2e-4                   # learning rate, as in the paper's vision setting (Table 11)
    batch_size: int = 8                # examples per batch
    grad_accum: int = 2                # batches per update, so each update sees 8 × 2 = 16 examples
    warmup_ratio: float = 0.03         # the learning rate rises over the first 3% of steps
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0         # cap on update size, for stable training
    precision: str = "auto"            # "auto": bf16 if the GPU supports it (A40), else fp16 (T4)
    num_workers: int = 2               # CPU processes that prepare images in the background

    # --- testing -------------------------------------------------------
    eval_batch_size: int = 16
    max_new_tokens: int = 16           # longest answer the model may write, in tokens

    # --- files ---------------------------------------------------------
    out_root: str = "results"          # the notebook sets this to part1_milora/results

    def __post_init__(self):
        """Check the settings and fill in alpha if it was left as None."""
        assert self.method in {"lora", "pissa", "milora", "random"}, self.method
        assert self.placement in PLACEMENTS, self.placement
        if self.alpha is None:
            self.alpha = 2 * self.rank if self.method == "lora" else float(self.rank)

    @property
    def target_modules(self) -> str:
        """The layer-name pattern for this run's placement."""
        return PLACEMENTS[self.placement]

    @property
    def run_name(self) -> str:
        """A short name such as "milora_text_r16_s0"."""
        return f"{self.method}_{self.placement}_r{self.rank}_s{self.seed}"

    @property
    def run_dir(self) -> str:
        """The folder where this run saves its adapter, logs and scores."""
        return os.path.join(self.out_root, "runs", self.run_name)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["run_name"] = self.run_name
        return d

    def save(self, path: str):
        """Write the settings to a JSON file, as a record of the run."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
