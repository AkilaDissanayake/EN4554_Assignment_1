"""Dataset subsets and collators.

Subsets (fixed by cfg.data_seed, identical for every run):
  target    : TextVQA  train      -> n_train            (fine-tuning)
  target_ev : TextVQA  validation -> n_target_eval      (target accuracy)
  vqav2     : VQAv2    validation -> n_vqav2_eval       (retention, never trained on)
  docvqa    : DocVQA   validation -> n_docvqa_eval      (retention, never trained on)

Each subset is streamed from the Hugging Face Hub once, normalised to
{id, image, question, answers[list[str]]} and cached with save_to_disk under
<out_root>/data, together with the list of example ids (for the report).
"""
from __future__ import annotations

import json
import os
from collections import Counter

import torch
from datasets import Dataset, Features, Image, Sequence, Value, load_from_disk, load_dataset

PROMPT_SUFFIX = "\nAnswer briefly with a single word or phrase."

SOURCES = {
    # name: (hub id, config, split, n-attr on Config)
    "textvqa_train": ("lmms-lab/textvqa", None, "train", "n_train"),
    "textvqa_val": ("lmms-lab/textvqa", None, "validation", "n_target_eval"),
    "vqav2_val": ("lmms-lab/VQAv2", None, "validation", "n_vqav2_eval"),
    "docvqa_val": ("lmms-lab/DocVQA", "DocVQA", "validation", "n_docvqa_eval"),
}

FEATURES = Features({
    "id": Value("string"),
    "image": Image(),
    "question": Value("string"),
    "answers": Sequence(Value("string")),
})


def _answers(ex) -> list[str]:
    a = ex.get("answers")
    if a is None:
        a = [ex.get("multiple_choice_answer", "")]
    out = []
    for x in a:
        out.append(x["answer"] if isinstance(x, dict) else str(x))
    return [x for x in out if x.strip()] or [""]


def _id(ex, name, i) -> str:
    for k in ("question_id", "questionId", "id"):
        if k in ex and ex[k] is not None:
            return f"{name}:{ex[k]}"
    return f"{name}:{i}"


def build_subset(name: str, n: int, seed: int, buffer_size: int = 1000) -> Dataset:
    # Streaming shuffle = random shard order + a shuffle buffer, so only a few
    # parquet shards are downloaded instead of the whole split.
    hub_id, conf, split, _ = SOURCES[name]
    stream = load_dataset(hub_id, conf, split=split, streaming=True)
    stream = stream.shuffle(seed=seed, buffer_size=buffer_size)
    rows = []
    for i, ex in enumerate(stream):
        if len(rows) >= n:
            break
        img = ex["image"]
        if img is None:
            continue
        rows.append({"id": _id(ex, name, i), "image": img.convert("RGB"),
                     "question": ex["question"], "answers": _answers(ex)})
    return Dataset.from_list(rows, features=FEATURES)


def load_subsets(cfg, names=tuple(SOURCES), must_exist: bool = False) -> dict[str, Dataset]:
    """must_exist=True is used by parallel jobs: they only read the cache,
    so several jobs never try to download and write the same files."""
    data_dir = os.path.join(cfg.out_root, "data")
    out = {}
    for name in names:
        n = getattr(cfg, SOURCES[name][3])
        path = os.path.join(data_dir, f"{name}_n{n}_seed{cfg.data_seed}")
        if os.path.exists(path):
            ds = load_from_disk(path)
        elif must_exist:
            raise FileNotFoundError(f"{path} missing - run the data cell in the notebook first")
        else:
            print(f"[data] building {name} (n={n}) ...")
            ds = build_subset(name, n, cfg.data_seed)
            ds.save_to_disk(path)
            with open(path + "_ids.json", "w") as f:
                json.dump(ds["id"], f)
        out[name] = ds
        print(f"[data] {name}: {len(ds)} examples")
    return out


def majority_answer(answers: list[str]) -> str:
    return Counter(a.strip().lower() for a in answers).most_common(1)[0][0]


# ----------------------------------------------------------------------------
# Chat formatting
# ----------------------------------------------------------------------------
def user_messages(question: str):
    return [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": question + PROMPT_SUFFIX},
    ]}]


def prompt_text(processor, question: str) -> str:
    return processor.apply_chat_template(user_messages(question), add_generation_prompt=True)


def full_text(processor, question: str, answer: str) -> str:
    msgs = user_messages(question) + [
        {"role": "assistant", "content": [{"type": "text", "text": answer}]}]
    return processor.apply_chat_template(msgs, add_generation_prompt=False)


class TrainCollator:
    """Right-padded batch; loss only on the assistant answer tokens.

    The prompt (system/user turn + image tokens + "Assistant:") is tokenised
    separately with the same image, and its length is used to mask labels.
    """

    def __init__(self, processor):
        self.p = processor

    def __call__(self, batch):
        self.p.tokenizer.padding_side = "right"
        images = [[ex["image"]] for ex in batch]
        answers = [majority_answer(ex["answers"]) for ex in batch]
        prompts = [prompt_text(self.p, ex["question"]) for ex in batch]
        fulls = [full_text(self.p, ex["question"], a) for ex, a in zip(batch, answers)]

        enc = self.p(text=fulls, images=images, return_tensors="pt", padding=True)
        p_ids = self.p(text=prompts, images=images, return_tensors="pt", padding=True)
        prompt_lens = p_ids["attention_mask"].sum(1)

        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        for i, L in enumerate(prompt_lens.tolist()):
            labels[i, :L] = -100
        # never train on image placeholder tokens
        img_tok = getattr(self.p, "image_token_id", None)
        if img_tok is None:
            img_tok = self.p.tokenizer.convert_tokens_to_ids("<image>")
        labels[enc["input_ids"] == img_tok] = -100
        enc["labels"] = labels
        return enc


class EvalCollator:
    """Left-padded prompts for batched greedy generation."""

    def __init__(self, processor):
        self.p = processor

    def __call__(self, batch):
        self.p.tokenizer.padding_side = "left"
        enc = self.p(text=[prompt_text(self.p, ex["question"]) for ex in batch],
                     images=[[ex["image"]] for ex in batch],
                     return_tensors="pt", padding=True)
        enc["ids"] = [ex["id"] for ex in batch]
        enc["answers"] = [list(ex["answers"]) for ex in batch]
        return enc


class TeacherForcedCollator(TrainCollator):
    """Same as TrainCollator (prompt + majority answer, answer-only mask).

    Used to compare token distributions of the fine-tuned and base model on
    the retention sets (vision analogue of MiLoRA Table 8).
    """


def move(batch, device, dtype=None):
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            v = v.to(device)
            if dtype is not None and v.is_floating_point():
                v = v.to(dtype)
            out[k] = v
    return out
