"""Downloads the dataset samples and turns examples into model inputs.

The four samples (the same examples in every run, fixed by cfg.data_seed):

    textvqa_train : TextVQA  train       n_train        used for training
    textvqa_val   : TextVQA  validation  n_target_eval  main test: did it learn the task?
    vqav2_val     : VQAv2    validation  n_vqav2_eval   memory test: never trained on
    docvqa_val    : DocVQA   validation  n_docvqa_eval  memory test: never trained on

Each sample is downloaded once from the Hugging Face Hub and given the same
simple format: {id, image, question, answers (list of strings)}.
It is then saved under <out_root>/data, together with a list of example ids
for the report. Later runs load it from disk.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import time
from collections import Counter

import torch
from datasets import Dataset, Features, Image, Sequence, Value, load_from_disk, load_dataset
from PIL import Image as PILImage

# Added after every question, so the model gives short answers that are easy to score.
PROMPT_SUFFIX = "\nAnswer briefly with a single word or phrase."

# Where each sample comes from.
SOURCES = {
    # name: (Hub dataset id, config name, split, Config field that holds the sample size)
    "textvqa_train": ("lmms-lab/textvqa", None, "train", "n_train"),
    "textvqa_val": ("lmms-lab/textvqa", None, "validation", "n_target_eval"),
    "vqav2_val": ("lmms-lab/VQAv2", None, "validation", "n_vqav2_eval"),
    "docvqa_val": ("lmms-lab/DocVQA", "DocVQA", "validation", "n_docvqa_eval"),
}

# The shared format every sample is converted to.
FEATURES = Features({
    "id": Value("string"),
    "image": Image(),
    "question": Value("string"),
    "answers": Sequence(Value("string")),
})


def _answers(ex) -> list[str]:
    """The list of correct answers. The datasets store them in slightly different ways."""
    a = ex.get("answers")
    if a is None:
        a = [ex.get("multiple_choice_answer", "")]
    out = []
    for x in a:
        # VQAv2 stores each answer as {"answer": ...}; the others store plain strings.
        out.append(x["answer"] if isinstance(x, dict) else str(x))
    return [x for x in out if x.strip()] or [""]


def _id(ex, name, i) -> str:
    """A unique id such as "vqav2_val:12345". Field names differ between datasets."""
    for k in ("question_id", "questionId", "id"):
        if k in ex and ex[k] is not None:
            return f"{name}:{ex[k]}"
    return f"{name}:{i}"


def _compact_image(img, max_side: int) -> dict:
    """Shrink an image so its longest side is at most `max_side`, and store it as JPEG.

    SmolVLM shrinks every image to this size anyway, so the model sees practically
    the same picture. Full-size PNGs made the 3000 training images bigger than
    2 GB, which the data library cannot store in one block ("offset overflow").
    JPEG at this size is about 10 times smaller and uses far less memory.
    """
    img = img.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), PILImage.LANCZOS)   # keeps the shape (aspect ratio)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return {"bytes": buf.getvalue(), "path": None}


def build_subset(name: str, n: int, seed: int, buffer_size: int = 1000, max_side: int = 1024) -> Dataset:
    """Download n random examples of one dataset.

    The data is streamed: files are read one at a time and shuffled in a small
    buffer, so only a few files are downloaded instead of the whole dataset.
    Images are shrunk to `max_side` pixels and stored as JPEG (see _compact_image).
    """
    hub_id, conf, split, _ = SOURCES[name]
    stream = load_dataset(hub_id, conf, split=split, streaming=True)
    stream = stream.shuffle(seed=seed, buffer_size=buffer_size)
    rows = []
    t0 = time.time()
    # The first examples take longest: the shuffle buffer must fill up first.
    print(f"[data] {name}: downloading (the first progress line can take a few minutes) ...", flush=True)
    for i, ex in enumerate(stream):
        if len(rows) >= n:
            break
        img = ex["image"]
        if img is None:                       # skip the rare example without an image
            continue
        rows.append({"id": _id(ex, name, i), "image": _compact_image(img, max_side),
                     "question": ex["question"], "answers": _answers(ex)})
        if len(rows) % 250 == 0 or len(rows) == n:   # show progress, so it is clear it is not stuck
            print(f"[data] {name}: {len(rows)}/{n} examples ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print(f"[data] {name}: saving to disk ...", flush=True)
    return Dataset.from_list(rows, features=FEATURES)


def load_subsets(cfg, names=tuple(SOURCES), must_exist: bool = False) -> dict[str, Dataset]:
    """Load every sample from disk, downloading it first if needed.

    Parallel jobs pass must_exist=True. They only read what the notebook already
    downloaded, so two jobs never try to download and write the same files.
    """
    data_dir = os.path.join(cfg.out_root, "data")
    os.makedirs(data_dir, exist_ok=True)
    out = {}
    for name in names:
        n = getattr(cfg, SOURCES[name][3])
        # The folder name includes the size and seed, so changing either makes a new sample.
        path = os.path.join(data_dir, f"{name}_n{n}_seed{cfg.data_seed}")
        if os.path.exists(path):
            ds = load_from_disk(path)
        elif must_exist:
            raise FileNotFoundError(f"{path} missing - run the data cell in the notebook first")
        else:
            print(f"[data] building {name} (n={n}) ...")
            ds = build_subset(name, n, cfg.data_seed, max_side=cfg.image_longest_edge)
            with open(path + "_ids.json", "w") as f:
                json.dump(list(ds["id"]), f)   # list(): newer `datasets` returns a Column object
            # Save to a temporary folder first, then rename it. Renaming is instant, so if
            # the notebook is stopped while saving, no half-saved folder is ever left behind.
            tmp = path + ".tmp"
            shutil.rmtree(tmp, ignore_errors=True)      # left over from an earlier stop
            ds.save_to_disk(tmp)
            os.rename(tmp, path)
            ds = load_from_disk(path)
        out[name] = ds
        print(f"[data] {name}: {len(ds)} examples")
    return out


def majority_answer(answers: list[str]) -> str:
    """The answer given most often by the human annotators. Used as the training target."""
    return Counter(a.strip().lower() for a in answers).most_common(1)[0][0]


# ----------------------------------------------------------------------------
# Turning a question into the chat format SmolVLM expects
# ----------------------------------------------------------------------------
def user_messages(question: str):
    """One user turn: the image followed by the question."""
    return [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": question + PROMPT_SUFFIX},
    ]}]


def prompt_text(processor, question: str) -> str:
    """The text the model sees before it answers, ending with "Assistant:"."""
    return processor.apply_chat_template(user_messages(question), add_generation_prompt=True)


def full_text(processor, question: str, answer: str) -> str:
    """The prompt followed by the correct answer. Used for training."""
    msgs = user_messages(question) + [
        {"role": "assistant", "content": [{"type": "text", "text": answer}]}]
    return processor.apply_chat_template(msgs, add_generation_prompt=False)


class TrainCollator:
    """Builds one training batch.

    The model should only learn to write the answer, not to repeat the question.
    So every token that is not part of the answer gets the label -100,
    which tells the loss to ignore it.

    To find where the answer starts, we also process the prompt on its own
    (with the same image) and count its tokens. Padding is added on the right,
    so the prompt always sits at the start of each row.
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
        prompt_lens = p_ids["attention_mask"].sum(1)         # prompt length of each row

        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100           # ignore padding
        for i, L in enumerate(prompt_lens.tolist()):
            labels[i, :L] = -100                             # ignore the prompt
        # Also ignore the image placeholder tokens.
        img_tok = getattr(self.p, "image_token_id", None)
        if img_tok is None:
            img_tok = self.p.tokenizer.convert_tokens_to_ids("<image>")
        labels[enc["input_ids"] == img_tok] = -100
        enc["labels"] = labels
        return enc


class EvalCollator:
    """Builds one test batch: prompts only, so the model writes the answer.

    Padding goes on the left here, so every prompt ends at the same position
    and the model can continue all of them at once.
    """

    def __init__(self, processor):
        self.p = processor

    def __call__(self, batch):
        self.p.tokenizer.padding_side = "left"
        enc = self.p(text=[prompt_text(self.p, ex["question"]) for ex in batch],
                     images=[[ex["image"]] for ex in batch],
                     return_tensors="pt", padding=True)
        # Kept alongside the tensors for scoring; move() drops them before the model sees the batch.
        enc["ids"] = [ex["id"] for ex in batch]
        enc["answers"] = [list(ex["answers"]) for ex in batch]
        return enc


class TeacherForcedCollator(TrainCollator):
    """Same as TrainCollator: the prompt plus the correct answer, scored on the answer only.

    Used on the memory tests to compare how the trained model and the original
    model would predict the same answer (our version of the paper's Table 8).
    """


def move(batch, device, dtype=None):
    """Move every tensor in a batch to the GPU. Non-tensor items (ids, answers) are dropped."""
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            v = v.to(device)
            if dtype is not None and v.is_floating_point():
                v = v.to(dtype)
            out[k] = v
    return out
