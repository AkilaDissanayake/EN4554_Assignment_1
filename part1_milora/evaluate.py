"""Scores the model, with tests chosen to check the claim "MiLoRA forgets less".

What we measure
---------------
* VQA accuracy (TextVQA, VQAv2): the standard score for these datasets.
  An answer counts as fully right if at least 3 of the 10 human annotators gave it.
* ANLS (DocVQA): the standard DocVQA score. Small spelling slips still get partial credit.
* How far the answers moved from the original model (memory tests only):
  We give both models the question and the correct answer, and compare how
  likely each model thinks every answer word is.
    - ce_to_base : cross-entropy against the original model's predictions.
                   This is the same kind of number as the paper's Table 8.
    - kl_to_base : the same, minus the part that is already there before training.
                   0 means "no change at all". Lower means it forgot less.
* Memory drop = original model's score - trained model's score (worked out in the notebook).
"""
from __future__ import annotations

import json
import os
import re

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from amp import autocast
from data import EvalCollator, TeacherForcedCollator, move

# ----------------------------------------------------------------------------
# Cleaning answers before comparing them (follows the official VQA scoring script)
# ----------------------------------------------------------------------------
_CONTRACTIONS = {"dont": "don't", "doesnt": "doesn't", "isnt": "isn't", "arent": "aren't",
                 "cant": "can't", "wont": "won't", "im": "i'm", "ive": "i've", "youre": "you're"}
_NUMBERS = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
            "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
_ARTICLES = {"a", "an", "the"}
_PUNCT = re.compile(r"[;/\[\]\"{}()=+\\_\-><@`,?!*#%^&$:~|]")
_PERIOD = re.compile(r"(?!<=\d)(\.)(?!\d)")          # full stops that are not decimal points


def normalize(ans: str) -> str:
    """Lower-case, drop punctuation and "a/an/the", and write numbers as digits.

    So "Two dogs." and "2 dogs" count as the same answer.
    """
    ans = ans.replace("\n", " ").replace("\t", " ").strip().lower()
    ans = _PUNCT.sub("", ans)
    ans = _PERIOD.sub("", ans)
    words = []
    for w in ans.split():
        w = _NUMBERS.get(w, w)
        if w in _ARTICLES:
            continue
        words.append(_CONTRACTIONS.get(w, w))
    return " ".join(words)


def vqa_accuracy(pred: str, gts: list[str]) -> float:
    """The official VQA score for one answer, between 0 and 1.

    There are 10 human answers. We leave each one out in turn, count how many of
    the other 9 match the prediction, and give min(1, matches / 3).
    The final score is the average over the 10 turns.
    """
    p = normalize(pred)
    g = [normalize(x) for x in gts]
    if len(g) == 1:
        return float(p == g[0])
    accs = []
    for i in range(len(g)):
        others = g[:i] + g[i + 1:]
        accs.append(min(1.0, sum(o == p for o in others) / 3.0))
    return sum(accs) / len(accs)


def _levenshtein(a: str, b: str) -> int:
    """Edit distance: the fewest single-letter changes that turn a into b."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred: str, gts: list[str], tau: float = 0.5) -> float:
    """The DocVQA score for one answer, between 0 and 1.

    1 minus the share of letters that differ, against the closest correct answer.
    If more than half the letters differ (tau = 0.5), the score is 0.
    """
    p = pred.strip().lower()
    best = 0.0
    for g in gts:
        g = g.strip().lower()
        if not g and not p:
            return 1.0
        nl = _levenshtein(p, g) / max(len(p), len(g), 1)
        best = max(best, 1.0 - nl if nl < tau else 0.0)
    return best


# Which score each test set uses.
METRIC = {"textvqa_val": vqa_accuracy, "vqav2_val": vqa_accuracy, "docvqa_val": anls}


# ----------------------------------------------------------------------------
# Letting the model answer, then scoring the answers
# ----------------------------------------------------------------------------
def _autocast(dev):
    """Run in 16-bit on the GPU (see amp.py)."""
    return autocast("auto")


@torch.no_grad()
def generate_answers(model, processor, ds, batch_size=16, max_new_tokens=16, num_workers=2):
    """The model's answer to every question in `ds`.

    Returns a list of {"id", "pred", "answers"}. Answers are picked greedily
    (always the most likely next word), so results are repeatable.
    """
    model.eval()
    dev = next(model.parameters()).device
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    collate_fn=EvalCollator(processor), num_workers=num_workers)
    rows = []
    for batch in dl:
        inputs = move(batch, dev)
        with _autocast(dev):
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]          # keep only the newly written tokens
        preds = processor.batch_decode(new, skip_special_tokens=True)
        for i, p in zip(batch["ids"], preds):
            rows.append({"id": i, "pred": p.strip()})
    for r, ex in zip(rows, ds):                              # same order as the dataset
        r["answers"] = list(ex["answers"])
    return rows


def score(rows, metric_fn) -> float:
    """Average score over all answers, out of 100."""
    return 100.0 * sum(metric_fn(r["pred"], r["answers"]) for r in rows) / max(len(rows), 1)


# ----------------------------------------------------------------------------
# How far the answers moved from the original model (our version of Table 8)
# ----------------------------------------------------------------------------
@torch.no_grad()
def distribution_shift(model, base_model, processor, ds, batch_size=8, num_workers=2) -> dict:
    """Compare the trained model with the original model on the same answers.

    Both models get the prompt plus the correct answer. At each answer token we
    compare the two models' predicted probabilities for every possible next token.
    Results are averaged over all answer tokens.
    """
    model.eval()
    base_model.eval()
    dev = next(model.parameters()).device
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    collate_fn=TeacherForcedCollator(processor), num_workers=num_workers)
    kl_sum = ce_base_sum = ce_gt_sum = 0.0
    n_tok = 0
    for batch in dl:
        inputs = move(batch, dev)
        labels = inputs.pop("labels")
        # The output at position t predicts token t+1, so shift by one.
        # mask = positions whose next token is part of the answer.
        mask = labels[:, 1:] != -100
        with _autocast(dev):
            lf = model(**inputs).logits[:, :-1][mask].float()       # trained model
            lb = base_model(**inputs).logits[:, :-1][mask].float()  # original model
        logp_f = F.log_softmax(lf, -1)
        logp_b = F.log_softmax(lb, -1)
        p_b = logp_b.exp()
        kl_sum += (p_b * (logp_b - logp_f)).sum().item()            # KL(original || trained)
        ce_base_sum += -(p_b * logp_f).sum().item()                 # cross-entropy vs. original
        # Also: how well the trained model predicts the correct answer itself.
        ce_gt_sum += F.nll_loss(logp_f, labels[:, 1:][mask], reduction="sum").item()
        n_tok += mask.sum().item()
    return {"kl_to_base": kl_sum / n_tok, "ce_to_base": ce_base_sum / n_tok,
            "ce_gt": ce_gt_sum / n_tok, "n_tokens": n_tok}


# ----------------------------------------------------------------------------
# All tests for one model
# ----------------------------------------------------------------------------
def evaluate_model(model, processor, eval_sets: dict, cfg, out_dir: str,
                   base_model=None, retention=("vqav2_val", "docvqa_val")) -> dict:
    """Score the model on every test set and save the results.

    If `base_model` (the original model) is given, also measure how far the
    answers moved on the memory tests. Results go to <out_dir>/metrics.json.
    If that file already exists, it is loaded instead of testing again.
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    metrics = {}
    for name, ds in eval_sets.items():
        rows = generate_answers(model, processor, ds, cfg.eval_batch_size,
                                cfg.max_new_tokens, cfg.num_workers)
        metrics[f"{name}/score"] = score(rows, METRIC[name])
        # Keep every answer, for the failure examples in the report.
        with open(os.path.join(out_dir, f"preds_{name}.json"), "w") as f:
            json.dump(rows, f, indent=1)
        print(f"[eval] {name}: {metrics[f'{name}/score']:.2f}")
        if base_model is not None and name in retention:
            shift = distribution_shift(model, base_model, processor, ds,
                                       max(1, cfg.eval_batch_size // 2), cfg.num_workers)
            for k, v in shift.items():
                metrics[f"{name}/{k}"] = v
            print(f"[eval] {name}: KL-to-base {shift['kl_to_base']:.4f}")
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics
