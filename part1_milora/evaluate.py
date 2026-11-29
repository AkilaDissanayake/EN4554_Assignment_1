"""Evaluation tied to the claim "MiLoRA forgets less".

Metrics
  * vqa_acc  : standard VQA accuracy (TextVQA, VQAv2)   -> target / retention accuracy
  * anls     : ANLS (DocVQA)                            -> retention accuracy
  * kl_to_base / ce_to_base : teacher-forced, on answer tokens of the retention
               sets, the fine-tuned model vs. the *original* model's next-token
               distribution. ce_to_base = H(p_base, p_ft) is the vision analogue
               of MiLoRA Table 8 (cross-entropy against the base model's
               predictions); kl_to_base removes the base model's own entropy.
  * retention drop = base score - fine-tuned score (computed in the notebook).
"""
from __future__ import annotations

import json
import os
import re

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import EvalCollator, TeacherForcedCollator, move

# ----------------------------------------------------------------------------
# Answer normalisation (follows the official VQA evaluation script)
# ----------------------------------------------------------------------------
_CONTRACTIONS = {"dont": "don't", "doesnt": "doesn't", "isnt": "isn't", "arent": "aren't",
                 "cant": "can't", "wont": "won't", "im": "i'm", "ive": "i've", "youre": "you're"}
_NUMBERS = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
            "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
_ARTICLES = {"a", "an", "the"}
_PUNCT = re.compile(r"[;/\[\]\"{}()=+\\_\-><@`,?!*#%^&$:~|]")
_PERIOD = re.compile(r"(?!<=\d)(\.)(?!\d)")


def normalize(ans: str) -> str:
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
    """Official VQA accuracy: mean over 10 leave-one-out subsets of min(1, #match/3)."""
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
    p = pred.strip().lower()
    best = 0.0
    for g in gts:
        g = g.strip().lower()
        if not g and not p:
            return 1.0
        nl = _levenshtein(p, g) / max(len(p), len(g), 1)
        best = max(best, 1.0 - nl if nl < tau else 0.0)
    return best


METRIC = {"textvqa_val": vqa_accuracy, "vqav2_val": vqa_accuracy, "docvqa_val": anls}


# ----------------------------------------------------------------------------
# Generation-based accuracy
# ----------------------------------------------------------------------------
def _autocast(dev, enabled=True):
    return torch.autocast(dev.type, dtype=torch.float16, enabled=enabled and dev.type == "cuda")


@torch.no_grad()
def generate_answers(model, processor, ds, batch_size=16, max_new_tokens=16, num_workers=2):
    model.eval()
    dev = next(model.parameters()).device
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    collate_fn=EvalCollator(processor), num_workers=num_workers)
    rows = []
    for batch in dl:
        inputs = move(batch, dev)
        with _autocast(dev):
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]
        preds = processor.batch_decode(new, skip_special_tokens=True)
        for i, p in zip(batch["ids"], preds):
            rows.append({"id": i, "pred": p.strip()})
    for r, ex in zip(rows, ds):
        r["answers"] = list(ex["answers"])
    return rows


def score(rows, metric_fn) -> float:
    return 100.0 * sum(metric_fn(r["pred"], r["answers"]) for r in rows) / max(len(rows), 1)


# ----------------------------------------------------------------------------
# Distribution shift w.r.t. the original model (vision analogue of Table 8)
# ----------------------------------------------------------------------------
@torch.no_grad()
def distribution_shift(model, base_model, processor, ds, batch_size=8, num_workers=2) -> dict:
    """Teacher-forced on (prompt + majority answer); answer-token positions only."""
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
        mask = labels[:, 1:] != -100                       # predict token t+1 from t
        with _autocast(dev):
            lf = model(**inputs).logits[:, :-1][mask].float()
            lb = base_model(**inputs).logits[:, :-1][mask].float()
        logp_f = F.log_softmax(lf, -1)
        logp_b = F.log_softmax(lb, -1)
        p_b = logp_b.exp()
        kl_sum += (p_b * (logp_b - logp_f)).sum().item()
        ce_base_sum += -(p_b * logp_f).sum().item()
        ce_gt_sum += F.nll_loss(logp_f, labels[:, 1:][mask], reduction="sum").item()
        n_tok += mask.sum().item()
    return {"kl_to_base": kl_sum / n_tok, "ce_to_base": ce_base_sum / n_tok,
            "ce_gt": ce_gt_sum / n_tok, "n_tokens": n_tok}


# ----------------------------------------------------------------------------
# Full evaluation of one model
# ----------------------------------------------------------------------------
def evaluate_model(model, processor, eval_sets: dict, cfg, out_dir: str,
                   base_model=None, retention=("vqav2_val", "docvqa_val")) -> dict:
    """Accuracy on every eval set (+ distribution shift on retention sets if a
    base model is given). Results are cached in <out_dir>/metrics.json."""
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
