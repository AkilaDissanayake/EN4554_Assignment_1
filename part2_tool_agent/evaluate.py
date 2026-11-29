"""Scoring for the agent (assignment Part 2, Step 3) and failure analysis (Step 4).

Metrics
  call_validity : (tool-needing requests) the first output parses as a tool call
  call_accuracy : (tool-needing requests) the episode's calls = expected calls
                  (right tools, right arguments; order-insensitive)
  abstention    : (no-tool requests) the model answers without calling a tool
  task_success  : (all requests) the final answer is correct end to end
                  (contains the expected numbers within 1% / expected strings)

Failure category (first problem found, "ok" if none):
  needs a tool : no_call, wrong_format, wrong_tool, wrong_argument, max_steps, ignored_result
  no tool      : unnecessary_call, wrong_answer
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter

from tools import norm_unit, safe_eval

_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def _close(a, b, rel=0.01, abs_tol=0.011):
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def _clean(s):
    s = str(s).strip().lower()
    return s[4:] if s.startswith("the ") else s


def args_match(name: str, got: dict, exp: dict) -> bool:
    try:
        if name == "calculator":
            return _close(safe_eval(got.get("expression", "")), safe_eval(exp["expression"]), rel=1e-4)
        if name == "convert_units":
            return (_close(got.get("value"), exp["value"], rel=1e-6)
                    and norm_unit(got.get("from_unit", "")) == norm_unit(exp["from_unit"])
                    and norm_unit(got.get("to_unit", "")) == norm_unit(exp["to_unit"]))
        if name == "get_weather":
            return (_clean(got.get("city", "")) == _clean(exp["city"])
                    and norm_unit(got.get("unit") or "celsius") == norm_unit(exp.get("unit", "celsius")))
        if name == "get_price":
            return _clean(got.get("product", "")) == _clean(exp["product"])
    except Exception:
        return False
    return False


def calls_match(made: list, expected: list):
    """Returns (names_ok, all_ok). Greedy order-insensitive matching."""
    if Counter(c["name"] for c in made) != Counter(c["name"] for c in expected):
        return False, False
    left = list(made)
    for e in expected:
        hit = next((m for m in left if m["name"] == e["name"] and args_match(e["name"], m["arguments"], e["arguments"])), None)
        if hit is None:
            return True, False
        left.remove(hit)
    return True, True


def answer_ok(final: str | None, numbers: list, strings: list) -> bool:
    if not final:
        return False
    text = final.lower()
    found = [n.replace(",", "") for n in _NUM_RE.findall(text)]
    for x in numbers:
        if not any(_close(f.rstrip("."), x) for f in found):
            return False
    for s in strings:
        if not any(alt in text for alt in s.split("|")):
            return False
    return True


def score_trace(row: dict, trace: dict) -> dict:
    steps = trace["steps"]
    made = [c for s in steps for c in s["calls"]]
    first = steps[0]["status"] if steps else "none"
    any_invalid = any(s["status"] == "invalid" for s in steps)
    needs_tool = len(row["expected_calls"]) > 0
    ans = answer_ok(trace["final"], row["answer_numbers"], row["answer_strings"])
    rec = {"id": row["id"], "category": row["category"], "needs_tool": needs_tool, "user": row["user"],
           "task_success": ans, "final": trace["final"], "calls": made,
           "expected_calls": row["expected_calls"], "raw_first": steps[0]["raw"] if steps else ""}
    if needs_tool:
        names_ok, all_ok = calls_match(made, row["expected_calls"])
        rec["call_validity"] = first == "valid"
        rec["call_accuracy"] = all_ok and not any_invalid
        if first == "none":
            fail = "no_call"
        elif any_invalid:
            fail = "wrong_format"
        elif not names_ok:
            fail = "wrong_tool"
        elif not all_ok:
            fail = "wrong_argument"
        elif trace["hit_max_steps"]:
            fail = "max_steps"
        elif not ans:
            fail = "ignored_result"
        else:
            fail = "ok"
    else:
        rec["abstention"] = first == "none"
        if first != "none":
            fail = "unnecessary_call"
        elif not ans or not (trace["final"] or "").strip():
            fail = "wrong_answer"
        else:
            fail = "ok"
    rec["failure"] = fail
    return rec


def run_eval(agent, test_rows, out_path=None, verbose_every=20):
    recs = []
    for i, row in enumerate(test_rows):
        trace = agent.run(row["user"])
        rec = score_trace(row, trace)
        rec["trace"] = trace
        recs.append(rec)
        if verbose_every and (i + 1) % verbose_every == 0:
            print(f"[eval] {i + 1}/{len(test_rows)}")
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(recs, f, indent=1)
    return recs


def summarize(recs) -> dict:
    tool = [r for r in recs if r["needs_tool"]]
    no_tool = [r for r in recs if not r["needs_tool"]]
    pct = lambda xs, k: 100.0 * sum(x[k] for x in xs) / max(len(xs), 1)
    return {"call_validity": pct(tool, "call_validity"), "call_accuracy": pct(tool, "call_accuracy"),
            "abstention": pct(no_tool, "abstention"), "task_success": pct(recs, "task_success"),
            "n_tool": len(tool), "n_no_tool": len(no_tool), "n": len(recs)}


def per_category(recs):
    import pandas as pd
    df = pd.DataFrame([{k: r.get(k) for k in ["category", "task_success", "call_accuracy", "abstention"]} for r in recs])
    return (df.groupby("category").mean(numeric_only=True) * 100).round(1)


def failure_table(base_recs, lora_recs):
    """Counts per failure category + fixed / not fixed / introduced by LoRA."""
    import pandas as pd
    b = {r["id"]: r["failure"] for r in base_recs}
    l = {r["id"]: r["failure"] for r in lora_recs}
    cats = sorted((set(b.values()) | set(l.values())) - {"ok"})
    rows = []
    for c in cats:
        rows.append({"failure": c,
                     "baseline": sum(v == c for v in b.values()),
                     "lora": sum(v == c for v in l.values()),
                     "fixed_by_lora": sum(b[i] == c and l[i] == "ok" for i in b),
                     "not_fixed": sum(b[i] == c and l[i] != "ok" for i in b),
                     "introduced_by_lora": sum(l[i] == c and b[i] == "ok" for i in b)})
    return pd.DataFrame(rows).set_index("failure")


def show_failures(recs, n=10):
    fails = [r for r in recs if r["failure"] != "ok"]
    for r in fails[:n]:
        print(f"--- [{r['failure']}] ({r['category']}) {r['user']}")
        print("    expected:", json.dumps(r["expected_calls"]))
        print("    made    :", json.dumps(r["calls"]))
        print("    first   :", r["raw_first"][:200].replace("\n", " "))
        print("    final   :", (r["final"] or "")[:200].replace("\n", " "))
    print(f"({len(fails)} failures total)")
