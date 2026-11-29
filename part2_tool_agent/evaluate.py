"""Scoring the assistant (assignment Part 2, Step 3) and sorting its mistakes (Step 4).

The four scores
---------------
  call_validity : is the first tool call written in the right format?
                  (counted on requests that need a tool)
  call_accuracy : did it make exactly the expected calls, with the right inputs?
                  The order of the calls does not matter.
                  (counted on requests that need a tool)
  abstention    : did it answer directly, without calling a tool?
                  (counted on requests that need no tool)
  task_success  : is the final answer correct? It must contain the expected
                  numbers (within 1%) or the expected words.
                  (counted on all requests)

Mistake labels (the first problem found; "ok" if there is none)
---------------------------------------------------------------
  needs a tool : no_call, wrong_format, wrong_tool, wrong_argument, max_steps, ignored_result
  needs none   : unnecessary_call, wrong_answer
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter

from tools import norm_unit, safe_eval

# Finds numbers in text, such as "-3", "1,250" or "49.99".
_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def _close(a, b, rel=0.01, abs_tol=0.011):
    """True if a and b are the same number, allowing a small difference (1% by default)."""
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def _clean(s):
    """Lower-case and drop a leading "the ", so "The Atlas Backpack" matches "atlas backpack"."""
    s = str(s).strip().lower()
    return s[4:] if s.startswith("the ") else s


def args_match(name: str, got: dict, exp: dict) -> bool:
    """Are the model's tool inputs (`got`) the same as the expected ones (`exp`)?

    Each tool has its own sensible rule. For example, the calculator accepts any
    expression with the same result, so "3*4" matches "4 * 3".
    """
    try:
        if name == "calculator":
            return _close(safe_eval(got.get("expression", "")), safe_eval(exp["expression"]), rel=1e-4)
        if name == "convert_units":
            # Unit names are compared after cleaning, so "miles" matches "mile".
            return (_close(got.get("value"), exp["value"], rel=1e-6)
                    and norm_unit(got.get("from_unit", "")) == norm_unit(exp["from_unit"])
                    and norm_unit(got.get("to_unit", "")) == norm_unit(exp["to_unit"]))
        if name == "get_weather":
            # A missing unit means celsius (the tool's default).
            return (_clean(got.get("city", "")) == _clean(exp["city"])
                    and norm_unit(got.get("unit") or "celsius") == norm_unit(exp.get("unit", "celsius")))
        if name == "get_price":
            return _clean(got.get("product", "")) == _clean(exp["product"])
    except Exception:
        return False
    return False


def calls_match(made: list, expected: list):
    """Compare the calls the model made with the expected calls.

    Returns two answers:
      names_ok : the right tools, the right number of times
      all_ok   : also the right inputs for every call
    Order does not matter: each expected call is matched with any unused call that fits.
    """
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
    """Is the final answer correct?

    It must contain every expected number (within 1%) and every expected word.
    An expected word may list alternatives with "|", e.g. "red|blue|yellow".
    """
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
    """Score one finished conversation and give it a mistake label.

    `row` is the test example (with the expected calls and answer).
    `trace` is the record returned by Agent.run().
    """
    steps = trace["steps"]
    made = [c for s in steps for c in s["calls"]]            # every call, from every step
    first = steps[0]["status"] if steps else "none"          # what the model did first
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
        # The checks run in order, and the first problem found becomes the label.
        if first == "none":
            fail = "no_call"              # answered without using a tool
        elif any_invalid:
            fail = "wrong_format"         # a tool call was written wrongly
        elif not names_ok:
            fail = "wrong_tool"           # wrong tool, or wrong number of calls
        elif not all_ok:
            fail = "wrong_argument"       # right tool, wrong inputs
        elif trace["hit_max_steps"]:
            fail = "max_steps"            # never gave a final answer
        elif not ans:
            fail = "ignored_result"       # calls were right, but the final answer was wrong
        else:
            fail = "ok"
    else:
        rec["abstention"] = first == "none"
        if first != "none":
            fail = "unnecessary_call"     # used a tool when none was needed
        elif not ans or not (trace["final"] or "").strip():
            fail = "wrong_answer"         # no tool, but the answer was wrong or empty
        else:
            fail = "ok"
    rec["failure"] = fail
    return rec


def run_eval(agent, test_rows, out_path=None, verbose_every=20):
    """Run the assistant on every test request and score each one.

    If `out_path` is given, all results (including full conversations) are saved there.
    """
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
    """The four scores as percentages, plus how many requests each was counted on."""
    tool = [r for r in recs if r["needs_tool"]]
    no_tool = [r for r in recs if not r["needs_tool"]]
    pct = lambda xs, k: 100.0 * sum(x[k] for x in xs) / max(len(xs), 1)
    return {"call_validity": pct(tool, "call_validity"), "call_accuracy": pct(tool, "call_accuracy"),
            "abstention": pct(no_tool, "abstention"), "task_success": pct(recs, "task_success"),
            "n_tool": len(tool), "n_no_tool": len(no_tool), "n": len(recs)}


def per_category(recs):
    """The scores split by type of request (weather, calculator, no tool, ...), in %.

    A score that does not apply to a type (e.g. abstention for weather requests) is left blank.
    """
    import pandas as pd
    cols = ["task_success", "call_accuracy", "abstention"]
    # Turn True/False into 1.0/0.0 and "does not apply" into NaN (blank), so averages work.
    df = pd.DataFrame([{"category": r["category"],
                        **{k: (float(r[k]) if r.get(k) is not None else float("nan")) for k in cols}}
                       for r in recs])
    out = (df.groupby("category")[cols].mean() * 100).round(1)
    out["n"] = df.groupby("category").size()      # number of test requests of this type
    return out


def failure_table(base_recs, lora_recs):
    """For each mistake label: how often it happened before and after LoRA,
    and how many LoRA fixed, did not fix, or newly caused."""
    import pandas as pd
    b = {r["id"]: r["failure"] for r in base_recs}     # label per request, before
    l = {r["id"]: r["failure"] for r in lora_recs}     # label per request, after
    cats = sorted((set(b.values()) | set(l.values())) - {"ok"})
    cols = ["baseline", "lora", "fixed_by_lora", "not_fixed", "introduced_by_lora"]
    if not cats:                                    # neither model made any mistake
        return pd.DataFrame(columns=cols).rename_axis("failure")
    rows = []
    for c in cats:
        rows.append({"failure": c,
                     "baseline": sum(v == c for v in b.values()),
                     "lora": sum(v == c for v in l.values()),
                     "fixed_by_lora": sum(b[i] == c and l[i] == "ok" for i in b),
                     "not_fixed": sum(b[i] == c and l[i] != "ok" for i in b),
                     "introduced_by_lora": sum(l[i] == c and b[i] == "ok" for i in b)})
    return pd.DataFrame(rows).set_index("failure")


def failures_frame(recs, n=12):
    """The first n failed requests as a table: mistake label, request, expected vs. actual calls, final answer."""
    import pandas as pd
    fmt = lambda calls: "; ".join(f"{c['name']}({json.dumps(c['arguments'])})" for c in calls) or "-"
    rows = [{"mistake": r["failure"], "type": r["category"], "request": r["user"],
             "expected calls": fmt(r["expected_calls"]), "calls made": fmt(r["calls"]),
             "final answer": (r["final"] or "-").replace("\n", " ")[:200]}
            for r in recs if r["failure"] != "ok"]
    print(f"{len(rows)} failed requests out of {len(recs)}. Showing the first {min(n, len(rows))}.")
    return pd.DataFrame(rows[:n], index=range(1, min(n, len(rows)) + 1))


def show_failures(recs, n=10):
    """Print the first n failed requests: what was expected and what the model did."""
    fails = [r for r in recs if r["failure"] != "ok"]
    for r in fails[:n]:
        print(f"--- [{r['failure']}] ({r['category']}) {r['user']}")
        print("    expected:", json.dumps(r["expected_calls"]))
        print("    made    :", json.dumps(r["calls"]))
        print("    first   :", r["raw_first"][:200].replace("\n", " "))
        print("    final   :", (r["final"] or "")[:200].replace("\n", " "))
    print(f"({len(fails)} failures total)")
