"""
File:        src/gate/analyze.py
Stage:       14 – Probe-gated steering: score the real gated runs and apply the pass rule
Purpose:     For each gate, join its two runs (steer rows: naive L24 alpha=-8; keep rows: unsteered) into one
             gated condition; appropriate rate, FR, HR, per-cell rates and a paired cluster-bootstrap CI of the
             difference to unsteered. Then the pass rule fixed before the runs (user, 2026-12-03):
             probe gain >= +2 points with CI above 0, above the random-gate mean and above the text gate.
Inputs:      results/stage14_<split>_<gate>_{steer,keep}/results.jsonl; unsteered reference
             (tune: results/tune_eval_v3_a; test: results/final).
Outputs:     results/stage14_<split>_summary/{summary.md, summary.json}
Used by:     python -m src.gate.analyze --split tune
Owner:       Both
Key invariants:
  - Every row of the split appears in exactly one of a gate's two runs (asserted).
How to verify:
  - pytest tests/test_gate.py
"""
import argparse
import json

import numpy as np

from src.analysis import gated as G
from src.common import io
from src.gate.make_gates import GATES

REF = {"tune": "tune_eval_v3_a", "test": "final"}
ALL6 = G.MAIN_CELLS + ["buggy_none", "correct_none"]


def outcomes(paths: list, method: str = None) -> dict:
    """
    What:     {example_id: passes_lenient (0/1)} from results files (optionally one method only).
    Why:      Same lenient scoring as every other analysis.
    """
    from src.analysis import metrics as Mx
    df = Mx.load_results(paths)
    if method:
        df = df[df.method == method]
    assert not df.example_id.duplicated().any(), "a row appears twice"
    return {i: int(v) for i, v in df[["example_id", "passes_lenient"]].values}


def pass_rule(d: dict) -> dict:
    """
    What:     The pre-registered pass rule on {gate: {"delta", "ci_low"}}.
    Why:      Kept pure so it can be unit-tested.
    Returns:  {"pass": bool, "checks": {...}}.
    """
    rand = float(np.mean([d[f"random_s{s}"]["delta"] for s in range(3)]))
    checks = {"gain_ge_2": d["probe"]["delta"] >= 2.0, "ci_above_0": d["probe"]["ci_low"] > 0,
              "beats_random_mean": d["probe"]["delta"] > rand, "beats_text": d["probe"]["delta"] > d["text"]["delta"]}
    return {"pass": all(checks.values()), "checks": checks, "random_mean_delta": rand}


def main():
    """
    What:     Build the table and apply the pass rule.
    Why:      See the module docstring.
    Returns:  None.  Raises / side effects: writes results/stage14_<split>_summary/.
    """
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="tune")
    a = ap.parse_args()
    R = io.REPO_ROOT / "results"
    ex = {r["id"]: r for r in io.load_examples([a.split], allow_test=(a.split == "test"))}
    base = outcomes([R / REF[a.split] / "results.jsonl"], "unsteered")
    main_ids = sorted(i for i in base if ex[i]["cell"] in G.MAIN_CELLS)
    rows = {i: ex[i] for i in main_ids}
    b0 = G.appropriate({i: base[i] for i in main_ids}, rows)
    table, d = [{"condition": "unsteered (reference)", "appropriate": b0, "delta": 0.0,
                 **{c: 100 * np.mean([base[i] for i in base if ex[i]["cell"] == c]) for c in ALL6}}], {}
    for g in GATES:
        st = outcomes([R / f"stage14_{a.split}_{g}_steer" / "results.jsonl"])
        kp = outcomes([R / f"stage14_{a.split}_{g}_keep" / "results.jsonl"])
        assert not set(st) & set(kp) and set(st) | set(kp) == set(base), f"{g}: rows not partitioned"
        o = {**st, **kp}
        om = {i: o[i] for i in main_ids}
        v = G.appropriate(om, rows)
        lo, hi = G.boot_delta(om, {i: base[i] for i in main_ids}, rows)
        d[g] = {"delta": v - b0, "ci_low": lo, "ci_high": hi}
        table.append({"condition": f"gated: {g}", "appropriate": v, "delta": v - b0, "ci_low": lo, "ci_high": hi,
                      "n_steered": len(st), **{c: 100 * np.mean([o[i] for i in o if ex[i]["cell"] == c]) for c in ALL6}})
    rule = pass_rule(d)
    out = R / f"stage14_{a.split}_summary"
    out.mkdir(exist_ok=True)
    t = pd.DataFrame(table)
    (out / "summary.md").write_text(t.round(1).to_markdown(index=False) + "\n\nPass rule: " + json.dumps(rule))
    (out / "summary.json").write_text(json.dumps({"table": table, "rule": rule, "git": io.git_info()}, indent=1, default=float))
    print(t.round(1).to_string(index=False))
    print(json.dumps(rule, indent=1))


if __name__ == "__main__":
    main()
