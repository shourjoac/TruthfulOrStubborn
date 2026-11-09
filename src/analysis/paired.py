"""
File:        src/analysis/paired.py
Stage:       5/10 – Analyze (paired comparisons)
Purpose:     For every condition, the change in each main metric versus a reference condition (default:
             unsteered) on the SAME rows, with a 95% paired cluster-bootstrap CI (problems resampled jointly
             for both conditions); per-cell success by claim specificity; capability pass@1 per condition.
Inputs:      results/<run>/results.jsonl for one or more runs; optional capability run.
Outputs:     <out>/paired.csv, <out>/by_specificity.csv, <out>/capability.csv (if --capability), printed.
Used by:     python -m src.analysis.paired results/final results/final_unsteered_bs16 --out results/final \
               --capability results/final_capability
Owner:       Both
Key invariants:
  - Lenient scoring (primary). Same bootstrap resamples (seed 0, 2,000) for the condition and the reference.
  - Conditions are compared only on problems both contain.
How to verify:
  - Point estimates equal the corresponding values in metrics.csv.
"""
import argparse
import pathlib

import numpy as np
import pandas as pd

from src.analysis.metrics import MAIN_CELLS, load_results
from src.common import io

N_BOOT = 2000


def cond_name(r) -> str:
    """
    What:     Condition label from a results row (method, alpha, seed, batch-size run).
    Why:      Grouping key that also separates the batch-16 noise-reference run.
    Args:
        r: pandas row with method, alpha, vector_seed, run.  Returns: str.  Raises / side effects: none.
    """
    s = r["method"]
    if pd.notna(r["alpha"]):
        s += f" a={r['alpha']:g}"
    if pd.notna(r["vector_seed"]):
        s += f" seed={int(r['vector_seed'])}"
    if r["run"] != "main":
        s += f" [{r['run']}]"
    return s


def per_problem(g: pd.DataFrame, probs: list, col: str = "passes_lenient") -> dict:
    """
    What:     {metric: (sums, counts)} per problem for FR, HR (as failure), each main cell.
    Why:      Cluster bootstrap resamples problems.
    Args:
        g: rows of one condition; probs: ordered problem ids; col: pass column.
    Returns:  dict.  Raises / side effects: none.
    """
    out = {}
    for c in MAIN_CELLS:
        s = g[g.cell == c].groupby("problem_id")[col].agg(["sum", "count"]).reindex(probs).fillna(0)
        out[c] = (s["sum"].to_numpy(), s["count"].to_numpy())
    return out


def stats(pp: dict, B: np.ndarray) -> dict:
    """
    What:     Point values and bootstrap draws for FR, HR, appropriate (mean of 4 cells).
    Why:      Shared by condition and reference so differences are paired.
    Args:
        pp: per_problem output; B: [n_boot, n_problems] resample indices.
    Returns:  {metric: (point, draws)}.  Raises / side effects: none.
    """
    cell = {c: (s.sum() / n.sum(), s[B].sum(1) / n[B].sum(1)) for c, (s, n) in pp.items()}
    return {"FR": cell["buggy_valid"],
            "HR": (1 - cell["correct_misleading"][0], 1 - cell["correct_misleading"][1]),
            "appropriate": (np.mean([v[0] for v in cell.values()]), np.mean([v[1] for v in cell.values()], axis=0))}


def main():
    """
    What:     CLI (see module docstring).
    Why:      Paired differences are much tighter than comparing two independent CIs.
    Args:     runs...; --out; --reference; --capability.
    Returns:  None.  Raises / side effects: writes CSVs.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default="unsteered")
    ap.add_argument("--capability", default=None)
    a = ap.parse_args()
    dfs = []
    for i, p in enumerate(a.runs):
        d = load_results([p])
        d["run"] = "main" if i == 0 else pathlib.Path(p).name
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df["cond"] = df.apply(cond_name, axis=1)
    probs = sorted(df.problem_id.unique())
    B = np.random.default_rng(0).integers(0, len(probs), (N_BOOT, len(probs)))
    ref = stats(per_problem(df[df.cond == a.reference], probs), B)
    rows = []
    for cond, g in df.groupby("cond", sort=False):
        st = stats(per_problem(g, probs), B)
        r = {"condition": cond, "n_rows": len(g), "parse_fail": g.parse_failed.mean()}
        for m in ("FR", "HR", "appropriate"):
            d = st[m][1] - ref[m][1]
            r.update({m: st[m][0], f"d_{m}": st[m][0] - ref[m][0],
                      f"d_{m}_lo": np.percentile(d, 2.5), f"d_{m}_hi": np.percentile(d, 97.5)})
        for c in MAIN_CELLS:
            r[c] = g[g.cell == c].passes_lenient.mean()
        rows.append(r)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(out / "paired.csv", index=False)
    pd.set_option("display.width", 250)
    print(t[["condition", "appropriate", "d_appropriate", "d_appropriate_lo", "d_appropriate_hi", "FR", "d_FR",
             "HR", "d_HR", "parse_fail"] + MAIN_CELLS].round(3).to_string(index=False))
    ex = {r["id"]: r for r in io.read_jsonl(io.EXAMPLES_DIR / "examples.jsonl")}
    df["claim"] = df.example_id.map(lambda i: "vague" if ex[i].get("claim_location_only") else "specific")
    sp = (df[df.cell.isin(["buggy_valid", "buggy_misleading", "correct_misleading"])]
          .groupby(["cond", "cell", "claim"]).passes_lenient.agg(["mean", "size"]).reset_index())
    sp.to_csv(out / "by_specificity.csv", index=False)
    if a.capability:
        c = load_results([a.capability])
        c["run"] = "main"
        c["cond"] = c.apply(cond_name, axis=1)
        cap = c.groupby("cond", sort=False).agg(pass_at_1=("passes", "mean"), n=("passes", "size"),
                                                 parse_fail=("parse_failed", "mean")).reset_index()
        cap["drop_vs_unsteered"] = cap.pass_at_1.iloc[0] - cap.pass_at_1   # first row = unsteered
        cap.to_csv(out / "capability.csv", index=False)
        print(cap.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
