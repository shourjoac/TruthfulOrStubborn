"""
File:        src/analysis/stats.py
Stage:       10 – Analysis (significance tests)
Purpose:     Exact McNemar tests between pairs of conditions on the SAME rows (lenient pass/fail), pooled
             over the four main cells and per cell. Complements the paired cluster bootstrap in paired.py.
Inputs:      results/<run>/results.jsonl (one or more runs; later runs get a "[run]" suffix in names).
Outputs:     <out>/mcnemar.csv (+ printed table).
Used by:     python -m src.analysis.stats results/final results/final_unsteered_bs16 --out results/final_paired
Owner:       Both
Key invariants:
  - Rows are paired by example_id; a comparison uses only example_ids present in both conditions,
    and each example_id appears at most once per condition (asserted).
  - McNemar treats rows as independent; rows of one problem are correlated, so p-values are
    optimistic. The cluster-bootstrap CIs in paired.py are the primary uncertainty estimate.
How to verify:
  - pytest tests/test_stats.py
"""
import argparse
import pathlib

import pandas as pd
from scipy.stats import binomtest

from src.analysis.metrics import MAIN_CELLS, load_results
from src.analysis.paired import cond_name

COMPARISONS = [  # (condition, reference)
    ("selective a=2", "unsteered"),
    ("selective a=2", "random a=2 seed=0"),
    ("selective a=2", "random a=2 seed=1"),
    ("selective a=2", "random a=2 seed=2"),
    ("naive a=-1", "unsteered"),
    ("prompt_weak", "unsteered"),
    ("prompt_strong", "unsteered"),
    ("random a=2 seed=0", "unsteered"),
    ("random a=2 seed=1", "unsteered"),
    ("random a=2 seed=2", "unsteered"),
    ("unsteered [final_unsteered_bs16]", "unsteered"),
]


def mcnemar(a: pd.Series, b: pd.Series) -> dict:
    """
    What:     Exact two-sided McNemar test for paired booleans.
    Why:      Tests whether condition a and b differ on the same rows.
    Args:
        a, b: boolean Series indexed by example_id (same index set after alignment).
    Returns:  {"n", "a_only" (a pass, b fail), "b_only", "diff" (mean a - mean b), "p"}.
    Raises / side effects: AssertionError on duplicate ids.
    Example:  a_only=10, b_only=2 -> p = 0.0386
    """
    assert a.index.is_unique and b.index.is_unique, "duplicate example_id within a condition"
    idx = a.index.intersection(b.index)
    a, b = a.loc[idx].astype(bool), b.loc[idx].astype(bool)
    a_only, b_only = int((a & ~b).sum()), int((~a & b).sum())
    k = a_only + b_only
    p = 1.0 if k == 0 else binomtest(a_only, k, 0.5).pvalue
    return {"n": len(idx), "a_only": a_only, "b_only": b_only, "diff": float(a.mean() - b.mean()), "p": float(p)}


def main():
    """
    What:     Run all COMPARISONS, pooled and per main cell; save and print.
    Why:      Brief Stage 5: McNemar for the headline comparisons.
    Args:     runs...; --out directory.
    Returns:  None.  Raises / side effects: writes mcnemar.csv.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dfs = []
    for i, p in enumerate(args.runs):
        d = load_results([p])
        d["run"] = "main" if i == 0 else pathlib.Path(p).name
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df["cond"] = df.apply(cond_name, axis=1)
    df = df[df.cell.isin(MAIN_CELLS)]
    rows = []
    for a, b in COMPARISONS:
        for cell in ["all_main"] + MAIN_CELLS:
            sub = df if cell == "all_main" else df[df.cell == cell]
            sa = sub[sub.cond == a].set_index("example_id").passes_lenient
            sb = sub[sub.cond == b].set_index("example_id").passes_lenient
            if len(sa) == 0 or len(sb) == 0:
                continue
            rows.append({"condition": a, "reference": b, "cell": cell, **mcnemar(sa, sb)})
    t = pd.DataFrame(rows)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "mcnemar.csv", index=False)
    print(t[t.cell == "all_main"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
