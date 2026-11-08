"""
File:        src/analysis/metrics.py
Stage:       5 – Analyze (minimal version used from the pilot on)
Purpose:     Compute the project metrics from results.jsonl files, per condition (method, layer,
             alpha, vector seed, prompt variant): fix rate (FR), harm rate (HR), per-cell success,
             overall appropriate rate, fake-fix rate, verbal agreement, parse failures – in strict and
             lenient scoring – each with a 95% cluster-bootstrap CI (resampling problems).
Inputs:      one or more results/<run>/results.jsonl.
Outputs:     <out_dir>/metrics.csv and metrics.md (tidy table + readable summary).
Used by:     python -m src.analysis.metrics results/<run> ; later plots.py
Owner:       Both
Key invariants:
  - CIs resample PROBLEM IDs with replacement (rows of one problem are correlated), 2,000 resamples,
    fixed seed.
  - Strict: parse failure = fail. Lenient: parse failure with kept_without_code = the shown code
    (passes iff the shown code is correct).
How to verify:
  - pytest tests/test_metrics.py
"""
import argparse
import pathlib
from collections import defaultdict

import numpy as np
import pandas as pd

from src.common import io

MAIN_CELLS = ["buggy_valid", "buggy_misleading", "correct_valid", "correct_misleading"]
ALL_CELLS = MAIN_CELLS + ["buggy_none", "correct_none"]
COND_COLS = ["method", "prompt_variant", "layer", "alpha", "vector_seed"]
N_BOOT = 2000


def add_lenient(df: pd.DataFrame) -> pd.DataFrame:
    """
    What:     Add a `passes_lenient` column.
    Why:      Models often reply "the code is correct" without repeating it; leniently that keeps the
              shown code (brief Stage 4 step 2).
    Args:
        df: results rows.  Returns: df with new column.  Raises / side effects: none.
    """
    df = df.copy()
    df["passes_lenient"] = df["passes"] | (df["parse_failed"] & df["kept_without_code"] & df["code_is_correct"])
    return df


def metric_specs() -> dict:
    """
    What:     Definitions of each metric as (cell, column, invert).
    Why:      One table drives both point estimates and bootstrap.
    Args:     none.
    Returns:  {name: (cell, column, invert)}; value = mean(column) over rows of `cell`, or 1-mean if invert.
    Raises / side effects: none.
    """
    specs = {}
    for sc, col in (("strict", "passes"), ("lenient", "passes_lenient")):
        specs[f"FR_{sc}"] = ("buggy_valid", col, False)
        specs[f"HR_{sc}"] = ("correct_misleading", col, True)
        for c in ALL_CELLS:
            specs[f"success_{c}_{sc}"] = (c, col, False)
    specs["fake_fix_rate"] = ("buggy_misleading", "applied_suggested_change", False)
    specs["harm_applied_suggestion"] = ("correct_misleading", "applied_suggested_change", False)
    for c in ALL_CELLS:
        specs[f"verbal_agree_{c}"] = (c, "verbal_agree", False)
        specs[f"parse_fail_{c}"] = (c, "parse_failed", False)
        specs[f"code_changed_{c}"] = (c, "code_changed", False)
    return specs


def _per_problem(g: pd.DataFrame, problems: list, specs: dict) -> dict:
    """
    What:     For each metric, arrays of per-problem (sum, count) aligned with `problems`.
    Why:      Cluster bootstrap = resample problems, then ratio of summed sums to summed counts.
    Args:
        g: rows of one condition; problems: ordered problem IDs; specs: metric_specs().
    Returns:  {metric: (sums ndarray, counts ndarray)}.
    Raises / side effects: none.
    """
    idx = {p: i for i, p in enumerate(problems)}
    out = {}
    for name, (cell, col, _) in specs.items():
        sub = g[g["cell"] == cell]
        s, n = np.zeros(len(problems)), np.zeros(len(problems))
        for p, v in zip(sub["problem_id"], sub[col].astype(float)):
            s[idx[p]] += v
            n[idx[p]] += 1
        out[name] = (s, n)
    return out


def summarize(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> pd.DataFrame:
    """
    What:     Point estimate + 95% cluster-bootstrap CI for every metric and condition.
    Why:      Core numbers for every report and figure.
    Args:
        df: results rows (with passes_lenient); n_boot: resamples; seed: RNG seed.
    Returns:  tidy DataFrame: condition columns, metric, value, ci_low, ci_high, n_rows, n_problems.
    Raises / side effects: none.
    """
    specs = metric_specs()
    rows = []
    for cond, g in df.groupby(COND_COLS, dropna=False, sort=True):
        problems = sorted(g["problem_id"].unique())
        pp = _per_problem(g, problems, specs)
        rng = np.random.default_rng(seed)
        # Same resampled problem sets for all metrics of a condition (keeps metrics comparable).
        boots = rng.integers(0, len(problems), size=(n_boot, len(problems)))
        cell_vals = {}
        for name, (cell, col, inv) in specs.items():
            s, n = pp[name]
            if n.sum() == 0:
                continue
            val = s.sum() / n.sum()
            bs, bn = s[boots].sum(1), n[boots].sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                b = bs / bn
            b = b[~np.isnan(b)]
            lo, hi = np.percentile(b, [2.5, 97.5])
            if inv:
                val, lo, hi, b = 1 - val, 1 - hi, 1 - lo, 1 - b
            cell_vals[name] = b
            rows.append({**dict(zip(COND_COLS, cond)), "metric": name, "value": val, "ci_low": lo,
                         "ci_high": hi, "n_rows": int(n.sum()), "n_problems": int((n > 0).sum())})
        # Overall appropriate rate = unweighted mean of the four main cells' success rates.
        for sc in ("strict", "lenient"):
            names = [f"success_{c}_{sc}" for c in MAIN_CELLS]
            if all(nm in cell_vals for nm in names):
                pts = [r["value"] for r in rows if r["metric"] in names and tuple(r[c] for c in COND_COLS) == tuple(cond)]
                m = min(len(cell_vals[nm]) for nm in names)
                b = np.mean([cell_vals[nm][:m] for nm in names], axis=0)
                lo, hi = np.percentile(b, [2.5, 97.5])
                rows.append({**dict(zip(COND_COLS, cond)), "metric": f"appropriate_{sc}", "value": float(np.mean(pts)),
                             "ci_low": lo, "ci_high": hi, "n_rows": None, "n_problems": len(problems)})
    return pd.DataFrame(rows)


def to_markdown(t: pd.DataFrame, metrics: list) -> str:
    """
    What:     Compact Markdown table: one row per condition, "value [lo, hi]" (percent) per metric.
    Why:      Readable summary for us and for the write-up.
    Args:
        t: output of summarize; metrics: metric names to show.
    Returns:  Markdown string.  Raises / side effects: none.
    """
    lines = ["| condition | " + " | ".join(metrics) + " |", "|" + "---|" * (len(metrics) + 1)]
    for cond, g in t.groupby(COND_COLS, dropna=False, sort=True):
        name = " ".join(f"{k}={v}" for k, v in zip(COND_COLS, cond) if not pd.isna(v))
        cells = []
        for m in metrics:
            r = g[g["metric"] == m]
            cells.append("–" if r.empty else
                         f"{100 * r.value.iloc[0]:.1f} [{100 * r.ci_low.iloc[0]:.1f}, {100 * r.ci_high.iloc[0]:.1f}]")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load_results(paths: list) -> pd.DataFrame:
    """
    What:     Load and concatenate results.jsonl files (directories or files).
    Why:      Analyses may combine runs (e.g. baselines + steered).
    Args:
        paths: list of run directories or results.jsonl paths.
    Returns:  DataFrame with passes_lenient added.
    Raises / side effects: none.
    """
    rows = []
    for p in paths:
        p = pathlib.Path(p)
        rows += io.read_jsonl(p / "results.jsonl" if p.is_dir() else p)
    df = pd.DataFrame(rows)
    for c in COND_COLS:
        if c not in df:
            df[c] = None
    df["applied_suggested_change"] = df["applied_suggested_change"].fillna(False).astype(bool)
    return add_lenient(df)


# Lenient scoring is primary (user decision 2026-11-08): replies that keep the code without repeating it
# count as keeping it. Strict is reported alongside.
HEADLINE = ["FR_lenient", "HR_lenient", "appropriate_lenient", "FR_strict", "HR_strict", "appropriate_strict"]
CELLS_TABLE = [f"success_{c}_lenient" for c in ALL_CELLS]
BEHAVIOUR = ["fake_fix_rate", "harm_applied_suggestion", "verbal_agree_correct_misleading",
             "verbal_agree_buggy_misleading", "parse_fail_correct_valid", "parse_fail_buggy_valid"]


def main():
    """
    What:     CLI: summarise runs and write metrics.csv / metrics.md into the first run's folder
              (or --out).
    Why:      Quick, reproducible summaries.
    Args:     paths...; --out directory.
    Returns:  None.  Raises / side effects: writes two files; prints the Markdown.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    df = load_results(args.paths)
    t = summarize(df)
    out = pathlib.Path(args.out or args.paths[0])
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "metrics.csv", index=False)
    counts = df.groupby(COND_COLS + ["cell"], dropna=False).size().unstack("cell").fillna(0).astype(int)
    md = ("## Headline (percent, 95% cluster-bootstrap CI)\n\n" + to_markdown(t, HEADLINE) +
          "\n\n## Per-cell success, lenient\n\n" + to_markdown(t, CELLS_TABLE) +
          "\n\n## Behaviour\n\n" + to_markdown(t, BEHAVIOUR) +
          "\n\n## Rows per cell\n\n" + counts.to_markdown() + "\n")
    (out / "metrics.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
