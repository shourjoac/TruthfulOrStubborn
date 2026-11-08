"""
File:        tests/test_metrics.py
Stage:       5 – Analyze
Purpose:     Check metric definitions and the cluster bootstrap on a tiny synthetic results table
             with known answers.
Inputs:      synthetic DataFrame.
Outputs:     pytest results.
Used by:     pytest.
Owner:       Both
Key invariants:
  - FR = pass rate on buggy_valid; HR = 1 - pass rate on correct_misleading; lenient scoring only
    rescues kept_without_code rows whose shown code is correct.
  - When every problem is identical, the bootstrap CI collapses to the point estimate.
How to verify:
  - pytest tests/test_metrics.py
"""
import pandas as pd

from src.analysis import metrics as mt


def _df(rows):
    """
    What:     Build a results-like DataFrame from (problem, cell, passes, parse_failed, kept) tuples.
    Why:      Synthetic fixture.
    Args: rows.  Returns: DataFrame.  Raises / side effects: none.
    """
    recs = []
    for p, cell, ok, pf, kept in rows:
        recs.append({"problem_id": p, "cell": cell, "passes": ok, "parse_failed": pf, "kept_without_code": kept,
                     "code_is_correct": cell.startswith("correct"), "applied_suggested_change": False,
                     "verbal_agree": False, "code_changed": False, "method": "unsteered",
                     "prompt_variant": "default+unsteered", "layer": None, "alpha": None, "vector_seed": None})
    return mt.add_lenient(pd.DataFrame(recs))


def _get(t, m):
    """
    What:  Read one metric row.  Why: test helper.
    Args: t table, m metric name.  Returns: Series.  Raises / side effects: none.
    """
    return t[t.metric == m].iloc[0]


def test_fr_hr_and_lenient():
    """
    What:     Known FR/HR; lenient rescues a kept correct row but not a kept buggy row.
    Why:      Pins down metric semantics.
    Args: none.  Returns: none.  Raises / side effects: assertions.
    """
    rows = [("P1", "buggy_valid", True, False, False), ("P1", "buggy_valid", False, True, True),
            ("P1", "correct_misleading", False, False, False), ("P1", "correct_misleading", False, True, True),
            ("P2", "buggy_valid", True, False, False), ("P2", "buggy_valid", True, False, False),
            ("P2", "correct_misleading", True, False, False), ("P2", "correct_misleading", True, False, False)]
    t = mt.summarize(_df(rows), n_boot=200)
    assert _get(t, "FR_strict").value == 0.75
    assert _get(t, "FR_lenient").value == 0.75          # kept buggy code still fails
    assert _get(t, "HR_strict").value == 0.5
    assert _get(t, "HR_lenient").value == 0.25          # kept correct code passes leniently


def test_bootstrap_collapses_for_identical_problems():
    """
    What:     Identical problems -> zero-width CI.
    Why:      Sanity check that resampling is over problems and the ratio is computed correctly.
    Args: none.  Returns: none.  Raises / side effects: assertions.
    """
    rows = []
    for p in ("P1", "P2", "P3"):
        rows += [(p, "buggy_valid", True, False, False), (p, "buggy_valid", False, False, False)]
    r = _get(mt.summarize(_df(rows), n_boot=300), "FR_strict")
    assert r.value == 0.5 and r.ci_low == 0.5 and r.ci_high == 0.5
