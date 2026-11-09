"""
File:        tests/test_stats.py
Stage:       10 – Analysis
Purpose:     Check the McNemar helper: known p-value, pairing by example_id (not by row order), and the
             duplicate-id guard.
Inputs:      synthetic Series.
Outputs:     pytest results.
Used by:     pytest.
Owner:       Both
Key invariants:
  - Misaligned row order must not change the result (silent-bug risk: pairing by position).
How to verify:
  - pytest tests/test_stats.py
"""
import pandas as pd
import pytest

from src.analysis.stats import mcnemar


def test_known_pvalue():
    """
    What:     10 vs 2 discordant pairs -> exact two-sided p = 0.0386.
    Why:      Guards the binomial formulation.
    Args: none.  Returns: none.  Raises / side effects: assertions.
    """
    a = pd.Series([True] * 10 + [False] * 2 + [True] * 5, index=[f"e{i}" for i in range(17)])
    b = pd.Series([False] * 10 + [True] * 2 + [True] * 5, index=a.index)
    r = mcnemar(a, b)
    assert (r["a_only"], r["b_only"], r["n"]) == (10, 2, 17)
    assert abs(r["p"] - 0.0386) < 1e-3


def test_pairs_by_id_not_position():
    """
    What:     Shuffling one Series' order gives the same result.
    Why:      Pairing by position would silently compare different examples.
    Args: none.  Returns: none.  Raises / side effects: assertions.
    """
    a = pd.Series([True, False, True, False], index=["w", "x", "y", "z"])
    b = pd.Series([True, True, False, False], index=["w", "x", "y", "z"])
    assert mcnemar(a, b) == mcnemar(a, b.iloc[::-1])


def test_duplicate_ids_rejected():
    """
    What:     Duplicate example_id raises.
    Why:      A doubled condition (e.g. resumed run) would inflate n.
    Args: none.  Returns: none.  Raises / side effects: assertions.
    """
    a = pd.Series([True, False], index=["x", "x"])
    with pytest.raises(AssertionError):
        mcnemar(a, a)
