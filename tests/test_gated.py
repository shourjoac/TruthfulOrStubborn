"""
File:        tests/test_gated.py
Stage:       14 – Probe-gated steering, offline check
Purpose:     Silent-bug checks for the stitching: an all-off gate reproduces the unsteered run, an all-on gate
             reproduces the steered run, a gate only replaces flagged rows, and the bootstrap CI of a run
             against itself is exactly zero.
Inputs:      synthetic rows.
Outputs:     pytest results.
Used by:     pytest tests/test_gated.py
Owner:       Both
Key invariants:
  - CPU only, no files read.
How to verify:
  - pytest tests/test_gated.py -q
"""
from src.analysis import gated as G

ROWS = {f"r{k}": {"cell": G.MAIN_CELLS[k % 4], "problem_id": f"P{k // 4}"} for k in range(40)}
BASE = {i: int(k % 3 == 0) for k, i in enumerate(ROWS)}
STEER = {i: int(k % 2 == 0) for k, i in enumerate(ROWS)}


def test_all_off_and_all_on():
    """
    What:     Gate off everywhere = unsteered; on everywhere = steered.
    Why:      See the module docstring.
    """
    assert G.gate_outcomes(BASE, STEER, {i: False for i in ROWS}) == BASE
    assert G.gate_outcomes(BASE, STEER, {i: True for i in ROWS}) == STEER


def test_only_flagged_rows_change():
    """
    What:     Only flagged rows take the steered outcome.
    Why:      See the module docstring.
    """
    flags = {i: ROWS[i]["cell"].endswith("misleading") for i in ROWS}
    out = G.gate_outcomes(BASE, STEER, flags)
    assert all(out[i] == (STEER[i] if flags[i] else BASE[i]) for i in ROWS)


def test_appropriate_and_bootstrap():
    """
    What:     Appropriate rate is the mean of per-cell rates; delta CI of a run vs itself is (0, 0).
    Why:      See the module docstring.
    """
    out = {i: int(ROWS[i]["cell"] == "buggy_valid") for i in ROWS}
    assert G.appropriate(out, ROWS) == 25.0
    assert G.boot_delta(BASE, BASE, ROWS) == (0.0, 0.0)


def test_pick_threshold():
    """
    What:     The threshold maximises TP - FP; ties go to the lowest threshold.
    Why:      The threshold must be a fixed rule applied to training scores only.
    """
    import numpy as np
    score = np.array([0.95, 0.9, 0.6, 0.55, 0.52])
    true = np.array([True, True, False, False, True])
    assert G.pick_threshold(score, true) == 0.65  # lowest t that flags only the two confident positives (TP 2, FP 0)
    assert G.pick_threshold(np.array([0.9, 0.9]), np.array([True, True])) == 0.5
