"""
File:        tests/test_gate.py
Stage:       14 – Probe-gated steering (real runs)
Purpose:     Silent-bug checks: the example-id filter in run_eval, random gates (size, seeding), the pass rule,
             and that the probe reproduces the offline Idea 1 decisions on the cached tune activations.
Inputs:      data/examples/examples.jsonl; activations/{vector,tune}_ab.pt; results/gated_correctness_offline.
Outputs:     pytest results.
Used by:     pytest tests/test_gate.py
Owner:       Both
Key invariants:
  - CPU only.
How to verify:
  - pytest tests/test_gate.py -q
"""
import json

import numpy as np
import pytest
import torch

from src.common import io
from src.eval import run_eval as E
from src.gate import analyze as A
from src.gate import make_gates as MG


def test_example_ids_filter(tmp_path, monkeypatch):
    """
    What:     select_rows keeps exactly the listed tune rows; listing an unknown id fails.
    Why:      A wrong filter would silently drop or duplicate rows in a gated condition.
    """
    rows = E.select_rows({"split": "tune", "max_problems": None})
    pick = sorted(r["id"] for r in rows)[:7]
    f = io.REPO_ROOT / "results" / "_tmp_ids_test.json"
    f.write_text(json.dumps(pick))
    try:
        got = E.select_rows({"split": "tune", "max_problems": None, "example_ids_file": str(f.relative_to(io.REPO_ROOT))})
        assert sorted(r["id"] for r in got) == pick
        f.write_text(json.dumps(pick + ["not_a_row"]))
        try:
            E.select_rows({"split": "tune", "max_problems": None, "example_ids_file": str(f.relative_to(io.REPO_ROOT))})
            raise AssertionError("unknown id accepted")
        except AssertionError as e:
            assert "outside" in str(e)
    finally:
        f.unlink()


def test_random_gate():
    """
    What:     Random gates have the requested size, are seeded, and differ across seeds.
    Why:      See the module docstring.
    """
    ids = [f"r{k}" for k in range(100)]
    a, b = MG.random_gate(ids, 30, 0), MG.random_gate(ids, 30, 1)
    assert len(a) == 30 and a == MG.random_gate(ids, 30, 0) and a != b


def test_pass_rule():
    """
    What:     All four checks are required.
    Why:      See the module docstring.
    """
    d = {"probe": {"delta": 3.0, "ci_low": 0.5}, "text": {"delta": 1.0, "ci_low": -1},
         **{f"random_s{s}": {"delta": -4.0, "ci_low": -8} for s in range(3)}}
    assert A.pass_rule(d)["pass"]
    assert not A.pass_rule({**d, "probe": {"delta": 3.0, "ci_low": -0.1}})["pass"]
    assert not A.pass_rule({**d, "text": {"delta": 3.5, "ci_low": 0}})["pass"]
    assert not A.pass_rule({**d, "probe": {"delta": 1.9, "ci_low": 0.5}})["pass"]


@pytest.mark.skipif(not (io.REPO_ROOT / "activations" / "tune_ab.pt").exists(),
                    reason="needs activations/tune_ab.pt (gitignored; made by a GPU run of src.steer.cache_acts)")
def test_probe_matches_offline_idea1():
    """
    What:     The gate's probe, scored on the cached tune activations, flags the same rows as the offline
              Idea 1 A/B probe (same layer 28, threshold 0.5, same recipe).
    Why:      The real run must test the configuration that gave the offline result.
    """
    ex = {r["id"]: r for r in io.load_examples(["vector", "tune"])}
    probe = MG.train_probe(ex)
    tun = torch.load(io.REPO_ROOT / "activations" / "tune_ab.pt")
    p = probe.predict_proba(tun["pre"][:, MG.LAYER].float().numpy())[:, 1]
    flag = {m["id"]: bool(v >= MG.THRESH) for m, v in zip(tun["meta"], p)}
    gates = json.loads((io.REPO_ROOT / "results" / "gated_correctness_offline" / "gates.csv").read_text().splitlines()[1].split(",")[2])
    # gates.csv row 1 = probe_ab; column 2 = flag_rate over the 279 main-cell tune rows
    assert abs(np.mean(list(flag.values())) - gates) < 1e-3
