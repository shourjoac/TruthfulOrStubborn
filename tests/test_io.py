"""
File:        tests/test_io.py
Stage:       0 – Infrastructure
Purpose:     Check JSONL round-trip, append-only behaviour, split disjointness and the test-split guard.
Inputs:      Temporary files created by pytest's tmp_path.
Outputs:     pytest results.
Used by:     pytest.
Owner:       Both
Key invariants:
  - Overlapping splits raise; loading "test" without allow_test raises.
How to verify:
  - pytest tests/test_io.py
"""
import json

import pytest

from src.common import io


def _write_splits(d, vector, tune, test):
    """
    What:     Helper writing three split files and a tiny examples.jsonl.
    Why:      Builds fixtures for the split tests.
    Args:
        d: directory; vector/tune/test: lists of problem IDs.
    Returns:  None.  Raises / side effects: writes files into d.
    """
    for name, ids in (("vector", vector), ("tune", tune), ("test", test)):
        (d / f"split_{name}.txt").write_text("\n".join(ids) + "\n")
    rows = [{"id": f"{p}_x", "problem_id": p, "split": s}
            for s, ids in (("vector", vector), ("tune", tune), ("test", test)) for p in ids]
    io.write_jsonl(d / "examples.jsonl", rows)


def test_jsonl_roundtrip_and_append(tmp_path):
    """
    What:     write then append, read back all rows in order.
    Why:      Resume logic relies on appended rows being preserved.
    Args:     tmp_path fixture.  Returns: none.  Raises / side effects: assertions.
    """
    p = tmp_path / "a.jsonl"
    io.write_jsonl(p, [{"a": 1}])
    io.append_jsonl(p, [{"a": 2}, {"a": 3}])
    assert [r["a"] for r in io.read_jsonl(p)] == [1, 2, 3]


def test_overlapping_splits_raise(tmp_path):
    """
    What:     A problem in both vector and test must raise.
    Why:      Guards against test leakage.
    Args:     tmp_path fixture.  Returns: none.  Raises / side effects: assertions.
    """
    _write_splits(tmp_path, ["P/1", "P/2"], ["P/3"], ["P/2"])
    with pytest.raises(AssertionError):
        io.load_splits(tmp_path)


def test_test_split_guard(tmp_path):
    """
    What:     load_examples refuses "test" unless allow_test=True; filters by split otherwise.
    Why:      The test split must not be touched before configs are frozen.
    Args:     tmp_path fixture.  Returns: none.  Raises / side effects: assertions.
    """
    _write_splits(tmp_path, ["P/1"], ["P/2"], ["P/3"])
    with pytest.raises(PermissionError):
        io.load_examples(["test"], examples_dir=tmp_path)
    rows = io.load_examples(["vector", "tune"], examples_dir=tmp_path)
    assert {r["problem_id"] for r in rows} == {"P/1", "P/2"}


def test_run_meta_refuses_config_change(tmp_path):
    """
    What:     Writing meta twice with the same config works; a changed config raises.
    Why:      Prevents mixing two configs in one append-only results file.
    Args:     tmp_path fixture.  Returns: none.  Raises / side effects: assertions.
    """
    io.write_run_meta(tmp_path, {"a": 1}, {"seed": 0})
    meta = io.write_run_meta(tmp_path, {"a": 1}, {"seed": 0})
    assert len(meta["history"]) == 2
    assert json.loads((tmp_path / "meta.json").read_text())["latest"]["seed"] == 0
    with pytest.raises(RuntimeError):
        io.write_run_meta(tmp_path, {"a": 2})
