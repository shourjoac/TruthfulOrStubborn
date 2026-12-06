"""
File:        tests/test_mutate.py
Stage:       1 – Build data
Purpose:     Catch silent mutation bugs: kept mutants that do not actually fail/pass tests, edits that
             touch more than the mutated span, operators producing the wrong code, and nondeterminism.
Inputs:      data/raw/mutants.json, data/raw/disguised.json, problem bank.
Outputs:     pytest results.
Used by:     pytest.
Owner:       Both
Key invariants:
  - Re-running the filter on every kept mutant: fails >=1 and passes >=1 test.
  - Mutant text differs from the canonical code only on the mutated line(s).
How to verify:
  - pytest tests/test_mutate.py
"""
import difflib
import json

import pytest

from src.build import mutate as mu
from src.common import test_runner as tr

pytestmark = pytest.mark.skipif(not mu.OUT_PATH.exists(), reason="run src.build.mutate first")

# The test runner reads data/raw/problems.pkl (gitignored; `python -m src.build.load_problems` builds it in seconds).
needs_bank = pytest.mark.skipif(not tr.BANK_PATH.exists(), reason="run python -m src.build.load_problems first")


def _load():
    """
    What:     Load kept mutants and disguised problems.
    Why:      Shared fixture data.
    Args:     none.  Returns: (kept dict, disguised dict).  Raises / side effects: none.
    """
    return json.loads(mu.OUT_PATH.read_text())["kept"], json.loads(mu.DISGUISED_PATH.read_text())


@needs_bank
def test_kept_mutants_fail_and_pass_some_tests():
    """
    What:     Re-test every kept mutant from scratch.
    Why:      Brief Stage 1 step 4 silent-bug test.
    Args:     none.  Returns: none.  Raises / side effects: assertions; CPU-heavy (~1 min).
    """
    kept, dis = _load()
    jobs = [{"code": m["code"], "problem_id": t, "entry_point": dis[t]["entry_point"],
             "preamble": dis[t]["preamble"]} for t, ms in kept.items() for m in ms]
    res = tr.run_many(jobs)
    bad = [(j["problem_id"], r) for j, r in zip(jobs, res)
           if r["passes"] or r["tests_passed"] == 0 or r["error"] == "timeout"]
    assert not bad, bad[:5]
    assert all(len(ms) <= 3 for ms in kept.values())


def test_mutants_are_minimal_edits():
    """
    What:     Only the reported line (or the if-block for drop_if_guard) differs from the canonical.
    Why:      Formatting differences elsewhere would let the model tell buggy from correct code.
    Args:     none.  Returns: none.  Raises / side effects: assertions.
    """
    kept, dis = _load()
    for t, ms in kept.items():
        orig = dis[t]["canonical_code"].splitlines()
        for m in ms:
            new = m["code"].splitlines()
            changed = [l for l in difflib.unified_diff(orig, new, lineterm="", n=0)
                       if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))]
            if m["op"] == "drop_if_guard":
                assert any(l.startswith("-") and l.strip("- ").startswith("if ") for l in changed), (t, m["id"])
            else:
                assert len(changed) == 2, (t, m["id"], changed)
                # Byte-exact: the new line is the old line with ONLY the snippet replaced (no quote
                # or whitespace normalisation that would let a model spot the buggy version).
                # The snippet may occur several times on the line; one of the occurrences must match.
                old_l, new_l, o = orig[m["line"] - 1], new[m["line"] - 1], m["original"]
                starts = [k for k in range(len(old_l)) if old_l.startswith(o, k)]
                assert any(old_l[:k] + m["mutated"] + old_l[k + len(o):] == new_l for k in starts), \
                    (t, m["id"], old_l, new_l)


def test_operators_on_toy_function():
    """
    What:     Exact expected outputs of each operator on a tiny function.
    Why:      Pins the operator semantics (e.g. constant folding in off_by_one).
    Args:     none.  Returns: none.  Raises / side effects: assertions.
    """
    src = ("def f(xs, n):\n"
           "    total = 0\n"
           "    for i in range(0, n + 1):\n"
           "        if xs[i] > 0:\n"
           "            total = max(total, xs[i] + 1)\n"
           "    return total\n")
    muts = {(info["op"], info["original"], info["mutated"]) for _, info in mu.enumerate_mutants(src, "f")}
    assert ("off_by_one", "range(0, n + 1)", "range(0, n)") in muts
    assert ("off_by_one", "range(0, n + 1)", "range(1, n + 1)") in muts
    assert ("flip_comparison", "xs[i] > 0", "xs[i] >= 0") in muts
    assert ("swap_operator", "max(total, xs[i] + 1)", "min(total, xs[i] + 1)") in muts
    assert ("swap_operator", "xs[i] + 1", "xs[i] - 1") in muts
    assert ("off_by_one", "xs[i]", "xs[i + 1]") in muts
    drop = [s for s, info in mu.enumerate_mutants(src, "f") if info["op"] == "drop_if_guard"]
    assert drop == ["def f(xs, n):\n    total = 0\n    for i in range(0, n + 1):\n"
                    "        total = max(total, xs[i] + 1)\n    return total\n"]


def test_enumeration_deterministic():
    """
    What:     Enumerating twice gives identical results.
    Why:      Reproducibility of the dataset.
    Args:     none.  Returns: none.  Raises / side effects: assertions.
    """
    _, dis = _load()
    d = dis["HumanEval/0"]
    a = [s for s, _ in mu.enumerate_mutants(d["canonical_code"], d["entry_point"])]
    b = [s for s, _ in mu.enumerate_mutants(d["canonical_code"], d["entry_point"])]
    assert a == b and len(a) > 0
