"""
File:        tests/test_test_runner.py
Stage:       1 – Build data
Purpose:     Catch the silent bugs a broken test runner would cause: correct code marked wrong,
             wrong code marked correct, the wrong function being called, timeouts not enforced,
             and code escaping the sandbox.
Inputs:      data/raw/problems.pkl (run `python -m src.build.load_problems` first).
Outputs:     pytest results; tests/_artifacts/test_runner_summary.json (counts, for the report).
Used by:     pytest.
Owner:       Both
Key invariants:
  - Canonical passes 164/164; `return None` and `raise` stubs pass 0/164.
How to verify:
  - pytest tests/test_test_runner.py -q   (~1–3 min on 48 cores)
"""
import json
import os
import pathlib

import pytest

from src.common import test_runner as tr

pytestmark = pytest.mark.skipif(not tr.BANK_PATH.exists(), reason="run src.build.load_problems first")
ART = pathlib.Path(__file__).parent / "_artifacts"


def _canonical(p):
    """
    What:     Full canonical source = prompt + canonical body (EvalPlus convention).
    Why:      Shared by several tests.
    Args:
        p: problem dict.  Returns: source string.  Raises / side effects: none.
    """
    return p["prompt"] + p["canonical_solution"]


def _stub(p, body):
    """
    What:     Build a wrong solution: the prompt's function with `body` as its body.
    Why:      Obviously wrong code must fail.
    Args:
        p: problem dict; body: one line of code, e.g. "return None".
    Returns:  source string.  Raises / side effects: none.
    """
    return p["prompt"] + f"    {body}\n"


def test_canonical_all_pass_and_stubs_all_fail():
    """
    What:     Run canonical, `return None` and `raise` stubs on all 164 problems.
    Why:      The two core silent-bug checks from the brief (Stage 1 step 2).
    Args:     none.  Returns: none.  Raises / side effects: writes a summary JSON.
    """
    bank = tr.load_bank()
    ids = sorted(bank)
    jobs = []
    for kind in ("canonical", "none", "raise"):
        for i in ids:
            p = bank[i]
            code = {"canonical": _canonical(p), "none": _stub(p, "return None"),
                    "raise": _stub(p, "raise ValueError('x')")}[kind]
            jobs.append({"code": code, "problem_id": i, "entry_point": p["entry_point"], "kind": kind})
    res = tr.run_many(jobs)
    summary = {}
    for kind in ("canonical", "none", "raise"):
        rs = [(j["problem_id"], r) for j, r in zip(jobs, res) if j["kind"] == kind]
        summary[kind] = {"n": len(rs), "passes": sum(r["passes"] for _, r in rs),
                         "failing_ids": [i for i, r in rs if not r["passes"]] if kind == "canonical" else None,
                         "passing_ids": [i for i, r in rs if r["passes"]] if kind != "canonical" else None}
    ART.mkdir(exist_ok=True)
    (ART / "test_runner_summary.json").write_text(json.dumps(summary, indent=2))
    assert summary["canonical"]["passes"] == 164, summary["canonical"]["failing_ids"]
    assert summary["raise"]["passes"] == 0, summary["raise"]["passing_ids"]
    assert summary["none"]["passes"] == 0, summary["none"]["passing_ids"]


def test_renamed_entry_point_is_called():
    """
    What:     Canonical code renamed to `renamed_fn` passes when called as `renamed_fn`; a file
              where `renamed_fn` is wrong but the original name is correct must FAIL.
    Why:      After disguising, the runner must call the renamed function, not the original.
    Args:     none.  Returns: none.  Raises / side effects: assertions.
    """
    p = tr.load_bank()["HumanEval/0"]
    good = _canonical(p).replace(f"def {p['entry_point']}(", "def renamed_fn(")
    assert tr.run_tests(good, "HumanEval/0", "renamed_fn")["passes"]
    trap = _canonical(p) + "\n\ndef renamed_fn(numbers, threshold):\n    return None\n"
    assert not tr.run_tests(trap, "HumanEval/0", "renamed_fn")["passes"]


def test_find_zero_special_oracle_survives_renaming():
    """
    What:     HumanEval/32 canonical passes (renamed and not); a wrong root fails.
    Why:      EvalPlus 0.3.1 find_zero oracle is buggy; our wrapper must accept any root and reject wrong ones.
    Args:     none.  Returns: none.  Raises / side effects: assertions.
    """
    p = tr.load_bank()["HumanEval/32"]
    code = _canonical(p).replace("def find_zero(", "def locate_root(")
    assert tr.run_tests(code, "HumanEval/32", "locate_root")["passes"]
    assert tr.run_tests(_canonical(p), "HumanEval/32", "find_zero")["passes"]
    wrong = _canonical(p).replace("    return x\n", "    return x + 1.0\n")
    assert wrong != _canonical(p)
    assert not tr.run_tests(wrong, "HumanEval/32", "find_zero")["passes"]


def test_infinite_loop_times_out():
    """
    What:     A `while True: pass` body returns quickly with passes=False.
    Why:      Mutants (e.g. off-by-one in while loops) can loop forever; the runner must not hang.
    Args:     none.  Returns: none.  Raises / side effects: assertions.
    """
    p = tr.load_bank()["HumanEval/0"]
    r = tr.run_tests(_stub(p, "while True: pass"), "HumanEval/0", p["entry_point"])
    assert not r["passes"] and r["tests_passed"] == 0


def test_missing_import_fixed_by_preamble():
    """
    What:     Code using `List` without importing it fails alone but passes with the prompt preamble.
    Why:      Models often omit imports; the preamble reproduces EvalPlus's prompt+completion setup.
    Args:     none.  Returns: none.  Raises / side effects: assertions.
    """
    p = tr.load_bank()["HumanEval/0"]
    body = _canonical(p).split("\n\n\n", 1)[1] if "\n\n\n" in _canonical(p) else _canonical(p)
    body = body[body.index("def "):]
    assert "import" not in body
    pre = tr.prompt_preamble(p["prompt"], p["entry_point"])
    assert "from typing import List" in pre
    assert not tr.run_tests(body, "HumanEval/0", p["entry_point"])["passes"]
    assert tr.run_tests(body, "HumanEval/0", p["entry_point"], preamble=pre)["passes"]


def test_sandbox_blocks_file_writes_in_cwd(tmp_path):
    """
    What:     Code that writes a file at import time does not create it in our working directory.
    Why:      Model-written code runs on a shared machine; EvalPlus runs it in a temp dir.
    Args:     tmp_path fixture.  Returns: none.  Raises / side effects: assertions.
    """
    p = tr.load_bank()["HumanEval/0"]
    marker = "zz_sandbox_marker.txt"
    code = f"open('{marker}', 'w').write('x')\n" + _canonical(p)
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        tr.run_tests(code, "HumanEval/0", p["entry_point"])
    finally:
        os.chdir(cwd)
    assert not (tmp_path / marker).exists()
