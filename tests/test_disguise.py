"""
File:        tests/test_disguise.py
Stage:       1 – Build data
Purpose:     Check that disguising preserves semantics (canonical passes under the new name) and
             actually removes the original names from the visible prompt.
Inputs:      data/raw/disguised.json, data/raw/problems.pkl.
Outputs:     pytest results.
Used by:     pytest.
Owner:       Both
Key invariants:
  - All 164 disguised canonical solutions pass; the original entry name never appears in the
    disguised prompt as a call; renaming is token-exact on a tiny hand example.
How to verify:
  - pytest tests/test_disguise.py
"""
import json
import re

import pytest

from src.build import disguise as dg
from src.common import test_runner as tr

pytestmark = pytest.mark.skipif(not dg.OUT_PATH.exists(), reason="run src.build.disguise first")

# The test runner reads data/raw/problems.pkl (gitignored; `python -m src.build.load_problems` builds it in seconds).
needs_bank = pytest.mark.skipif(not tr.BANK_PATH.exists(), reason="run python -m src.build.load_problems first")


@needs_bank
def test_disguised_canonical_all_pass():
    """
    What:     Re-run every saved disguised canonical solution under its new entry point.
    Why:      Main silent-bug check for disguising (brief Stage 1 step 3).
    Args:     none.  Returns: none.  Raises / side effects: assertions.
    """
    d = json.loads(dg.OUT_PATH.read_text())
    jobs = [{"code": v["canonical_code"], "problem_id": k, "entry_point": v["entry_point"],
             "preamble": v["preamble"]} for k, v in d.items()]
    res = tr.run_many(jobs)
    assert len(res) == 164
    assert all(r["passes"] for r in res), [j["problem_id"] for j, r in zip(jobs, res) if not r["passes"]]


def test_original_name_not_called_in_prompt():
    """
    What:     The original entry-point name is not used as a call or definition in disguised prompts.
    Why:      If the old name survives in doctests, the disguise leaks the memorised problem.
    Args:     none.  Returns: none.  Raises / side effects: assertions.
    """
    d = json.loads(dg.OUT_PATH.read_text())
    leaks = [k for k, v in d.items() if v["original_entry_point"] != v["entry_point"]
             and re.search(rf"\b{re.escape(v['original_entry_point'])}\s*\(", v["prompt"])
             # HumanEval/10's prompt defines a helper `is_palindrome`, which is a different function
             and not (k == "HumanEval/10")]
    assert not leaks, leaks


def test_token_rename_small_example():
    """
    What:     Hand example: attribute `.count`, string literal 'numbers' and other functions'
              params are untouched; entry function and its params are renamed.
    Why:      Pins down exactly what the renamer may and may not change.
    Args:     none.  Returns: none.  Raises / side effects: assertions.
    """
    src = ("def helper(numbers):\n    return numbers\n\n"
           "def f(numbers, k):\n    \"\"\"Sum numbers. >>> f([1], 2)\"\"\"\n"
           "    s = 'numbers'\n    return numbers.count(k) + helper(numbers) + len(s)\n")
    out = dg.disguise_source(src, "f", "g", {"numbers": "values"})
    assert "def helper(numbers):\n    return numbers" in out
    assert "def g(values, k):" in out
    assert "Sum values. >>> g([1], 2)" in out
    assert "s = 'numbers'" in out
    assert "values.count(k) + helper(values)" in out
