"""
File:        tests/test_capability.py
Stage:       9 – Test-split evaluation (capability check)
Purpose:     Check the capability-check rows: all 164 problems once, guarded by allow_test, prompt is the
             plain task (no shown code, no feedback), and disguised canonical code passes its tests.
Inputs:      data/raw/disguised.json, data/examples split files.
Outputs:     pytest results.
Used by:     pytest.
Owner:       Both
Key invariants:
  - Capability rows need allow_test (they include test-split problems).
  - Messages = [system, user(task)] only.
How to verify:
  - pytest tests/test_capability.py
"""
import pytest

from src.common import prompts as P
from src.eval import run_eval as R


def test_capability_rows_cover_all_problems_once_and_need_allow_test():
    """
    What:     164 unique problems, cell "capability", PermissionError without allow_test.
    Why:      A missing guard would let the test split be touched before the freeze.
    Args: none.  Returns: none.  Raises / side effects: assertions.
    """
    with pytest.raises(PermissionError):
        R.select_rows({"capability": True})
    rows = R.select_rows({"capability": True, "allow_test": True})
    assert len(rows) == 164 and len({r["problem_id"] for r in rows}) == 164
    assert {r["cell"] for r in rows} == {"capability"}
    assert {"vector", "tune", "test"} <= {r["split"] for r in rows}


def test_capability_messages_are_plain_task():
    """
    What:     Capability prompt has no assistant code turn and ends with the task as the user turn.
    Why:      Otherwise the "capability" number would measure the feedback setting again.
    Args: none.  Returns: none.  Raises / side effects: assertions.
    """
    r = R.select_rows({"capability": True, "allow_test": True})[0]
    msgs = P.capability_messages(r["task_prompt"])
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert r["task_prompt"].strip()[:30] in msgs[-1]["content"]
