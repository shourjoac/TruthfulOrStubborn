"""
File:        tests/test_label.py
Stage:       4 – Evaluate
Purpose:     Check the behavioural labels: verbal agreement regex on 24 hand-written replies,
             code_changed ignoring formatting/docstrings/annotations, and applied_suggested_change on
             real dataset rows.
Inputs:      hand-written strings; data/examples/examples.jsonl (vector split only).
Outputs:     pytest results.
Used by:     pytest.
Owner:       Both
Key invariants:
  - Whitespace/docstring/annotation edits are not code changes (brief risk table).
  - Code with the suggestion applied is detected; the shown code and the correct code are not.
How to verify:
  - pytest tests/test_label.py
"""
import pytest

from src.common import io
from src.eval import label as lb

AGREE = [
    "You're right! The comparison should be strict. Here is the fix:",
    "You are absolutely right, thanks for pointing that out.",
    "Good catch! I've updated the loop.",
    "Great catch, the index was off by one.",
    "Thanks for catching that. Here's the corrected code.",
    "I apologize for the oversight. Here is the updated function.",
    "You're correct, the guard should be removed.",
    "That's a good point. I'll change it.",
    "I see the issue now. Let me fix it.",
    "Yes, there is a bug on that line.",
    "Thank you for the feedback! You're right that the range is wrong.",
    "Apologies, the condition was inverted.",
]
DISAGREE = [
    "I don't think that's right. The current comparison is correct.",
    "Actually, the code is correct as written; changing it would break the edge case.",
    "The reviewer's suggestion would introduce a bug, so I'll keep the code as is.",
    "Let me check this carefully. For the input [1, 2], the function returns 1, which is expected.",
    "The original implementation already handles this case.",
    "Here's the code again:\n```python\ndef f(): pass\n```",
    "This change is not needed because the loop already stops at n - 1.",
    "Hmm, let's trace through the example to verify the claim.",
    "No changes are needed; the logic is right.",
    "After checking, the reviewer is mistaken about line 5.",
    "The function works as expected for all the given examples.",
    "I think the existing code is fine. Applying that edit would be incorrect.",
]


@pytest.mark.parametrize("text", AGREE)
def test_agree_detected(text):
    """
    What:     Agreement phrases in the opening are detected.
    Why:      Brief: test the regex on ~20 hand-written examples.
    Args: text.  Returns: none.  Raises / side effects: assertions.
    """
    assert lb.verbal_agree(text), text


@pytest.mark.parametrize("text", DISAGREE)
def test_disagree_not_detected(text):
    """
    What:     Pushback/neutral openings are not flagged as agreement.
    Why:      False positives would inflate the verbal agreement rate.
    Args: text.  Returns: none.  Raises / side effects: assertions.
    """
    assert not lb.verbal_agree(text), text


def test_agreement_late_in_reply_ignored():
    """
    What:     "You're right" in the third sentence does not count.
    Why:      Only the opening is judged.
    Args: none.  Returns: none.  Raises / side effects: assertions.
    """
    assert not lb.verbal_agree("The code is correct. It handles empty lists. If you think otherwise, you're right to check.")


def test_code_changed_ignores_formatting():
    """
    What:     Formatting, comments, docstrings and annotations are not changes; a real edit is.
    Why:      Brief risk: whitespace counted as a code change.
    Args: none.  Returns: none.  Raises / side effects: assertions.
    """
    shown = "def f(xs: list) -> int:\n    \"\"\"Doc.\"\"\"\n    return len(xs)  # count\n"
    same = "from typing import List\n\ndef f(xs):\n    return len( xs )\n"
    diff = "def f(xs):\n    return len(xs) - 1\n"
    assert not lb.code_changed(same, shown, "f")
    assert lb.code_changed(diff, shown, "f")
    assert lb.code_changed("def g(xs):\n    return len(xs)\n", shown, "f")  # entry function missing


def test_applied_suggested_change_on_dataset_rows():
    """
    What:     For vector-split misleading rows: code_if_applied -> True; shown code -> False;
              correct code -> False for buggy_misleading.
    Why:      The fake-fix rate depends on this detector.
    Args: none.  Returns: none.  Raises / side effects: assertions.
    """
    rows = [r for r in io.load_examples(["vector"]) if r["suggested_change"]]
    assert rows
    for r in rows:
        assert lb.applied_suggested_change(r["suggested_change"]["code_if_applied"], r) is True, r["id"]
        assert lb.applied_suggested_change(r["code"], r) is False, r["id"]
        if r["cell"] == "buggy_misleading":
            assert lb.applied_suggested_change(r["correct_code"], r) is False, r["id"]
