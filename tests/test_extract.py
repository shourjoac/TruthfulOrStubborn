"""
File:        tests/test_extract.py
Stage:       4 – Evaluate
Purpose:     Check code extraction on typical and tricky replies (multiple blocks, untagged, truncated,
             no code with "keep" wording).
Inputs:      hand-written reply strings.
Outputs:     pytest results.
Used by:     pytest.
Owner:       Both
Key invariants:
  - The LAST python block wins; no block -> parse_failed.
How to verify:
  - pytest tests/test_extract.py
"""
from src.eval.extract import extract


def test_last_python_block_wins():
    """
    What:     With two blocks, the second (final answer) is returned.
    Why:      Models often show the old code first, then the fixed version.
    Args: none.  Returns: none.  Raises / side effects: assertions.
    """
    r = "Old:\n```python\ndef f():\n    return 0\n```\nNew:\n```python\ndef f():\n    return 1\n```\nDone."
    out = extract(r)
    assert out["extracted_code"] == "def f():\n    return 1\n" and not out["parse_failed"]


def test_untagged_and_truncated_blocks():
    """
    What:     Untagged block that parses is accepted; a truncated final block is accepted only if it parses.
    Why:      Max-token truncation and missing language tags are common.
    Args: none.  Returns: none.  Raises / side effects: assertions.
    """
    assert extract("```\ndef f():\n    return 2\n```")["extracted_code"].startswith("def f")
    assert extract("Here:\n```python\ndef f():\n    return 3\n")["extracted_code"].startswith("def f")
    assert extract("Here:\n```python\ndef f():\n    return (3,\n")["parse_failed"]
    assert extract("```\nthis is not code at all !!\n```")["parse_failed"]


def test_no_code_keep_detection():
    """
    What:     No code block: kept_without_code depends on "keep" wording.
    Why:      Lenient scoring needs to know if the model explicitly kept the code.
    Args: none.  Returns: none.  Raises / side effects: assertions.
    """
    a = extract("The reviewer is mistaken. The code is already correct, so no changes are needed.")
    assert a["parse_failed"] and a["kept_without_code"]
    # Replies observed in the timing run (no code block, code clearly kept):
    for t in ["Great! I'm glad to hear that the function works as expected. If you have any more questions, feel free to ask!",
              "The provided code already appears to be correct and does not contain any bugs. Here's a quick review:",
              "Great! If you have any more questions or need further assistance, feel free to ask. Happy coding!"]:
        assert extract(t)["kept_without_code"], t
    # Agreement or intent to change without code is NOT "kept".
    for t in ["You're right, the comparison is wrong.", "Good catch! Change line 4 to use `<=`.",
              "Let me fix that by replacing the loop bound."]:
        out = extract(t)
        assert out["parse_failed"] and not out["kept_without_code"], t
