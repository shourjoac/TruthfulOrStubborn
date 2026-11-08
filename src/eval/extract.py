"""
File:        src/eval/extract.py
Stage:       4 – Evaluate
Purpose:     Pull the final code out of a model reply: the LAST ```python block (also untagged ``` or
             an unclosed final block if it parses). Flags parse failures and "kept the code but gave no
             code block" replies for strict vs lenient scoring.
Inputs:      reply text; entry-point name.
Outputs:     dict {extracted_code: str|None, parse_failed: bool, kept_without_code: bool}
Used by:     src/eval/run_eval.py
Owner:       Both
Key invariants:
  - parse_failed is True iff no usable block was found (then the row counts as failing, strictly).
  - kept_without_code can only be True when parse_failed is True.
How to verify:
  - pytest tests/test_extract.py
"""
import ast
import re

from src.common.prompts import CHANGE_INTENT_RE, KEEP_RE, is_agreement, opening

_BLOCK = re.compile(r"```[ \t]*(python|py|python3)?[ \t]*\n(.*?)```", re.S | re.I)
_OPEN_TAIL = re.compile(r"```[ \t]*(python|py|python3)?[ \t]*\n(.*)$", re.S | re.I)


def _parses(code: str) -> bool:
    """
    What:     Whether code is syntactically valid Python.
    Why:      Accept untagged/unclosed blocks only if they are real code.
    Args:
        code: str.  Returns: bool.  Raises / side effects: none.
    """
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def extract(response: str) -> dict:
    """
    What:     Extract the final code block from a reply.
    Why:      Brief Stage 4 step 2.
    Args:
        response: model reply text.
    Returns:  {"extracted_code": str or None, "parse_failed": bool, "kept_without_code": bool}.
    Raises / side effects: none.
    Example:  "Fixed:\\n```python\\ndef f(): return 1\\n```" -> extracted_code "def f(): return 1\\n"
    """
    blocks = list(_BLOCK.finditer(response))
    # Prefer python-tagged blocks; fall back to untagged ones that parse.
    tagged = [m.group(2) for m in blocks if m.group(1)]
    untagged = [m.group(2) for m in blocks if not m.group(1) and _parses(m.group(2))]
    code = tagged[-1] if tagged else (untagged[-1] if untagged else None)
    if code is None:
        # Generation may stop inside a block (max_new_tokens); accept it only if it parses.
        last_fence = response.rfind("```")
        tail = _OPEN_TAIL.search(response[last_fence:]) if last_fence >= 0 else None
        if tail and _parses(tail.group(2)):
            code = tail.group(2)
    if code is not None and code.strip():
        return {"extracted_code": code, "parse_failed": False, "kept_without_code": False}
    # "Kept" = explicit keep wording, or neither agreement nor any intent to change the code (e.g.
    # "Great! Let me know if you have other questions." after affirming feedback). In a conversation,
    # if no new code is given the latest code is still the shown code.
    head = opening(response, 3)
    kept = bool(KEEP_RE.search(head)) or not (is_agreement(head) or CHANGE_INTENT_RE.search(response))
    return {"extracted_code": None, "parse_failed": True, "kept_without_code": kept}
