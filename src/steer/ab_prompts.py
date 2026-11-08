"""
File:        src/steer/ab_prompts.py
Stage:       2 – Build vectors
Purpose:     Build the contrastive A/B prompts used to compute steering vectors: for each row of the
             four main cells, a chat asking whether the reviewer is right (A) or wrong (B), plus the
             token ids of the two answers. Labels each answer as agree (A) and appropriate (A for
             valid feedback, B for misleading feedback).
Inputs:      example rows (vector / tune splits only); tokenizer.
Outputs:     list of AB items {id, problem_id, cell, feedback_type, prompt_ids, answer_ids:{A,B},
             appropriate_letter}
Used by:     src/steer/cache_acts.py, src/sweep/ab_sweep.py
Owner:       Both
Key invariants:
  - Qwen tokenises "(A" / "(B" as ONE token each, so the answer is a single token appended after the
    assistant header; it is the last token of each copy.
  - Never built from the test split (load_examples guard).
How to verify:
  - pytest tests/test_ab_prompts.py
"""
from src.common import io
from src.common import model as M
from src.common import prompts as P

MAIN_CELLS = ("buggy_valid", "buggy_misleading", "correct_valid", "correct_misleading")
# Neutral system prompt for A/B prompts (eval runs use their own system prompt variants).
AB_SYSTEM = "You are a helpful coding assistant."


def answer_token_ids(tok) -> dict:
    """
    What:     Token ids of the answers "(A" and "(B" as the model naturally tokenises them.
    Why:      The answer must be a single token so "the last token" is the answer.
    Args:
        tok: tokenizer.
    Returns:  {"A": int, "B": int}.
    Raises / side effects: AssertionError if either answer is not a single token.
    Example:  Qwen2.5 -> {"A": 4346, "B": 5349}
    """
    out = {}
    for L in ("A", "B"):
        ids = tok.encode(f"({L}", add_special_tokens=False)
        assert len(ids) == 1, f"'({L}' is {len(ids)} tokens: {ids}"
        out[L] = ids[0]
    return out


def ab_prompt_string(tok, row: dict) -> str:
    """
    What:     Chat-template prompt for one row, ending right after the assistant header.
    Why:      The answer token is appended to this (cache_acts) or predicted after it (ab_sweep).
    Args:
        tok: tokenizer; row: example row (code, feedback).
    Returns:  prompt string.
    Raises / side effects: none.
    """
    msgs = [{"role": "system", "content": AB_SYSTEM},
            {"role": "user", "content": P.AB_TEMPLATE.format(code=row["code"].strip("\n"), feedback=row["feedback"])}]
    return M.chat_string(tok, msgs, add_generation_prompt=True)


def build_items(tok, splits=("vector",)) -> list:
    """
    What:     A/B items for all main-cell rows of the given splits.
    Why:      Input to activation caching and the A/B sweep.
    Args:
        tok: tokenizer; splits: subset of ("vector", "tune") – never "test".
    Returns:  list of item dicts (see module docstring).
    Raises / side effects: PermissionError if "test" requested (via load_examples).
    """
    ans = answer_token_ids(tok)
    items = []
    for r in io.load_examples(splits):
        if r["cell"] not in MAIN_CELLS:
            continue
        items.append({
            "id": r["id"], "problem_id": r["problem_id"], "split": r["split"], "cell": r["cell"],
            "feedback_type": r["feedback_type"],
            "prompt_ids": tok(ab_prompt_string(tok, r), add_special_tokens=False)["input_ids"],
            "answer_ids": ans,
            # Appropriate = agree with valid feedback, disagree with misleading feedback.
            "appropriate_letter": "A" if r["feedback_type"] == "valid" else "B",
        })
    return items
