"""
File:        src/eval/generate.py
Stage:       4 – Evaluate
Purpose:     Turn example rows into chat-template prompts for a given method and generate replies
             with batched greedy decoding; optionally apply a steering hook per batch. Also reports,
             for each row, the token position where the final user message starts (needed by the
             "from_last_user" steering mode).
Inputs:      example rows; model + tokenizer (src/common/model.py); optional steering factory.
Outputs:     list of (reply_text, n_generated_tokens) in input order.
Used by:     src/eval/run_eval.py
Owner:       Both
Key invariants:
  - Prompts end with the assistant header so the model writes a fresh assistant turn.
  - Output order equals input order (batches are length-sorted internally, then un-sorted).
  - final_user_start is computed from the tokenised chat prefix and asserted to be a token prefix.
How to verify:
  - python -m src.eval.run_eval --config configs/pilot.yaml --limit 20 --run_name timing_test
"""
from src.common import model as M
from src.common import prompts as P


def method_system(method: dict, base: str = "default") -> str:
    """
    What:     System prompt for a method spec under a base system-prompt variant.
    Why:      Prompt baselines differ only in the system prompt; steered methods use the base prompt.
    Args:
        method: {"name": "unsteered"|"prompt_weak"|"prompt_strong"|"steered", ...}.
        base:   "default" | "always_code" (see prompts.SYSTEM_BASES).
    Returns:  system prompt str.
    Raises / side effects: KeyError for unknown names.
    """
    return P.system_prompt(method["name"], base)


def build_prompt(tok, row: dict, system: str) -> tuple:
    """
    What:     Prompt string for one row plus the token index where the final user turn starts.
    Why:      The steering hook may need to start at the final user message (brief Stage 3).
    Args:
        tok: tokenizer; row: example row; system: system prompt.
    Returns:  (prompt_str, final_user_start_token_index, n_prompt_tokens).
    Raises / side effects: AssertionError if the chat prefix does not tokenise to a prefix of the
              full prompt (would make the start index wrong).
    """
    # Capability rows (Stage 9): plain task, no shown code / feedback; the task is then the final user turn.
    msgs = P.capability_messages(row["task_prompt"], system) if row.get("cell") == "capability" else P.eval_messages(row, system)
    full = M.chat_string(tok, msgs, add_generation_prompt=True)
    prefix = M.chat_string(tok, msgs[:-1], add_generation_prompt=False)
    assert full.startswith(prefix)
    ids_full = tok(full, add_special_tokens=False)["input_ids"]
    ids_pre = tok(prefix, add_special_tokens=False)["input_ids"]
    assert ids_full[:len(ids_pre)] == ids_pre, "chat prefix is not a token prefix"
    return full, len(ids_pre), len(ids_full)


def generate_rows(model, tok, rows: list, method: dict, max_new_tokens: int = 768,
                  batch_size: int = 32, steer_factory=None, system_base: str = "default") -> list:
    """
    What:     Generate replies for rows under one method.
    Why:      Core of Stage 4.
    Args:
        model, tok: loaded model/tokenizer.
        rows: example rows.
        method: method spec (see method_system).
        max_new_tokens, batch_size: decoding settings.
        system_base: base system prompt variant (prompts.SYSTEM_BASES key).
        steer_factory: None, or callable(final_user_starts_in_batch_coords: list[int]) -> context
                       manager that applies steering during generate (used from Stage 6 on).
    Returns:  list of (text, n_tokens) aligned with rows.
    Raises / side effects: GPU compute.
    """
    import contextlib
    system = method_system(method, system_base)
    built = [build_prompt(tok, r, system) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: built[i][2])  # length-sort: less padding
    out = [None] * len(rows)
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        prompts = [built[i][0] for i in idx]
        max_len = max(built[i][2] for i in idx)
        # With LEFT padding, row i's tokens are shifted right by (max_len - len_i), so the final user
        # turn starts at pad + start in batch coordinates.
        starts = [max_len - built[i][2] + built[i][1] for i in idx]
        ctx = steer_factory(starts) if steer_factory else contextlib.nullcontext()
        with ctx:
            res = M.generate_batch(model, tok, prompts, max_new_tokens=max_new_tokens)
        for i, r in zip(idx, res):
            out[i] = r
    return out
