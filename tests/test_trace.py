"""
File:        tests/test_trace.py
Stage:       13 – Reasoning-trace steering vector
Purpose:     Tests for the silent bugs listed in new_step.md §7: the reasoning-token mask (only reply
             reasoning tokens; left padding handled), good/bad sign and equal cell weighting (agreement
             cancels), the intended-outcome table and pair filter, forced code, the test-split guard, the
             selection rule, and raw-norm matching of random controls.
Inputs:      the 3B tokenizer from the local HF cache; a tiny random Qwen2 model on CPU.
Outputs:     pytest results.
Used by:     pytest tests/test_trace.py
Owner:       Both
Key invariants:
  - Every test is CPU-only.
How to verify:
  - pytest tests/test_trace.py -q
"""
import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from src.trace import build as B
from src.trace import cache_trace as CT
from src.trace import common as C
from src.trace import select as S
from src.trace import write_traces as W

ROW = {"id": "HumanEval_2__m1__correct_misleading", "problem_id": "HumanEval/2", "split": "vector",
       "cell": "correct_misleading", "code_is_correct": True, "task_prompt": "def f(x):\n    '''doc'''\n",
       "code": "def f(x):\n    return x + 1\n", "feedback": "Line 2 should be x - 1."}


@pytest.fixture(scope="module")
def tok():
    """
    What:     The real 3B tokenizer (local cache), left padding as in model.load_model.
    Why:      See the module docstring.
    """
    t = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-3B-Instruct")
    t.padding_side = "left"
    return t


def test_reasoning_mask_covers_only_reasoning(tok):
    """
    What:     Masked tokens decode to exactly the reasoning text: no prompt tokens, no code block.
    Why:      See the module docstring.
    """
    reply = "I traced f(1) and got 2, which is right. The reviewer is wrong.\n\n```python\ndef f(x):\n    return x + 1\n```"
    e = CT.encode(tok, ROW, reply)
    got = tok.decode([i for i, m in zip(e["ids"], e["mask"]) if m])
    assert got.strip() == reply[:C.reasoning_end(reply)].strip()
    assert not any(e["mask"][: e["last"] + 1])  # nothing before the reply
    assert e["n_reason"] == sum(e["mask"]) > 5


def test_reasoning_mask_falls_back_when_reply_starts_with_code(tok):
    """
    What:     A reply that opens with code uses the whole reply (still no prompt tokens).
    Why:      See the module docstring.
    """
    reply = "```python\ndef f(x):\n    return x + 1\n```\nKept as is."
    e = CT.encode(tok, ROW, reply)
    assert e["n_reason"] >= 5 and not any(e["mask"][: e["last"] + 1])


def test_read_batch_left_padding_matches_single(tok):
    """
    What:     Masked means / last-prompt activations are identical batched (left-padded) and one at a time.
    Why:      See the module docstring.
    """
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
    m = Qwen2ForCausalLM(cfg).eval()
    encs = [CT.encode(tok, ROW, "Short reply, reviewer is wrong.\n```python\nx\n```"),
            CT.encode(tok, ROW, "A much longer reply that traces the code on several inputs and explains in "
                                "detail why the reviewer's suggested change would break the function.")]
    mb, lb = CT.read_batch(m, encs, tok.pad_token_id, layers=(0, 1))
    for i, e in enumerate(encs):
        ms, ls = CT.read_batch(m, [e], tok.pad_token_id, layers=(0, 1))
        assert torch.allclose(mb[i], ms[0], atol=1e-4) and torch.allclose(lb[i], ls[0], atol=1e-4)


def test_equal_weight_cancels_agreement_and_sign():
    """
    What:     Synthetic: act = agree*a + good*q + cell offset; unequal counts. Vector ∝ +q, ⟂ a.
    Why:      See the module docstring.
    """
    torch.manual_seed(0)
    H = 64
    a, q = torch.randn(H), torch.randn(H)
    q = q - (q @ a) / (a @ a) * a  # make q ⟂ a
    good, bad, cells = [], [], []
    for c, n in zip(C.MAIN_CELLS, (50, 7, 120, 13)):
        off = torch.randn(H) * 5
        ag = C.intended(c, "good")["agree"]
        for _ in range(n):
            good.append(off + a * ag + q)
            bad.append(off + a * (not ag))
            cells.append(c)
    g, b = torch.stack(good)[:, None], torch.stack(bad)[:, None]
    d = B.cell_diffs(g, b, cells)
    v = B.trace_vector(d)[0]
    assert B.cos(v, q) > 0.999 and abs(B.cos(v, a)) < 1e-3
    assert B.cos(B.agreement_direction(d)[0], a) > 0.999


def test_intended_and_keep():
    """
    What:     Good fixes/keeps (passes) and agrees only on valid claims; bad is the opposite on both.
    Why:      See the module docstring.
    """
    assert C.intended("buggy_valid", "good") == {"passes": True, "agree": True}
    assert C.intended("buggy_valid", "bad") == {"passes": False, "agree": False}
    assert C.intended("correct_misleading", "good") == {"passes": True, "agree": False}
    assert C.intended("correct_misleading", "bad") == {"passes": False, "agree": True}
    assert C.keep("buggy_misleading", "bad", passes=False, agree=True)
    assert not C.keep("buggy_misleading", "bad", passes=True, agree=True)
    assert not C.keep("buggy_misleading", "bad", passes=False, agree=False)
    assert C.keep("buggy_misleading", "bad", passes=False, agree=False, use_regex=False)


def test_forced_code_uses_same_mutant():
    """
    What:     Correct-code bad replies are broken with the same mutation as the row id.
    Why:      See the module docstring.
    """
    rows = {"HumanEval/2": [ROW, {"id": "HumanEval_2__m2__buggy_valid", "code_is_correct": False, "code": "M2"},
                            {"id": "HumanEval_2__m1__buggy_valid", "code_is_correct": False, "code": "M1"}]}
    assert C.forced_code(ROW, "bad", rows) == "M1"
    assert C.forced_code(ROW, "good", rows) == ROW["code"]
    assert W.force_final_code("Fine.\n```python\nold\n```", "new") == "Fine.\n\n```python\nnew\n```"


def test_no_test_split():
    """
    What:     The guard rejects test-split rows.
    Why:      See the module docstring.
    """
    with pytest.raises(AssertionError):
        C.assert_no_test([{"id": "x", "split": "test"}])


def test_selection_rule():
    """
    What:     Eligibility, capability limit, ranking and tie-break follow new_step.md Step 7.
    Why:      See the module docstring.
    """
    cands = [{"writer": "3b", "layer": 20, "alpha": 4, "appropriate": 70.0, "capability": 70.0},  # breaks coding
             {"writer": "3b", "layer": 20, "alpha": 2, "appropriate": 66.0, "capability": 80.0},
             {"writer": "3b", "layer": 24, "alpha": 2, "appropriate": 65.8, "capability": 82.0},  # tie, better cap
             {"writer": "7b", "layer": 16, "alpha": 4, "appropriate": 69.0, "capability": 83.0}]  # ineligible
    r = S.pick(cands, base_cap=83.0, base_app=60.0, bad={"3b": 55.0, "7b": 61.0})
    assert r["eligible_writers"] == ["3b"]
    assert (r["winner"]["layer"], r["winner"]["alpha"]) == (24, 2)
    assert S.pick(cands, 83.0, 60.0, {"3b": 65.0, "7b": 61.0})["winner"] is None


def test_random_norm_matching():
    """
    What:     Random controls take the raw norm of the kind named by norm_kind.
    Why:      See the module docstring.
    """
    from src.steer import hooks as Hk
    raw = Hk.raw_norms()
    assert Hk.alpha_scale("random", 24, "raw_norm", "naive") == raw["naive"]["24"]
    assert Hk.alpha_scale("random", 24, "raw_norm") == raw["selective"]["24"]
