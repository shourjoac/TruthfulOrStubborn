"""
File:        tests/test_hooks.py
Stage:       3 – Hooks
Purpose:     Test the steering hook on a tiny randomly initialised Qwen2 model on CPU (same layer
             classes and output conventions as the real model): alpha=0 is exact, a large alpha
             changes logits, hooks are removed (also after an exception), position modes steer
             exactly the intended positions.
Inputs:      none (model built from a small Qwen2Config).
Outputs:     pytest results.
Used by:     pytest.
Owner:       Both
Key invariants:
  - Brief Stage 3 tests (a), (b), (c), plus position masking.
How to verify:
  - pytest tests/test_hooks.py
"""
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.steer.cache_acts import capture
from src.steer.hooks import steering


@pytest.fixture(scope="module")
def tiny():
    """
    What:     Tiny Qwen2 (2 layers, hidden 32) in eval mode, fixed seed.
    Why:      Fast CPU stand-in for the real model.
    Args: none.  Returns: model.  Raises / side effects: none.
    """
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    return Qwen2ForCausalLM(cfg).eval()


def _gen(m, ids):
    """
    What:  Greedy-generate 8 tokens.  Why: test helper.
    Args: m model, ids [1, T].  Returns: tensor.  Raises / side effects: none.
    """
    with torch.no_grad():
        return m.generate(ids, max_new_tokens=8, do_sample=False, pad_token_id=0)


def test_alpha_zero_exact(tiny):
    """
    What:     alpha=0 gives identical greedy output and identical logits.
    Why:      Brief test (a).
    Args: tiny.  Returns: none.  Raises / side effects: assertions.
    """
    ids = torch.tensor([[5, 6, 7, 8, 9]])
    v = torch.randn(32)
    v /= v.norm()
    base = _gen(tiny, ids)
    with steering(tiny, v, 1, 0.0, "all"):
        steered = _gen(tiny, ids)
        logits0 = tiny(ids).logits
    assert torch.equal(base, steered)
    assert torch.equal(logits0, tiny(ids).logits)


def test_large_alpha_changes_logits_and_hook_removed(tiny):
    """
    What:     Large alpha changes logits; after exit (normal or exception) logits are back to baseline.
    Why:      Brief tests (b) and (c): steering must not leak into later unsteered runs.
    Args: tiny.  Returns: none.  Raises / side effects: assertions.
    """
    ids = torch.tensor([[5, 6, 7, 8, 9]])
    v = torch.randn(32)
    v /= v.norm()
    with torch.no_grad():
        base = tiny(ids).logits
        with steering(tiny, v, 0, 8.0, "all", mean_norm=1.0):
            steered = tiny(ids).logits
        assert not torch.allclose(base, steered)
        assert torch.equal(base, tiny(ids).logits)
        with pytest.raises(RuntimeError):
            with steering(tiny, v, 0, 8.0, "all"):
                raise RuntimeError("boom")
        assert torch.equal(base, tiny(ids).logits)
    assert all(len(l._forward_hooks) == 0 for l in tiny.model.layers)


def test_position_modes_steer_exact_positions(tiny):
    """
    What:     Compare layer-1 outputs with/without steering at layer 1 for each mode (batch of 2,
              left-padded): difference must be exactly `add` at steered positions and 0 elsewhere.
    Why:      A wrong mask would steer the system prompt or padding silently.
    Args: tiny.  Returns: none.  Raises / side effects: assertions.
    """
    ids = torch.tensor([[0, 0, 5, 6, 7, 8], [3, 4, 5, 6, 7, 8]])
    mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
    v = torch.zeros(32)
    v[3] = 1.0
    base, _ = capture(tiny, ids, mask, positions=tuple(range(6)))
    for mode, starts, expect in [("all", None, [[1] * 6, [1] * 6]),
                                 ("from_last_user", [4, 3], [[0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1]]),
                                 ("generated_only", None, [[0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 1]])]:
        with steering(tiny, v, 1, 2.0, mode, starts=starts, mean_norm=1.0):
            st, _ = capture(tiny, ids, mask, positions=tuple(range(6)))
        diff = (st - base)[:, 1]                      # layer 1 output, [B, T, H]
        got = (diff.abs().sum(-1) > 1e-6).int().tolist()
        assert got == expect, (mode, got)
        assert torch.allclose(diff[..., 3][torch.tensor(expect).bool()], torch.tensor(2.0))
