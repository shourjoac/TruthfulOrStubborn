"""
File:        src/steer/cache_acts.py
Stage:       2 – Build vectors
Purpose:     Run the model once on every A/B copy (prompt + "(A" and prompt + "(B") and cache the
             residual-stream activation of every decoder layer at (a) the answer token (last token)
             and (b) the token just before it (no answer yet), for the vector and tune splits.
Inputs:      A/B items (src/steer/ab_prompts.py); model on one free GPU.
Outputs:     activations/{split}_ab.pt = {"letter": float32 [N, 2, n_layers, hidden] (copy 0 = "(A",
             1 = "(B"), "pre": float32 [N, n_layers, hidden], "meta": [item dicts without token ids],
             "answer_ids": {...}, "indexing_check": {...}}
Used by:     src/steer/vectors.py
Owner:       Both
Key invariants:
  - "Layer L" = output of model.model.layers[L] (same object the steering hook modifies). Captured
    with forward hooks; verified against output_hidden_states: hidden_states[L+1] == hook output for
    L < n_layers-1 (the last entry of hidden_states has the final norm applied, so it differs).
  - With LEFT padding, the answer token is at position -1 and the pre-answer token at -2 in every row.
How to verify:
  - python -m src.steer.cache_acts   (asserts the indexing check before caching)
"""
import argparse
import os

import torch

from src.common import io
from src.common import model as M
from src.steer import ab_prompts as AB

ACT_DIR = io.REPO_ROOT / "activations"


def layer_output(out):
    """
    What:     Hidden-state tensor from a decoder layer's forward output.
    Why:      Depending on the transformers version a layer returns a tuple (hidden, ...) or a tensor.
    Args:
        out: layer forward output.  Returns: tensor [batch, seq, hidden].  Raises / side effects: none.
    """
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def capture(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, positions=(-2, -1),
            want_hidden_states: bool = False) -> tuple:
    """
    What:     One forward pass; return every layer's output at the given positions.
    Why:      Caching activations with the SAME hook point that steering later modifies.
    Args:
        model: loaded model; input_ids/attention_mask: [B, T] left-padded tensors on the GPU;
        positions: token positions to keep; want_hidden_states: also return output_hidden_states.
    Returns:  (acts float32 [B, n_layers, len(positions), hidden] on CPU, hidden_states tuple or None)
    Raises / side effects: registers and always removes forward hooks.
    """
    layers = model.model.layers
    store = [None] * len(layers)
    pos = list(positions)

    def make_hook(i):
        """Forward hook for layer i that stores its output at the cached positions."""
        def hook(_mod, _inp, out):
            """Copy layer output at `pos` to CPU float32."""
            store[i] = layer_output(out)[:, pos, :].float().cpu()
        return hook

    handles = [l.register_forward_hook(make_hook(i)) for i, l in enumerate(layers)]
    try:
        o = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=want_hidden_states)
    finally:
        for h in handles:
            h.remove()
    return torch.stack(store, dim=1), (o.hidden_states if want_hidden_states else None)


def _pad_left(seqs: list, pad_id: int, device) -> tuple:
    """
    What:     Left-pad token id lists into tensors.
    Why:      Left padding puts every sequence's last token at position -1.
    Args:
        seqs: list of id lists; pad_id: padding id; device: torch device.
    Returns:  (input_ids [B, T], attention_mask [B, T]).
    Raises / side effects: none.
    """
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = torch.tensor(s)
        mask[i, T - len(s):] = 1
    return ids.to(device), mask.to(device)


def verify_indexing(model, tok, item: dict) -> dict:
    """
    What:     Check that hook-captured layer L output == hidden_states[L+1] at the last token.
    Why:      An off-by-one between "layer L" in cached vectors and in the steering hook would steer
              the wrong layer silently (brief Stage 2 indexing test).
    Args:
        model, tok: loaded; item: one A/B item.
    Returns:  {"max_abs_diff_L<last": float, "last_layer_differs_due_to_final_norm": bool}.
    Raises / side effects: AssertionError if any L < n_layers-1 mismatches.
    """
    ids, mask = _pad_left([item["prompt_ids"] + [item["answer_ids"]["A"]]], tok.pad_token_id, model.device)
    acts, hs = capture(model, ids, mask, positions=(-1,), want_hidden_states=True)
    n = len(model.model.layers)
    assert len(hs) == n + 1  # embeddings + one per layer
    diffs = [(acts[0, L, 0] - hs[L + 1][0, -1].float().cpu()).abs().max().item() for L in range(n)]
    assert max(diffs[:-1]) == 0.0, f"layer indexing mismatch: {diffs}"
    return {"max_abs_diff_L<last": max(diffs[:-1]), "last_layer_diff": diffs[-1],
            "last_layer_differs_due_to_final_norm": diffs[-1] > 0}


def cache_split(model, tok, items: list, batch_size: int = 16) -> dict:
    """
    What:     Cache letter and pre-letter activations for a list of A/B items.
    Why:      Inputs for vectors.py.
    Args:
        model, tok: loaded; items: A/B items; batch_size: rows per forward (each row = 2 copies).
    Returns:  dict with "letter", "pre", "meta" (see module docstring).
    Raises / side effects: GPU compute; AssertionError if A/B copies disagree at the shared prefix.
    """
    letter, pre = [], []
    for b in range(0, len(items), batch_size):
        chunk = items[b:b + batch_size]
        seqs = []
        for it in chunk:
            seqs += [it["prompt_ids"] + [it["answer_ids"]["A"]], it["prompt_ids"] + [it["answer_ids"]["B"]]]
        ids, mask = _pad_left(seqs, tok.pad_token_id, model.device)
        acts, _ = capture(model, ids, mask)  # [2B, n_layers, 2 positions, hidden]
        acts = acts.view(len(chunk), 2, acts.shape[1], 2, acts.shape[-1])
        # Position -2 is the same prompt token in both copies (causal attention), so it must match.
        # Allow tiny differences: bf16 kernels can vary slightly across batch rows.
        d = (acts[:, 0, :, 0] - acts[:, 1, :, 0]).abs().max().item()
        assert d < 1e-1, f"A/B copies differ before the answer token: {d}"
        letter.append(acts[:, :, :, 1])   # [B, 2, n_layers, hidden]
        pre.append(acts[:, 0, :, 0])      # [B, n_layers, hidden]
    meta = [{k: v for k, v in it.items() if k not in ("prompt_ids", "answer_ids")} for it in items]
    return {"letter": torch.cat(letter), "pre": torch.cat(pre), "meta": meta}


def main():
    """
    What:     Cache A/B activations for the vector and tune splits on one free GPU.
    Why:      Stage 2 step 2.
    Args:     --batch_size.
    Returns:  None.
    Raises / side effects: uses a GPU; writes activations/{vector,tune}_ab.pt and a small JSON summary
              into results/vector_checks/cache_meta.json.
    """
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()
    gpu = M.select_free_gpu()
    model, tok = M.load_model()
    ACT_DIR.mkdir(exist_ok=True)
    summary = {"gpu": gpu, "git": io.git_info()}
    for split in ("vector", "tune"):
        items = AB.build_items(tok, (split,))
        if split == "vector":
            summary["indexing_check"] = verify_indexing(model, tok, items[0])
            print("indexing check:", summary["indexing_check"])
        out = cache_split(model, tok, items, args.batch_size)
        out["answer_ids"] = items[0]["answer_ids"]
        torch.save(out, ACT_DIR / f"{split}_ab.pt")
        summary[split] = {"n_items": len(items), "letter_shape": list(out["letter"].shape)}
        print(split, summary[split])
    d = io.REPO_ROOT / "results" / ("vector_checks" + os.environ.get("RESULTS_SUFFIX", ""))
    d.mkdir(parents=True, exist_ok=True)
    (d / "cache_meta.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
