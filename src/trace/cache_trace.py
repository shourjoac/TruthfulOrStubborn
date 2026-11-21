"""
File:        src/trace/cache_trace.py
Stage:       13 – Reasoning-trace steering vector (Step 3)
Purpose:     The 3B reads each kept good/bad reply as its own assistant turn (neutral eval system prompt,
             teacher-forced, nothing generated). For layers LAYERS we store, per reply, the mean layer
             output over the reply's reasoning tokens (before the first code fence), and the activation at
             the last prompt token. Also caches the last-prompt-token activation of every tune main-cell
             prompt, for the monitoring check (plot 2).
Inputs:      results/stage13_traces_<writer>/pairs.jsonl; data/examples/examples.jsonl; the 3B model.
Outputs:     activations/stage13_<writer>.pt {layers, good, bad, prompt_last [N, nL, H] float32, meta},
             activations/stage13_tune_prompts.pt {layers, prompt_last, meta}
Used by:     python -m src.trace.cache_trace --writers 3b 7b
Owner:       Both
Key invariants:
  - Hooks read model.model.layers[L] output, the same point the steering hook modifies.
  - The reasoning mask covers only reply tokens before the first ``` (whole reply if < 5 such tokens);
    never prompt tokens, never the code block (tests/test_trace.py).
  - The chat prefix must tokenise to a token prefix of the full sequence (asserted).
How to verify:
  - pytest tests/test_trace.py ; python -m src.trace.cache_trace --writers 3b --limit 8
"""
import argparse
import json

import torch

from src.common import io
from src.common import model as M
from src.common import prompts as P
from src.trace import common as C

ACT_DIR = io.REPO_ROOT / "activations"
READER = "Qwen/Qwen2.5-Coder-3B-Instruct"


def encode(tok, row: dict, reply: str = None) -> dict:
    """
    What:     Token ids of the eval chat (+ reply as the assistant turn), the reasoning-token mask and the
              index of the last prompt token.
    Why:      Exact token bookkeeping is where a silent bug would hide (wrong span = wrong vector).
    Args:
        tok: 3B tokenizer; row: example row; reply: assistant text, or None for the prompt only.
    Returns:  {"ids": list[int], "mask": list[bool], "last": int, "n_reason": int}.
    Raises / side effects: AssertionError if the prefix is not a token prefix.
    Example:  encode(tok, row, "Looks right.\\n```python\\n...```")["n_reason"] -> tokens of "Looks right."
    """
    msgs = P.eval_messages(row, P.SYSTEM_DEFAULT)
    prefix = M.chat_string(tok, msgs, add_generation_prompt=True)
    ids_pre = tok(prefix, add_special_tokens=False)["input_ids"]
    if reply is None:
        return {"ids": ids_pre, "mask": [False] * len(ids_pre), "last": len(ids_pre) - 1, "n_reason": 0}
    full = M.chat_string(tok, msgs + [{"role": "assistant", "content": reply}], add_generation_prompt=False)
    assert full.startswith(prefix), "chat prefix mismatch"
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    assert ids[:len(ids_pre)] == ids_pre, "chat prefix is not a token prefix"
    start = len(prefix)
    # The template may strip the reply; locate it in the rendered string to get exact char spans.
    rs = full.find(reply.strip(), start)
    assert rs >= 0, "reply text not found in rendered chat"
    body = reply.strip()
    r_end, reason_end = rs + len(body), rs + C.reasoning_end(body)

    def span(lo, hi):
        """Token mask for tokens fully inside [lo, hi) and after the prompt."""
        return [i >= len(ids_pre) and a >= lo and b <= hi and b > a for i, (a, b) in enumerate(offs)]

    mask = span(rs, reason_end)
    if sum(mask) < 5:  # reply opens with code: fall back to the whole reply
        mask = span(rs, r_end)
    return {"ids": ids, "mask": mask, "last": len(ids_pre) - 1, "n_reason": sum(mask)}


@torch.no_grad()
def read_batch(model, encs: list, pad_id: int, layers=C.LAYERS) -> tuple:
    """
    What:     One forward pass over left-padded sequences; per layer, the masked mean and the last-prompt
              activation.
    Why:      Step 3 (mean over reasoning tokens) and the monitoring read, from one pass.
    Args:
        model: 3B; encs: encode() outputs; pad_id: tokenizer pad id; layers: layer indices.
    Returns:  (mean float32 [B, nL, H] (zeros where the mask is empty), last float32 [B, nL, H]).
    Raises / side effects: registers and always removes forward hooks.
    """
    T = max(len(e["ids"]) for e in encs)
    dev = next(model.parameters()).device
    ids = torch.full((len(encs), T), pad_id, dtype=torch.long)
    att = torch.zeros((len(encs), T), dtype=torch.long)
    msk = torch.zeros((len(encs), T), dtype=torch.bool)
    last = []
    for i, e in enumerate(encs):
        pad = T - len(e["ids"])  # left padding shifts every index by `pad`
        ids[i, pad:] = torch.tensor(e["ids"])
        att[i, pad:] = 1
        msk[i, pad:] = torch.tensor(e["mask"])
        last.append(pad + e["last"])
    ids, att, msk = ids.to(dev), att.to(dev), msk.to(dev)
    last = torch.tensor(last, device=dev)
    store = {}

    def make(L):
        """Hook storing the masked mean and last-prompt activation of layer L."""
        def hook(_m, _i, out):
            """Reduce on GPU, copy small results to CPU."""
            h = (out[0] if isinstance(out, tuple) else out).float()
            m = msk[..., None].float()
            store[L] = ((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu(), h[torch.arange(h.shape[0], device=dev), last].cpu()
        return hook

    hs = [model.model.layers[L].register_forward_hook(make(L)) for L in layers]
    try:
        model(input_ids=ids, attention_mask=att)
    finally:
        for h in hs:
            h.remove()
    return torch.stack([store[L][0] for L in layers], 1), torch.stack([store[L][1] for L in layers], 1)


def run(model, tok, encs: list, batch_size: int) -> tuple:
    """
    What:     read_batch over a list, length-sorted for less padding; results in input order.
    Why:      Throughput.
    Args:
        model, tok; encs: encode() outputs; batch_size.
    Returns:  (mean [N, nL, H], last [N, nL, H]).  Raises / side effects: GPU compute.
    """
    order = sorted(range(len(encs)), key=lambda i: len(encs[i]["ids"]))
    means, lasts = [None] * len(encs), [None] * len(encs)
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        mn, ls = read_batch(model, [encs[i] for i in idx], tok.pad_token_id)
        for k, i in enumerate(idx):
            means[i], lasts[i] = mn[k], ls[k]
    return torch.stack(means), torch.stack(lasts)


def main():
    """
    What:     Cache trace activations for each writer and tune-prompt activations (module docstring).
    Why:      Stage 13 Step 3.
    Args:     --writers; --batch_size; --limit (smoke test).
    Returns:  None.  Raises / side effects: one GPU; writes activations/stage13_*.pt.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--writers", nargs="+", default=["3b", "7b"])
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    rows = {r["id"]: r for r in io.load_examples(["vector", "tune"])}
    M.select_free_gpu()
    model, tok = M.load_model(READER)
    ACT_DIR.mkdir(exist_ok=True)
    for w in a.writers:
        pairs = io.read_jsonl(io.REPO_ROOT / "results" / f"stage13_traces_{w}{a.suffix}" / "pairs.jsonl")[: a.limit]
        C.assert_no_test(pairs)
        eg = [encode(tok, rows[p["id"]], p["good"]) for p in pairs]
        eb = [encode(tok, rows[p["id"]], p["bad"]) for p in pairs]
        g, last = run(model, tok, eg, a.batch_size)
        b, _ = run(model, tok, eb, a.batch_size)
        meta = [{k: p[k] for k in ("id", "problem_id", "split", "cell", "good_mode", "bad_mode")} |
                {"n_reason_good": x["n_reason"], "n_reason_bad": y["n_reason"]} for p, x, y in zip(pairs, eg, eb)]
        torch.save({"layers": list(C.LAYERS), "good": g, "bad": b, "prompt_last": last, "meta": meta},
                   ACT_DIR / f"stage13_{w}{a.suffix}.pt")
        print(f"{w}: {len(pairs)} pairs cached; median reasoning tokens good/bad = "
              f"{sorted(x['n_reason'] for x in eg)[len(eg) // 2]}/{sorted(x['n_reason'] for x in eb)[len(eb) // 2]}")
    tune = sorted((r for r in rows.values() if r["split"] == "tune" and r["cell"] in C.MAIN_CELLS), key=lambda r: r["id"])[: a.limit]
    _, last = run(model, tok, [encode(tok, r) for r in tune], a.batch_size)
    torch.save({"layers": list(C.LAYERS), "prompt_last": last,
                "meta": [{k: r[k] for k in ("id", "problem_id", "split", "cell")} for r in tune]},
               ACT_DIR / f"stage13_tune_prompts{a.suffix}.pt")
    print(json.dumps({"tune_prompts": len(tune)}))


if __name__ == "__main__":
    main()
