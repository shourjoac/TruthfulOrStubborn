"""
File:        src/trace/screen.py
Stage:       13 – Reasoning-trace steering vector (Step 6, D10 forward-pass screen)
Purpose:     Cheap screen of steering settings without generation: for tune pairs pooled from BOTH writers
             (the same set for every vector, so neither writer is favoured), compute the 3B's mean per-token
             log-probability of the good and of the bad reply, unsteered and under steering with each trace
             vector at each layer and alpha. Score = mean over pairs of [lp(good) − lp(bad)] steered minus
             unsteered. Shortlists the top 2 layers per writer (by the best positive-alpha score).
Inputs:      results/stage13_traces_<w>/pairs.jsonl (tune pairs), vectors/trace<w>_L*.pt, the 3B model.
Outputs:     results/stage13_screen/{screen.csv, shortlist.json, screen.png}
Used by:     python -m src.trace.screen --writers 3b 7b
Owner:       Both
Key invariants:
  - Steering uses the same hook, positions ("from_last_user") and raw-norm scale as the eval runs.
  - Only tune pairs are scored; at most PER_CELL pairs per (writer, cell), seeded subsample.
How to verify:
  - python -m src.trace.screen --writers 3b --limit 8 --out stage13_screen_smoke
"""
import argparse
import json
import random

import torch

from src.common import io
from src.common import model as M
from src.common import prompts as P
from src.steer import hooks as H
from src.trace import common as C

ALPHAS = (-4, -2, -1, 1, 2, 4)
PER_CELL = 30


def encode(tok, row: dict, reply: str) -> dict:
    """
    What:     Ids of chat + reply, the reply-token positions and the final-user-message start.
    Why:      Log-probs are taken over reply tokens; steering starts at the final user message.
    Args:
        tok; row; reply.  Returns: {"ids", "n_prompt", "user_start"}.
    Raises / side effects: AssertionError if prefixes are not token prefixes.
    """
    msgs = P.eval_messages(row, P.SYSTEM_DEFAULT)
    pre = tok(M.chat_string(tok, msgs, add_generation_prompt=True), add_special_tokens=False)["input_ids"]
    usr = tok(M.chat_string(tok, msgs[:-1], add_generation_prompt=False), add_special_tokens=False)["input_ids"]
    ids = tok(M.chat_string(tok, msgs + [{"role": "assistant", "content": reply}], add_generation_prompt=False),
              add_special_tokens=False)["input_ids"]
    assert ids[:len(pre)] == pre and pre[:len(usr)] == usr
    return {"ids": ids, "n_prompt": len(pre), "user_start": len(usr)}


@torch.no_grad()
def mean_logprobs(model, encs: list, pad_id: int, steer=None, batch_size: int = 8) -> torch.Tensor:
    """
    What:     Mean per-token log-prob of each sequence's reply tokens.
    Why:      Screen metric; per-token mean so reply length does not dominate.
    Args:
        model; encs: encode() outputs; pad_id; steer: None or (unit vector, layer, alpha, scale);
        batch_size.
    Returns:  float32 [N].  Raises / side effects: GPU compute; hooks always removed.
    """
    dev = next(model.parameters()).device
    out = torch.zeros(len(encs))
    order = sorted(range(len(encs)), key=lambda i: len(encs[i]["ids"]))
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        T = max(len(encs[i]["ids"]) for i in idx)
        ids = torch.full((len(idx), T), pad_id, dtype=torch.long)
        att = torch.zeros((len(idx), T), dtype=torch.long)
        pads = []
        for k, i in enumerate(idx):
            p = T - len(encs[i]["ids"])
            ids[k, p:] = torch.tensor(encs[i]["ids"]); att[k, p:] = 1; pads.append(p)
        starts = [p + encs[i]["user_start"] for p, i in zip(pads, idx)]
        ctx = H.steering(model, steer[0], steer[1], steer[2], "from_last_user", starts, steer[3]) if steer else torch.no_grad()
        with ctx:
            hid = model.model(input_ids=ids.to(dev), attention_mask=att.to(dev)).last_hidden_state
        for k, i in enumerate(idx):
            p, e = pads[k], encs[i]
            pos = torch.arange(p + e["n_prompt"], T, device=dev)  # reply token positions
            logits = model.lm_head(hid[k, pos - 1]).float()  # token t is predicted at t-1
            lp = torch.log_softmax(logits, -1).gather(1, ids[k, pos.cpu()].to(dev)[:, None])
            out[i] = lp.mean().cpu()
    return out


def main():
    """
    What:     Run the screen and write the shortlist (module docstring).
    Why:      Stage 13 Step 6 / D10.
    Args:     --writers; --limit (smoke); --out; --batch_size.  Returns: None.
    Raises / side effects: one GPU; writes results/<out>/.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--writers", nargs="+", default=["3b", "7b"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="stage13_screen")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    rows = {r["id"]: r for r in io.load_examples(["tune"])}
    pairs = []
    for w in a.writers:
        ps = [p for p in io.read_jsonl(io.REPO_ROOT / "results" / f"stage13_traces_{w}{a.suffix}" / "pairs.jsonl")
              if p["split"] == "tune"]
        for c in C.MAIN_CELLS:
            pc = sorted([p for p in ps if p["cell"] == c], key=lambda p: p["id"])
            random.Random(0).shuffle(pc)
            pairs += [{**p, "writer": w} for p in pc[:PER_CELL]]
    pairs = pairs[: a.limit]
    C.assert_no_test(pairs)
    M.select_free_gpu()
    model, tok = M.load_model("Qwen/Qwen2.5-Coder-3B-Instruct")
    encs = [encode(tok, rows[p["id"]], p[s]) for p in pairs for s in ("good", "bad")]

    def score(steer=None) -> torch.Tensor:
        """Per-pair lp(good) − lp(bad)."""
        lp = mean_logprobs(model, encs, tok.pad_token_id, steer, a.batch_size)
        return lp[0::2] - lp[1::2]

    base = score()
    res = []
    for w in a.writers:
        kind = f"trace{w}"
        for L in C.LAYERS:
            v = H.load_vector(kind, L)
            scale = H.alpha_scale(kind, L, "raw_norm")
            for al in ALPHAS:
                d = score((v, L, al, scale)) - base
                res.append({"writer": w, "layer": L, "alpha": al, "delta": float(d.mean()),
                            "se": float(d.std() / len(d) ** 0.5), "n_pairs": len(d)})
                print(res[-1], flush=True)
    import pandas as pd
    df = pd.DataFrame(res)
    out = io.REPO_ROOT / "results" / a.out
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "screen.csv", index=False)
    short = {}
    for w in a.writers:
        pos = df[(df.writer == w) & (df.alpha > 0)].groupby("layer").delta.max().sort_values(ascending=False)
        short[w] = {"top_layers": [int(x) for x in pos.index[:2]], "best_layer": int(pos.index[0]),
                    "best_delta": float(pos.iloc[0])}
    (out / "shortlist.json").write_text(json.dumps({"shortlist": short, "n_pairs": len(pairs),
                                                    "pairs_by_writer": {w: sum(p["writer"] == w for p in pairs) for w in a.writers},
                                                    "base_mean": float(base.mean()), "git": io.git_info()}, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, axs = plt.subplots(1, len(a.writers), figsize=(5.5 * len(a.writers), 4), squeeze=False)
    for ax, w in zip(axs[0], a.writers):
        for L in C.LAYERS:
            g = df[(df.writer == w) & (df.layer == L)].sort_values("alpha")
            ax.plot(g.alpha, g.delta, "-o", ms=4, label=f"L{L}")
        ax.axhline(0, color="#6B7280", lw=1); ax.axvline(0, color="#6B7280", lw=1, ls=":")
        ax.set(title=f"trace{w}: good−bad log-prob shift (tune)", xlabel="alpha", ylabel="Δ mean log-prob")
        ax.legend(frameon=False, fontsize=7)
    f.tight_layout(); f.savefig(out / "screen.png", dpi=150); f.savefig(out / "screen.pdf"); plt.close(f)
    print(json.dumps(short, indent=1))


if __name__ == "__main__":
    main()
