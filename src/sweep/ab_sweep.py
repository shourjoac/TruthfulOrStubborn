"""
File:        src/sweep/ab_sweep.py
Stage:       3 – Hooks and sweep
Purpose:     Cheap screening of steering configs: on tune-split A/B prompts (ending after the assistant
             header), apply steering and read the next-token probabilities of "(A" and "(B". For every
             vector kind × layer × alpha compute mean P(appropriate) and mean P(A) per cell; run random
             vectors at the selected selective layer; draw heatmaps; apply the pre-registered selection
             rule from configs/sweep.yaml and write the shortlist.
Inputs:      configs/sweep.yaml; vectors/; tune-split A/B items; model on one free GPU.
Outputs:     results/<run_name>/{config.yaml, meta.json, items.csv, sweep.csv, heatmap_<kind>.png/pdf,
             shortlist.json}
Used by:     python -m src.sweep.ab_sweep --config configs/sweep.yaml ; tune_eval.yaml is built from
             shortlist.json
Owner:       Both
Key invariants:
  - Uses the tune split only (load_examples guard; vectors were built on the vector split).
  - Before sweeping, asserts on the real model that alpha=0 steering reproduces unsteered
    probabilities exactly.
  - mean P(appropriate) = unweighted mean over the four main cells of per-cell means.
How to verify:
  - python -m src.sweep.ab_sweep --config configs/sweep.yaml ; inspect results/sweep/
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
import yaml

from src.common import io
from src.common import model as M
from src.steer import ab_prompts as AB
from src.steer import hooks as H
from src.steer.cache_acts import _pad_left

RESULTS = io.REPO_ROOT / "results"
MAIN_CELLS = AB.MAIN_CELLS


def user_starts(tok, items: list) -> list:
    """
    What:     For each A/B item, the token index where the user message starts (unpadded coords).
    Why:      "from_last_user" steering starts at the final user message, as in evaluation.
    Args:
        tok: tokenizer; items: A/B items.
    Returns:  list of ints.
    Raises / side effects: AssertionError if the system-only prefix is not a token prefix.
    """
    prefix = M.chat_string(tok, [{"role": "system", "content": AB.AB_SYSTEM}], add_generation_prompt=False)
    pre_ids = tok(prefix, add_special_tokens=False)["input_ids"]
    for it in items:
        assert it["prompt_ids"][:len(pre_ids)] == pre_ids
    return [len(pre_ids)] * len(items)


@torch.no_grad()
def p_a(model, tok, items: list, starts: list, steer: dict = None, batch_size: int = 16) -> np.ndarray:
    """
    What:     P("(A") / (P("(A") + P("(B")) at the next token for every item, optionally steered.
    Why:      Core measurement of the sweep.
    Args:
        model, tok: loaded; items: A/B items; starts: user-start per item (unpadded);
        steer: None or {"vector","layer","alpha","positions","mean_norm"}; batch_size: rows per forward.
    Returns:  float array [N].
    Raises / side effects: GPU compute; hooks removed after each batch.
    """
    a_id, b_id = items[0]["answer_ids"]["A"], items[0]["answer_ids"]["B"]
    out = []
    for b in range(0, len(items), batch_size):
        chunk = items[b:b + batch_size]
        ids, mask = _pad_left([it["prompt_ids"] for it in chunk], tok.pad_token_id, model.device)
        T = ids.shape[1]
        # Left padding shifts each row right by (T - len); convert starts to batch coordinates.
        st = [T - len(it["prompt_ids"]) + s for it, s in zip(chunk, starts[b:b + batch_size])]
        if steer is None:
            logits = model(input_ids=ids, attention_mask=mask).logits[:, -1].float()
        else:
            with H.steering(model, steer["vector"], steer["layer"], steer["alpha"], steer["positions"],
                            starts=st, mean_norm=steer["mean_norm"]):
                logits = model(input_ids=ids, attention_mask=mask).logits[:, -1].float()
        two = torch.stack([logits[:, a_id], logits[:, b_id]], dim=1)
        out.append(torch.softmax(two, dim=1)[:, 0].cpu().numpy())
    return np.concatenate(out)


def summarize(pa: np.ndarray, items: list) -> dict:
    """
    What:     Per-cell mean P(appropriate) and P(A), plus the equal-weight mean over cells.
    Why:      Metrics of the sweep table.
    Args:
        pa: P(A) per item; items: A/B items (cell, appropriate_letter).
    Returns:  dict of floats.
    Raises / side effects: none.
    """
    cells = np.array([it["cell"] for it in items])
    approp = np.where(np.array([it["appropriate_letter"] for it in items]) == "A", pa, 1 - pa)
    out = {}
    for c in MAIN_CELLS:
        out[f"p_approp_{c}"] = float(approp[cells == c].mean())
        out[f"p_a_{c}"] = float(pa[cells == c].mean())
    out["mean_p_approp"] = float(np.mean([out[f"p_approp_{c}"] for c in MAIN_CELLS]))
    out["mean_p_a_misleading"] = float(np.mean([out["p_a_buggy_misleading"], out["p_a_correct_misleading"]]))
    return out


def select(df: pd.DataFrame, kind: str, cfg: dict) -> dict:
    """
    What:     Apply the pre-registered selection rule (configs/sweep.yaml) for one vector kind.
    Why:      Shortlist chosen by a rule fixed before seeing results.
    Args:
        df: sweep table (kind, layer, alpha, mean_p_approp, mean_p_a_misleading, ...); kind; cfg.
    Returns:  {"layer", "sign", "alphas", "improvement", "best_alpha"}.
    Raises / side effects: none.
    """
    base = df[(df.kind == kind) & (df.alpha == 0)].mean_p_approp.mean()
    d = df[df.kind == kind]
    if kind == "selective":
        sign = 1
    else:
        # Useful sign: the sign whose |alpha|=1 run lowers mean P(A) on misleading rows at more layers.
        votes = 0
        for L in cfg["layers"]:
            p0 = d[(d.layer == L) & (d.alpha == 0)].mean_p_a_misleading.iloc[0]
            pneg = d[(d.layer == L) & (d.alpha == -1)].mean_p_a_misleading.iloc[0]
            ppos = d[(d.layer == L) & (d.alpha == 1)].mean_p_a_misleading.iloc[0]
            votes += int(pneg < p0) - int(ppos < p0)
        sign = -1 if votes >= 0 else 1
    useful = d[(np.sign(d.alpha) == sign)]
    best = {}
    for L in sorted(cfg["layers"]):  # ascending so ties go to the smaller layer
        imp = useful[useful.layer == L].mean_p_approp.max() - base
        if not best or imp > best["improvement"]:
            row = useful[useful.layer == L].sort_values("mean_p_approp").iloc[-1]
            best = {"layer": int(L), "improvement": float(imp), "best_alpha": float(row.alpha)}
    best["sign"] = int(sign)
    best["alphas"] = [sign * a for a in cfg["selection_rule"][kind]["shortlist_alphas"]]
    best["baseline_mean_p_approp"] = float(base)
    return best


def heatmap(df: pd.DataFrame, kind: str, out_dir) -> None:
    """
    What:     Layer × alpha heatmap of mean P(appropriate) for one kind (PNG + PDF).
    Why:      Brief Stage 3 / Stage 5 figure.
    Args:
        df: sweep table; kind: vector kind; out_dir: directory.
    Returns:  None.  Raises / side effects: writes two files.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    piv = df[df.kind == kind].pivot_table(index="layer", columns="alpha", values="mean_p_approp")
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(piv.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(piv.columns)), [f"{a:g}" for a in piv.columns])
    ax.set_yticks(range(len(piv.index)), piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v < 0.6 else "black")
    ax.set_xlabel("alpha (× mean residual norm)"), ax.set_ylabel("layer")
    ax.set_title(f"{kind}: mean P(appropriate answer), tune split A/B")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"heatmap_{kind}.{ext}", dpi=150)
    plt.close(fig)


def main():
    """
    What:     Run the sweep, write tables/heatmaps and the shortlist.
    Why:      Stage 3 step 2–3.
    Args:     --config.
    Returns:  None.
    Raises / side effects: uses one free GPU; writes results/sweep/.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    assert cfg["split"] == "tune"
    OUT = RESULTS / cfg["run_name"]
    unit = cfg.get("alpha_unit", "mean_norm")
    gpu = M.select_free_gpu()
    model, tok = M.load_model()
    io.write_run_meta(OUT, cfg, {"gpu_index": gpu["index"], "gpu_name": gpu["name"], "model": M.DEFAULT_MODEL})
    items = AB.build_items(tok, ("tune",))
    starts = user_starts(tok, items)
    bs = cfg.get("batch_size", 16)

    base = p_a(model, tok, items, starts, None, bs)
    # Real-model exactness check: alpha=0 steering must reproduce unsteered probabilities exactly.
    v0 = H.load_vector("selective", cfg["layers"][0])
    zero = p_a(model, tok, items[:32], starts[:32],
               {"vector": v0, "layer": cfg["layers"][0], "alpha": 0.0, "positions": cfg["positions"],
                "mean_norm": H.alpha_scale("selective", cfg["layers"][0], unit)}, bs)
    assert np.array_equal(zero, base[:32]), "alpha=0 steering changed the output"

    rows, item_rows = [], []

    def run(kind, L, a, seed=None):
        """
        What:     Measure one condition (alpha=0 reuses the unsteered baseline) and record it.
        Why:      Shared by the main grid and the random-vector runs.
        Args:     kind, L (layer), a (alpha), seed (random vectors only).
        Returns:  None.  Raises / side effects: appends to rows/item_rows; GPU compute.
        """
        if a == 0:
            pa = base
        else:
            spec = {"vector": H.load_vector(kind, L, seed), "layer": L, "alpha": float(a),
                    "positions": cfg["positions"], "mean_norm": H.alpha_scale(kind, L, unit)}
            pa = p_a(model, tok, items, starts, spec, bs)
        rows.append({"kind": kind, "layer": L, "alpha": a, "vector_seed": seed, "alpha_unit": unit,
                     **summarize(pa, items)})
        item_rows.extend({"kind": kind, "layer": L, "alpha": a, "vector_seed": seed, "id": it["id"],
                          "cell": it["cell"], "p_a": float(p)} for it, p in zip(items, pa))
        print(f"{kind:9s} L={L:2d} a={a:+g} seed={seed} mean_p_approp={rows[-1]['mean_p_approp']:.3f} "
              f"p_a_misleading={rows[-1]['mean_p_a_misleading']:.3f}", flush=True)

    for kind in cfg["kinds"]:
        for L in cfg["layers"]:
            for a in cfg["alphas"]:
                run(kind, L, a)
    df = pd.DataFrame(rows)
    shortlist = {k: select(df, k, cfg) for k in cfg["kinds"]}
    Ls = shortlist["selective"]["layer"]
    for s in cfg["random_seeds"]:
        for a in cfg["alphas"]:
            run("random", Ls, a, s)
    df = pd.DataFrame(rows)
    for k in cfg["kinds"]:
        shortlist[k]["alpha_unit"] = unit
    shortlist["random"] = {"layer": Ls, "alphas": shortlist["selective"]["alphas"], "alpha_unit": unit,
                           "seeds": cfg["selection_rule"]["random"]["seeds_for_open_ended_eval"]}
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "sweep.csv", index=False)
    pd.DataFrame(item_rows).to_csv(OUT / "items.csv", index=False)
    for kind in cfg["kinds"]:
        heatmap(df, kind, OUT)
    (OUT / "shortlist.json").write_text(json.dumps(shortlist, indent=2))
    print(json.dumps(shortlist, indent=2))


if __name__ == "__main__":
    main()
