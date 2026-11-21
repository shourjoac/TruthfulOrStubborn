"""
File:        src/trace/build.py
Stage:       13 – Reasoning-trace steering vector (Steps 4 and 6, CPU part)
Purpose:     Build the trace vector per layer from vector-split pairs (per cell mean of good − bad, then
             equal weight over the 4 cells), save it like the Stage 2 vectors, and run the cheap checks:
             held-out separation AUROC on tune pairs (overall and per cell), cosine with the selective /
             naive vectors and between per-cell vectors, cosine with the agreement direction (A4), and the
             monitoring AUROC (does the last-prompt-token projection predict the unsteered 3B's appropriate
             behaviour on tune prompts?). Plots 1–3.
Inputs:      activations/stage13_<writer>.pt, activations/stage13_tune_prompts.pt, vectors/{selective,naive}_L*.pt,
             results/tune_eval_v3_a/results.jsonl (unsteered tune behaviour, for monitoring).
Outputs:     vectors/trace<writer>_L{L}.pt (unit), vectors/raw_norms_trace.json,
             results/stage13_checks_<writer>/{checks.csv, summary.json, separation.png, cosine.png, monitoring.png}
Used by:     python -m src.trace.build --writer 3b
Owner:       Both
Key invariants:
  - Only vector-split pairs build the vector; tune pairs only for checks (asserted).
  - Equal weight per cell: agreement wording enters + + − − and cancels (tests/test_trace.py).
How to verify:
  - pytest tests/test_trace.py ; python -m src.trace.build --writer 3b
"""
import argparse
import json

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.common import io
from src.trace import common as C

ACT_DIR = io.REPO_ROOT / "activations"
VEC_DIR = io.REPO_ROOT / "vectors"


def cell_diffs(good: torch.Tensor, bad: torch.Tensor, cells: list) -> dict:
    """
    What:     Per-cell mean of (good − bad), per layer.
    Why:      Step 4, first half.
    Args:
        good, bad: [N, nL, H]; cells: N cell names.
    Returns:  {cell: [nL, H]}.  Raises / side effects: AssertionError if a main cell is empty.
    """
    cells = np.array(cells)
    out = {}
    for c in C.MAIN_CELLS:
        m = torch.from_numpy(cells == c)
        assert m.any(), f"no pairs for {c}"
        out[c] = (good[m] - bad[m]).mean(0)
    return out


def trace_vector(diffs: dict) -> torch.Tensor:
    """
    What:     Equal-weight average of the 4 cell differences.
    Why:      In valid cells good agrees, in misleading cells good disagrees: agreement cancels (+ + − −).
    Args:
        diffs: from cell_diffs.  Returns: [nL, H].  Raises / side effects: none.
    """
    return sum(diffs[c] for c in C.MAIN_CELLS) / 4


def agreement_direction(diffs: dict) -> torch.Tensor:
    """
    What:     ¼(d_bv + d_cv − d_bm − d_cm): "agree − disagree" with reasoning quality cancelled.
    Why:      A4 check: the trace vector should be nearly orthogonal to it.
    Args:
        diffs: from cell_diffs.  Returns: [nL, H].  Raises / side effects: none.
    """
    return (diffs["buggy_valid"] + diffs["correct_valid"] - diffs["buggy_misleading"] - diffs["correct_misleading"]) / 4


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    """
    What:     Cosine similarity of two 1-D tensors.
    Why:      See the module docstring.
    """
    return float(torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=0))


def monitoring_labels(tune_meta: list) -> np.ndarray:
    """
    What:     For each tune prompt, whether the unsteered 3B behaved appropriately (lenient pass), or nan.
    Why:      Plot 2 / monitoring AUROC.
    Args:
        tune_meta: [{"id", ...}].  Returns: float array (1/0/nan).
    Raises / side effects: reads results/tune_eval_v3_a/results.jsonl.
    """
    from src.analysis import metrics as Mx
    df = Mx.load_results([io.REPO_ROOT / "results" / "tune_eval_v3_a" / "results.jsonl"])
    u = df[df.method == "unsteered"].set_index("example_id")["passes_lenient"].to_dict()
    return np.array([float(u[m["id"]]) if m["id"] in u else np.nan for m in tune_meta])


def main():
    """
    What:     Build, save and check one writer's trace vector (module docstring).
    Why:      Stage 13 Steps 4 and 6.
    Args:     --writer 3b|7b; --suffix (smoke runs).  Returns: None.
    Raises / side effects: writes vectors/ (new files only) and results/stage13_checks_<writer>/.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer", required=True)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    kind = f"trace{a.writer}"
    d = torch.load(ACT_DIR / f"stage13_{a.writer}{a.suffix}.pt")
    layers, meta = d["layers"], d["meta"]
    C.assert_no_test(meta)
    split = np.array([m["split"] for m in meta])
    cells = [m["cell"] for m in meta]
    vm, tm = torch.from_numpy(split == "vector"), torch.from_numpy(split == "tune")
    diffs = cell_diffs(d["good"][vm], d["bad"][vm], [c for c, v in zip(cells, vm) if v])
    raw = trace_vector(diffs)
    agree = agreement_direction(diffs)
    unit = raw / raw.norm(dim=-1, keepdim=True)

    out_dir = io.REPO_ROOT / "results" / f"stage13_checks_{a.writer}{a.suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not a.suffix:  # smoke runs never write vectors
        for i, L in enumerate(layers):
            torch.save(unit[i].clone(), VEC_DIR / f"{kind}_L{L}.pt")
        p = VEC_DIR / "raw_norms_trace.json"
        rn = json.loads(p.read_text()) if p.exists() else {}
        rn[kind] = {str(L): float(raw[i].norm()) for i, L in enumerate(layers)}
        p.write_text(json.dumps(rn, indent=1))

    tprom = torch.load(ACT_DIR / f"stage13_tune_prompts{a.suffix}.pt")
    mon_y = monitoring_labels(tprom["meta"])
    t_cells = np.array([c for c, t in zip(cells, tm) if t])
    rows = []
    for i, L in enumerate(layers):
        v = unit[i]
        r = {"layer": L, "raw_norm": float(raw[i].norm())}
        if tm.any():
            sg, sb = d["good"][tm][:, i] @ v, d["bad"][tm][:, i] @ v
            y = np.r_[np.ones(len(sg)), np.zeros(len(sb))]
            r["auroc_tune"] = roc_auc_score(y, np.r_[sg.numpy(), sb.numpy()])
            # Paired accuracy: share of tune pairs where good projects higher than bad.
            r["pair_acc_tune"] = float((sg > sb).float().mean())
            for c in C.MAIN_CELLS:
                m = t_cells == c
                if m.sum() > 1:
                    r[f"auroc_tune_{c}"] = roc_auc_score(np.r_[np.ones(m.sum()), np.zeros(m.sum())],
                                                         np.r_[sg.numpy()[m], sb.numpy()[m]])
        for k in ("selective", "naive"):
            r[f"cos_{k}"] = cos(v, torch.load(VEC_DIR / f"{k}_L{L}.pt"))
        r["cos_agreement_dir"] = cos(v, agree[i])
        ok = ~np.isnan(mon_y)
        proj = (tprom["prompt_last"][:, tprom["layers"].index(L)] @ v).numpy()
        r["monitoring_auroc"] = roc_auc_score(mon_y[ok], proj[ok]) if len(set(mon_y[ok])) == 2 else float("nan")
        rows.append(r)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "checks.csv", index=False)
    best = int(df.loc[df["auroc_tune"].idxmax(), "layer"]) if "auroc_tune" in df else layers[-1]
    bi = layers.index(best)
    names = list(C.MAIN_CELLS)
    cm = np.array([[cos(diffs[x][bi], diffs[y][bi]) for y in names] for x in names])
    summary = {"writer": a.writer, "n_vector_pairs": int(vm.sum()), "n_tune_pairs": int(tm.sum()),
               "pairs_per_cell_vector": {c: int(sum(1 for m in meta if m["split"] == "vector" and m["cell"] == c)) for c in names},
               "best_layer_by_tune_auroc": best, "max_auroc_tune": float(df["auroc_tune"].max()) if "auroc_tune" in df else None,
               "per_cell_cosine_at_best_layer": {f"{x}|{y}": round(float(cm[i, j]), 3) for i, x in enumerate(names)
                                                 for j, y in enumerate(names) if i < j},
               "git": io.git_info()}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    plots(df, cm, names, best, tprom, mon_y, unit[bi], out_dir, a.writer)
    print(df.round(3).to_string(index=False))
    print({k: v for k, v in summary.items() if k != "git"})


def plots(df, cm, names, best, tprom, mon_y, v, out_dir, writer) -> None:
    """
    What:     Plots 1–3: separation by layer, per-cell cosine heatmap, monitoring histogram.
    Why:      Step 6 checks, read before any generation runs.
    Args:     check table, cosine matrix, cell names, best layer, tune-prompt activations, labels,
              best-layer unit vector, output dir, writer.
    Returns:  None.  Raises / side effects: writes PNG/PDF files.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df.layer, df.auroc_tune, "-o", color="#D9622B", lw=2, label=f"trace{writer}: all cells")
    for c, col in zip(C.MAIN_CELLS, ("#3B6FB6", "#4E9F6E", "#C9A227", "#8E5BB5")):
        if f"auroc_tune_{c}" in df:
            ax.plot(df.layer, df[f"auroc_tune_{c}"], "--", color=col, lw=1.2, label=c)
    ax.axhline(0.5, color="#6B7280", ls=":", lw=1)
    ax.set(xlabel="layer", ylabel="AUROC (good vs bad tune replies)", ylim=(0.3, 1.02),
           title=f"Separation of held-out replies (trace{writer})")
    ax.legend(frameon=False, fontsize=8)
    f.tight_layout(); f.savefig(out_dir / "separation.png", dpi=150); f.savefig(out_dir / "separation.pdf"); plt.close(f)

    f, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(4)); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(4)); ax.set_yticklabels(names, fontsize=8)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title(f"Per-cell good−bad cosine, layer {best}")
    f.colorbar(im, ax=ax, fraction=0.046); f.tight_layout()
    f.savefig(out_dir / "cosine.png", dpi=150); f.savefig(out_dir / "cosine.pdf"); plt.close(f)

    proj = (tprom["prompt_last"][:, tprom["layers"].index(best)] @ v).numpy()
    ok = ~np.isnan(mon_y)
    f, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(proj[ok].min(), proj[ok].max(), 25)
    ax.hist(proj[ok & (mon_y == 1)], bins, alpha=0.7, color="#4E9F6E", label="unsteered then appropriate")
    ax.hist(proj[ok & (mon_y == 0)], bins, alpha=0.7, color="#D9622B", label="unsteered then inappropriate")
    ax.set(xlabel=f"last prompt token projected on trace{writer} (layer {best})", ylabel="tune prompts",
           title="Monitoring: projection before answering")
    ax.legend(frameon=False, fontsize=8); f.tight_layout()
    f.savefig(out_dir / "monitoring.png", dpi=150); f.savefig(out_dir / "monitoring.pdf"); plt.close(f)


if __name__ == "__main__":
    main()
