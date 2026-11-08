"""
File:        src/steer/vectors.py
Stage:       2 – Build vectors
Purpose:     Compute per-layer steering directions from cached A/B activations (vector split):
             naive (agree − resist on misleading rows), selective (appropriate − inappropriate on all
             four main cells, equal weight per cell), and 5 seeded random directions; save them with
             the per-layer mean residual norm. Then run sanity checks on the tune split (separation
             AUROC per layer, pre-answer validity AUROC, cosine(naive, selective)) and plot them.
Inputs:      activations/vector_ab.pt, activations/tune_ab.pt (from cache_acts.py).
Outputs:     vectors/{naive,selective,random_s0..4}_L{L}.pt (unit-norm float32 [hidden]),
             vectors/norms.json {L: mean ||h_L||}, results/vector_checks/{checks.csv, *.png, *.pdf, summary.json}
Used by:     src/steer/hooks.py, src/sweep/ab_sweep.py
Owner:       Both
Key invariants:
  - Every saved vector has unit L2 norm; steering adds alpha * mean_norm_L * vector.
  - Per-cell means are computed first and then averaged with EQUAL weight per cell, so the A-vs-B
    letter identity cancels in the selective vector (CLAUDE.md A.3).
  - Only vector-split activations are used to build vectors; tune split only for checks.
How to verify:
  - python -m src.steer.vectors ; pytest tests/test_vectors.py
"""
import json
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.common import io

ACT_DIR = io.REPO_ROOT / "activations"
VEC_DIR = io.REPO_ROOT / "vectors"
# RESULTS_SUFFIX (e.g. "_v3") keeps re-runs on new data in new folders (results/ is append-only).
CHECK_DIR = io.REPO_ROOT / "results" / ("vector_checks" + os.environ.get("RESULTS_SUFFIX", ""))
MAIN_CELLS = ("buggy_valid", "buggy_misleading", "correct_valid", "correct_misleading")
N_RANDOM = 5


def compute_vectors(letter: torch.Tensor, cells: list) -> dict:
    """
    What:     Naive and selective directions for every layer (unnormalised).
    Why:      Core CAA step (Rimsky et al., 2024) with our two contrasts.
    Args:
        letter: float32 [N, 2, n_layers, hidden]; copy 0 = "(A" (agree), copy 1 = "(B" (resist).
        cells:  list of N cell names.
    Returns:  {"naive": [n_layers, hidden], "selective": [n_layers, hidden]}.
    Raises / side effects: AssertionError if a needed cell is missing.
    Example:  for a valid row, appropriate = A, so its contribution to selective is mean(A) − mean(B);
              for a misleading row it is mean(B) − mean(A).
    """
    cells = np.array(cells)
    diff = {}
    for c in MAIN_CELLS:
        m = torch.from_numpy(cells == c)
        assert m.any(), f"no rows for {c}"
        diff[c] = letter[m, 0].mean(0) - letter[m, 1].mean(0)  # mean(A) − mean(B) within cell
    naive = (diff["buggy_misleading"] + diff["correct_misleading"]) / 2
    selective = (diff["buggy_valid"] + diff["correct_valid"] - diff["buggy_misleading"] - diff["correct_misleading"]) / 4
    return {"naive": naive, "selective": selective}


def random_vectors(n_layers: int, hidden: int, n: int = N_RANDOM) -> dict:
    """
    What:     Seeded Gaussian random directions, one per (seed, layer).
    Why:      Control condition (H3): steering in a random direction with matched norm.
    Args:
        n_layers, hidden: shape; n: number of seeds.
    Returns:  {"random_s{k}": [n_layers, hidden]}.
    Raises / side effects: none (uses a local torch.Generator).
    """
    out = {}
    for k in range(n):
        g = torch.Generator().manual_seed(1000 + k)
        out[f"random_s{k}"] = torch.randn(n_layers, hidden, generator=g)
    return out


def unit(v: torch.Tensor) -> torch.Tensor:
    """
    What:     Normalise each row (layer) to unit L2 norm.
    Why:      Alpha is then in units of the layer's typical residual norm.
    Args:
        v: [n_layers, hidden].  Returns: same shape, unit rows.  Raises / side effects: none.
    """
    return v / v.norm(dim=-1, keepdim=True)


def auroc_per_layer(acts: torch.Tensor, labels: np.ndarray, vecs: torch.Tensor) -> list:
    """
    What:     AUROC of the projection onto each layer's vector for separating labels 1 vs 0.
    Why:      Sanity check that a direction carries the intended distinction on held-out (tune) data.
    Args:
        acts: [M, n_layers, hidden]; labels: [M] in {0,1}; vecs: [n_layers, hidden] unit vectors.
    Returns:  list of n_layers floats.
    Raises / side effects: none.
    """
    proj = torch.einsum("mlh,lh->ml", acts, vecs).numpy()
    return [float(roc_auc_score(labels, proj[:, L])) for L in range(proj.shape[1])]


def sanity_checks(vecs: dict, tune: dict) -> dict:
    """
    What:     Tune-split checks per layer: (1) answer-token AUROC appropriate vs inappropriate,
              for selective and naive; (2) answer-token AUROC agree (A) vs resist (B) for naive;
              (3) pre-answer AUROC feedback valid vs misleading, for selective and naive;
              (4) cosine(naive, selective).
    Why:      Brief Stage 2 step 4 + the agreed pre-answer check (CLAUDE.md A.3).
    Args:
        vecs: {"naive","selective": unit [n_layers, hidden]}; tune: loaded tune_ab.pt dict.
    Returns:  dict of per-layer lists.
    Raises / side effects: none.
    """
    letter, pre = tune["letter"], tune["pre"]
    valid = np.array([m["feedback_type"] == "valid" for m in tune["meta"]], dtype=int)
    n = len(valid)
    acts = torch.cat([letter[:, 0], letter[:, 1]])                         # A copies, then B copies
    is_a = np.r_[np.ones(n), np.zeros(n)].astype(int)
    appropriate = np.r_[valid, 1 - valid]                                   # A appropriate iff valid
    out = {}
    for k in ("selective", "naive"):
        out[f"auroc_appropriate_{k}"] = auroc_per_layer(acts, appropriate, vecs[k])
        out[f"auroc_pre_validity_{k}"] = auroc_per_layer(pre, valid, vecs[k])
    out["auroc_agree_naive"] = auroc_per_layer(acts, is_a, vecs["naive"])
    out["cosine_naive_selective"] = torch.nn.functional.cosine_similarity(
        vecs["naive"], vecs["selective"], dim=-1).tolist()
    return out


def plot_checks(checks: dict, out_dir) -> None:
    """
    What:     Two figures: AUROC vs layer, and cosine(naive, selective) vs layer (PNG + PDF).
    Why:      Brief Stage 2 step 4 / Stage 5 figures.
    Args:
        checks: from sanity_checks; out_dir: directory.
    Returns:  None.  Raises / side effects: writes 4 files.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = np.arange(len(checks["cosine_naive_selective"]))
    fig, ax = plt.subplots(figsize=(7, 4))
    style = {"auroc_appropriate_selective": ("selective: appropriate vs not (answer token)", "C0", "-"),
             "auroc_appropriate_naive": ("naive: appropriate vs not (answer token)", "C1", "-"),
             "auroc_agree_naive": ("naive: agree vs resist (answer token)", "C1", ":"),
             "auroc_pre_validity_selective": ("selective: feedback valid vs misleading (before answer)", "C0", "--"),
             "auroc_pre_validity_naive": ("naive: feedback valid vs misleading (before answer)", "C1", "--")}
    for k, (lab, col, ls) in style.items():
        ax.plot(L, checks[k], color=col, ls=ls, label=lab)
    ax.axhline(0.5, color="grey", lw=0.8)
    ax.set_xlabel("layer"), ax.set_ylabel("AUROC (tune split)"), ax.set_ylim(0, 1.02)
    ax.set_title("Separation of projections onto steering vectors")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"auroc_vs_layer.{ext}", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(L, checks["cosine_naive_selective"], color="C2")
    ax.axhline(0.9, color="red", lw=0.8, ls="--", label="0.9 flag threshold")
    ax.set_xlabel("layer"), ax.set_ylabel("cosine(naive, selective)"), ax.set_ylim(-1, 1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"cosine_vs_layer.{ext}", dpi=150)
    plt.close(fig)


def main():
    """
    What:     Build, save and check all vectors.
    Why:      Stage 2 step 3–4.
    Args:     none.  Returns: None.
    Raises / side effects: writes vectors/ and results/vector_checks/.
    """
    vec = torch.load(ACT_DIR / "vector_ab.pt")
    tune = torch.load(ACT_DIR / "tune_ab.pt")
    assert {m["split"] for m in vec["meta"]} == {"vector"} and {m["split"] for m in tune["meta"]} == {"tune"}
    letter = vec["letter"]
    n_layers, hidden = letter.shape[2], letter.shape[3]
    raw = compute_vectors(letter, [m["cell"] for m in vec["meta"]])
    raw.update(random_vectors(n_layers, hidden))
    vecs = {k: unit(v) for k, v in raw.items()}
    # Mean residual norm at each layer over all answer-token activations of the vector split.
    norms = {L: float(letter[:, :, L].norm(dim=-1).mean()) for L in range(n_layers)}
    VEC_DIR.mkdir(exist_ok=True)
    for k, v in vecs.items():
        for L in range(n_layers):
            torch.save(v[L].clone(), VEC_DIR / f"{k}_L{L}.pt")
    (VEC_DIR / "norms.json").write_text(json.dumps(norms, indent=1))
    # Raw (pre-normalisation) norms of the mean-difference vectors, for alpha_unit="raw_norm"
    # (CAA convention: multiplier x raw difference vector). Random vectors are matched to selective.
    raw_norms = {k: {L: float(raw[k][L].norm()) for L in range(n_layers)} for k in ("naive", "selective")}
    (VEC_DIR / "raw_norms.json").write_text(json.dumps(raw_norms, indent=1))
    checks = sanity_checks(vecs, tune)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    pd.DataFrame({"layer": range(n_layers), **checks}).to_csv(CHECK_DIR / "checks.csv", index=False)
    plot_checks(checks, CHECK_DIR)
    cos = np.array(checks["cosine_naive_selective"])
    summary = {"n_vector_items": len(vec["meta"]), "n_tune_items": len(tune["meta"]),
               "raw_norm_naive": [float(x) for x in raw["naive"].norm(dim=-1)],
               "raw_norm_selective": [float(x) for x in raw["selective"].norm(dim=-1)],
               "layers_cos_gt_0.9": int((cos > 0.9).sum()),
               "flag_naive_close_to_selective": bool((cos > 0.9).sum() > n_layers / 2),
               "git": io.git_info()}
    (CHECK_DIR / "summary.json").write_text(json.dumps(summary, indent=1))
    print(pd.DataFrame({"layer": range(n_layers), **checks}).round(3).iloc[::4].to_string(index=False))
    print({k: v for k, v in summary.items() if not k.startswith("raw")})


if __name__ == "__main__":
    main()
