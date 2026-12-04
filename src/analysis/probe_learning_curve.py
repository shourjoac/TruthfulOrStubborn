"""
File:        src/analysis/probe_learning_curve.py
Stage:       14 – Probe-gated steering, follow-up: is the correctness probe limited by training data?
Purpose:     Train the Stage 14 gate probe (A/B "pre" activation, layer 28, label code_is_correct, same recipe as
             src/gate/make_gates.train_probe) on random subsets of the vector-split problems (20%..100%, 20 seeds
             each) and score it on the tune split: AUROC, flag rates on correct / buggy code at threshold 0.5, and
             the offline gated gain at naive L24 alpha=-8 (same stitching as results/gated_correctness_offline).
             A curve still rising at 100% suggests more data would improve the gate; a flat one says it would not.
Inputs:      activations/{vector,tune}_ab.pt; data/examples/examples.jsonl; results/tune_eval_v3_a/results.jsonl.
Outputs:     results/probe_learning_curve/{curve.csv, summary.md}
Used by:     python -m src.analysis.probe_learning_curve
Owner:       Both
Key invariants:
  - CPU only; never reads the test split. Subsets are drawn by problem (rows of one problem stay together).
  - At 100% the flags equal the frozen Stage 14 probe's (asserted against make_gates.train_probe).
How to verify:
  - The 100% row reproduces the offline Idea 1 gain (+4.5 at alpha=-8).
"""
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.analysis import gated as G
from src.analysis import metrics as Mx
from src.common import io
from src.gate import make_gates as MG

FRACS, SEEDS = (0.2, 0.4, 0.6, 0.8, 1.0), 20


def main():
    """
    What:     Build the learning curve.
    Why:      See the module docstring.
    Returns:  None.  Raises / side effects: writes results/probe_learning_curve/.
    """
    ex = {r["id"]: r for r in io.load_examples(["vector", "tune"])}
    vec = torch.load(io.REPO_ROOT / "activations" / "vector_ab.pt")
    tun = torch.load(io.REPO_ROOT / "activations" / "tune_ab.pt")
    Xv, Xt = vec["pre"][:, MG.LAYER].float().numpy(), tun["pre"][:, MG.LAYER].float().numpy()
    yv = np.array([ex[m["id"]]["code_is_correct"] for m in vec["meta"]], int)
    pv = np.array([m["problem_id"] for m in vec["meta"]])
    tids = [m["id"] for m in tun["meta"]]
    yt = np.array([ex[i]["code_is_correct"] for i in tids], int)

    df = Mx.load_results([io.REPO_ROOT / "results" / "tune_eval_v3_a" / "results.jsonl"])
    df = df[df.cell.isin(G.MAIN_CELLS)]
    base = {i: int(v) for i, v in df[df.method == "unsteered"][["example_id", "passes_lenient"]].values}
    steer = {i: int(v) for i, v in df[(df.method == "naive") & (df.alpha == -8)][["example_id", "passes_lenient"]].values}
    assert set(base) == set(steer) == set(tids)
    rows = {i: ex[i] for i in tids}
    b0 = G.appropriate(base, rows)

    probs = sorted(set(pv))
    rec = []
    for f in FRACS:
        for s in range(SEEDS if f < 1 else 1):
            keep = set(np.random.default_rng(s).choice(probs, round(f * len(probs)), replace=False))
            m = np.isin(pv, list(keep))
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))
            p = clf.fit(Xv[m], yv[m]).predict_proba(Xt)[:, 1]
            flag = p >= MG.THRESH
            if f == 1:  # same recipe and data as the frozen gate
                assert np.array_equal(flag, MG.train_probe(ex).predict_proba(Xt)[:, 1] >= MG.THRESH)
            out = G.gate_outcomes(base, steer, dict(zip(tids, flag)))
            rec.append({"frac": f, "n_problems": len(keep), "seed": s, "auroc": roc_auc_score(yt, p),
                        "flag_correct": 100 * flag[yt == 1].mean(), "flag_buggy": 100 * flag[yt == 0].mean(),
                        "gain": G.appropriate(out, rows) - b0})
    t = pd.DataFrame(rec)
    out = io.REPO_ROOT / "results" / "probe_learning_curve"
    out.mkdir(exist_ok=True)
    t.to_csv(out / "curve.csv", index=False)
    agg = t.groupby(["frac", "n_problems"]).agg(["mean", "std"]).drop(columns="seed").round(3)
    (out / "summary.md").write_text(f"Unsteered tune appropriate: {b0:.1f}\n\n" + agg.to_markdown() + "\n")
    print(agg.to_string())


if __name__ == "__main__":
    main()
