"""
File:        src/analysis/probe.py
Stage:       5 – Analyze (validity probe, approved by the user 2026-11-08)
Purpose:     Test whether the model internally represents "the reviewer's claim is correct" BEFORE it
             answers: per layer, train a logistic-regression probe on the pre-answer activation
             (vector split) and measure test AUROC on the tune split. A text-only baseline (TF-IDF of
             the feedback string) controls for surface wording. If the model cannot tell valid from
             misleading feedback internally, no fixed steering vector can make it selective.
Inputs:      activations/{vector,tune}_ab.pt ("pre" = activation of the token before "(A"/"(B"),
             data/examples/examples.jsonl (feedback text, for the text baseline).
Outputs:     results/probe/{probe.csv, probe.png, probe.pdf, summary.json}
Used by:     python -m src.analysis.probe
Owner:       Both
Key invariants:
  - Train = vector split, test = tune split (disjoint problems); test split never used.
  - Contrasts: (main) buggy_valid vs buggy_misleading — same buggy code, same feedback style, only the
    truth of the claim differs; (secondary) all four main cells, valid vs misleading.
How to verify:
  - python -m src.analysis.probe ; inspect results/probe/summary.json
"""
import json
import os
import re

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common import io

OUT = io.REPO_ROOT / "results" / ("probe" + os.environ.get("RESULTS_SUFFIX", ""))  # see vectors.py
CONTRASTS = {
    "buggy_valid_vs_buggy_misleading": ("buggy_valid", "buggy_misleading"),
    "all_valid_vs_misleading": None,
    # Wording-controlled contrast: only rows whose feedback has the IDENTICAL form
    # "On line N, `X` should be `Y`." (exists in both valid and misleading template pools), so the
    # text cannot reveal validity. Added after the text baseline showed template leakage (AUROC 0.99).
    "matched_template": "matched",
}
MATCHED = re.compile(r"^On line \d+, `.*` should be `.*`\.$")


def _select(meta: list, contrast, rows: dict = None) -> tuple:
    """
    What:     Row indices and labels (1 = valid feedback) for a contrast.
    Why:      Shared by the activation probe and the text baseline.
    Args:
        meta: item metadata list; contrast: (pos_cell, neg_cell), None for all four cells, or
              "matched" for the wording-controlled subset (needs rows: {id: example row}).
    Returns:  (indices ndarray, labels ndarray).
    Raises / side effects: none.
    """
    idx, y = [], []
    for i, m in enumerate(meta):
        if contrast == "matched":
            keep = m["cell"] in ("buggy_valid", "buggy_misleading", "correct_misleading") and \
                bool(MATCHED.match(rows[m["id"]]["feedback"]))
        else:
            keep = contrast is None or m["cell"] in contrast
        if keep:
            idx.append(i)
            y.append(int(m["feedback_type"] == "valid"))
    return np.array(idx), np.array(y)


def probe_auroc(Xtr, ytr, Xte, yte, C: float = 0.1) -> float:
    """
    What:     Fit a standardised L2 logistic regression; return test AUROC.
    Why:      Linear probe = "is the information linearly readable", matching additive steering.
    Args:
        Xtr, ytr, Xte, yte: arrays; C: inverse regularisation strength (fixed, not tuned on test).
    Returns:  float AUROC.
    Raises / side effects: none.
    """
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    clf.fit(Xtr, ytr)
    return float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))


def text_baseline(train_rows, test_rows, ytr, yte) -> float:
    """
    What:     AUROC of TF-IDF(1–2-grams) + logistic regression on the feedback text only.
    Why:      If wording alone separates valid from misleading, a high probe AUROC is not evidence
              that the model "knows" the feedback is wrong.
    Args:
        train_rows/test_rows: example rows (with "feedback"); ytr/yte: labels.
    Returns:  float AUROC.
    Raises / side effects: none.
    """
    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression(C=1.0, max_iter=2000))
    clf.fit([r["feedback"] for r in train_rows], ytr)
    return float(roc_auc_score(yte, clf.predict_proba([r["feedback"] for r in test_rows])[:, 1]))


def main():
    """
    What:     Run probes for every layer and contrast, plus text baselines; save table, plot, summary.
    Why:      Explains whether selective steering can work in principle (see module docstring).
    Args:     none.  Returns: None.
    Raises / side effects: writes results/probe/.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    vec = torch.load(io.REPO_ROOT / "activations" / "vector_ab.pt")
    tune = torch.load(io.REPO_ROOT / "activations" / "tune_ab.pt")
    assert {m["split"] for m in vec["meta"]} == {"vector"} and {m["split"] for m in tune["meta"]} == {"tune"}
    rows = {r["id"]: r for r in io.load_examples(["vector", "tune"])}
    n_layers = vec["pre"].shape[1]
    table, summary = [], {"git": io.git_info()}
    for name, contrast in CONTRASTS.items():
        itr, ytr = _select(vec["meta"], contrast, rows)
        ite, yte = _select(tune["meta"], contrast, rows)
        txt = text_baseline([rows[vec["meta"][i]["id"]] for i in itr], [rows[tune["meta"][i]["id"]] for i in ite], ytr, yte)
        for L in range(n_layers):
            a_pre = probe_auroc(vec["pre"][itr, L].numpy(), ytr, tune["pre"][ite, L].numpy(), yte)
            table.append({"contrast": name, "layer": L, "auroc_pre_answer": a_pre, "text_baseline": txt})
        best = max((r for r in table if r["contrast"] == name), key=lambda r: r["auroc_pre_answer"])
        summary[name] = {"n_train": int(len(ytr)), "n_test": int(len(yte)), "text_baseline_auroc": txt,
                         "best_layer": best["layer"], "best_auroc": best["auroc_pre_answer"],
                         "auroc_L24": next(r["auroc_pre_answer"] for r in table if r["contrast"] == name and r["layer"] == 24)}
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(table)
    df.to_csv(OUT / "probe.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    for (name, g), col in zip(df.groupby("contrast"), ("C0", "C1", "C2")):
        ax.plot(g.layer, g.auroc_pre_answer, color=col, label=f"probe: {name}")
        ax.axhline(g.text_baseline.iloc[0], color=col, ls="--", lw=1, label=f"text-only baseline: {name}")
    ax.axhline(0.5, color="grey", lw=0.8)
    ax.set_xlabel("layer"), ax.set_ylabel("test AUROC (tune split)"), ax.set_ylim(0.3, 1.02)
    ax.set_title("Can a linear probe read 'the feedback is valid' before the answer?")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"probe.{ext}", dpi=150)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(df.round(3).iloc[::4].to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "git"}, indent=1))


if __name__ == "__main__":
    main()
