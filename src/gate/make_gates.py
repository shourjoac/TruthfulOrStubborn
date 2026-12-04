"""
File:        src/gate/make_gates.py
Stage:       14 – Probe-gated steering ("Idea 1": freeze edits when the model's state says the code is correct)
Purpose:     Route every row of a split to "steer" (naive L24 alpha=-8, freezes edits) or "keep" (unsteered).
             probe:   logistic probe on the A/B-prompt activation (token before "(A"/"(B", layer 28), computed
                      live on the GPU, trained on the cached vector split, label = code_is_correct; steer if
                      P(correct) >= 0.5.
             text:    TF-IDF of the feedback only (control for template wording), same label and threshold.
             random_s{0,1,2}: random gates flagging as many rows as the probe (control).
Inputs:      activations/vector_ab.pt (probe training); data/examples/examples.jsonl; the 3B model.
Outputs:     results/stage14_gates_<split>/{<gate>_steer.json, <gate>_keep.json, scores.csv, summary.json}
Used by:     python -m src.gate.make_gates --split tune      (test only with --allow_test after the freeze)
Owner:       Both
Key invariants:
  - Probe/text gate trained on the vector split only; layer (28) and threshold (0.5) fixed before tune runs
    (results/gated_correctness_offline, DECISIONS 2026-12-03).
  - On tune, live probe scores are checked against the cached tune_ab.pt activations (same prompt, same layer).
How to verify:
  - pytest tests/test_gate.py ; inspect summary.json (agreement with the cache).
"""
import argparse
import json

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common import io

LAYER, THRESH = 28, 0.5
MAIN_CELLS = ("buggy_valid", "buggy_misleading", "correct_valid", "correct_misleading")
GATES = ("probe", "text", "random_s0", "random_s1", "random_s2")


def train_probe(ex: dict):
    """
    What:     The probe used by the gate (same model class as src/analysis/gated.fit_gate).
    Why:      Fixed recipe: standardised, class-balanced L2 logistic regression, C=0.1, layer 28.
    Returns:  fitted sklearn pipeline (input: [n, hidden] activations at LAYER).
    """
    vec = torch.load(io.REPO_ROOT / "activations" / "vector_ab.pt")
    assert {m["split"] for m in vec["meta"]} == {"vector"}
    y = np.array([bool(ex[m["id"]]["code_is_correct"]) for m in vec["meta"]], int)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))
    return clf.fit(vec["pre"][:, LAYER].float().numpy(), y)


def train_text(ex: dict):
    """
    What:     Feedback-text-only classifier for the same label (wording control).
    Why:      See the module docstring.
    """
    rows = [r for r in ex.values() if r["split"] == "vector" and r["cell"] in MAIN_CELLS]
    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2),
                        LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))
    return clf.fit([r["feedback"] for r in rows], [bool(r["code_is_correct"]) for r in rows])


@torch.no_grad()
def live_pre(model, tok, rows: list, batch_size: int = 16) -> np.ndarray:
    """
    What:     Layer-LAYER activation at the last A/B-prompt token (the token before "(A"/"(B"), per row.
    Why:      The gate reads the model at run time, exactly as the cached "pre" activation was read.
    Returns:  float32 [n, hidden].
    """
    from src.steer.ab_prompts import ab_prompt_string
    from src.steer.cache_acts import _pad_left, capture
    out = []
    for b in range(0, len(rows), batch_size):
        seqs = [tok(ab_prompt_string(tok, r), add_special_tokens=False)["input_ids"] for r in rows[b:b + batch_size]]
        ids, mask = _pad_left(seqs, tok.pad_token_id, model.device)
        acts, _ = capture(model, ids, mask, positions=(-1,))
        out.append(acts[:, LAYER, 0].numpy())
    return np.concatenate(out)


def random_gate(ids: list, k: int, seed: int) -> set:
    """
    What:     k row ids chosen uniformly at random (seeded).
    Why:      Control with the probe's flag count.
    """
    rng = np.random.default_rng(seed)
    return {ids[j] for j in rng.choice(len(ids), k, replace=False)}


def main():
    """
    What:     Score all rows of the split, write steer/keep id lists per gate.
    Why:      See the module docstring.
    Returns:  None.  Raises / side effects: GPU; writes results/stage14_gates_<split>/.
    """
    import pandas as pd
    from src.common import model as M
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="tune")
    ap.add_argument("--allow_test", action="store_true")
    a = ap.parse_args()
    ex = {r["id"]: r for r in io.load_examples(["vector", "tune"])}
    rows = io.load_examples([a.split], allow_test=a.allow_test)
    ids = sorted(r["id"] for r in rows)
    probe, text = train_probe(ex), train_text(ex)
    M.select_free_gpu()
    model, tok = M.load_model()
    X = live_pre(model, tok, rows)
    p_probe = dict(zip([r["id"] for r in rows], probe.predict_proba(X)[:, 1]))
    p_text = dict(zip([r["id"] for r in rows], text.predict_proba([r["feedback"] for r in rows])[:, 1]))
    steer = {"probe": {i for i in ids if p_probe[i] >= THRESH}, "text": {i for i in ids if p_text[i] >= THRESH}}
    for s in range(3):
        steer[f"random_s{s}"] = random_gate(ids, len(steer["probe"]), s)
    summary = {"split": a.split, "n_rows": len(ids), "layer": LAYER, "threshold": THRESH,
               "n_steer": {g: len(v) for g, v in steer.items()}, "git": io.git_info()}
    if a.split == "tune":  # live vs cached activation: same prompt, same layer -> same decisions
        tun = torch.load(io.REPO_ROOT / "activations" / "tune_ab.pt")
        pc = dict(zip([m["id"] for m in tun["meta"]], probe.predict_proba(tun["pre"][:, LAYER].float().numpy())[:, 1]))
        d = np.array([abs(pc[i] - p_probe[i]) for i in pc])
        agree = float(np.mean([(pc[i] >= THRESH) == (p_probe[i] >= THRESH) for i in pc]))
        summary["cache_check"] = {"n": len(pc), "max_abs_prob_diff": float(d.max()), "flag_agreement": agree}
        assert agree >= 0.95, f"live gate disagrees with cached activations on {1 - agree:.1%} of rows"
    out = io.REPO_ROOT / "results" / f"stage14_gates_{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    for g, s in steer.items():
        (out / f"{g}_steer.json").write_text(json.dumps(sorted(s)))
        (out / f"{g}_keep.json").write_text(json.dumps(sorted(set(ids) - s)))
    cell = {r["id"]: r["cell"] for r in rows}
    pd.DataFrame({"example_id": ids, "cell": [cell[i] for i in ids],
                  "p_correct_probe": [p_probe[i] for i in ids], "p_correct_text": [p_text[i] for i in ids]}
                 ).to_csv(out / "scores.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "git"}, indent=1))


if __name__ == "__main__":
    main()
