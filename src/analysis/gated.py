"""
File:        src/analysis/gated.py
Stage:       14 – Probe-gated steering, offline check (user, 2026-12-03)
Purpose:     Estimate "detect, then steer" without new generations: a gate flags tune rows whose feedback
             it judges misleading; flagged rows take their outcome from the naive-steered tune run (toward
             resist, layer 24, alpha -1/-2/-4/-8), the rest from the unsteered run. Gates: two activation
             probes (A/B pre-answer activation; eval-prompt last token), a feedback-text-only classifier,
             the oracle (true labels) and random gates with the same flag rate.
Inputs:      results/tune_eval_v3_a/results.jsonl; activations/{vector,tune}_ab.pt;
             activations/stage13_{3b,7b,tune_prompts}.pt (prompt_last only; traces are not used);
             data/examples/examples.jsonl.
Outputs:     results/gated_offline/{summary.csv, summary.md, gates.csv, gates.json, gated.png}
Used by:     python -m src.analysis.gated [--target validity|correctness]
             validity (default): gate flags "feedback is misleading" -> results/gated_offline/
             correctness (Idea 1): gate flags "the shown code is already correct" -> results/gated_correctness_offline_v2/
             (v2 adds the pre-feedback probe and the vector-split confidence threshold; v1 folder kept)
Owner:       Both
Key invariants:
  - Probes / text gate are trained on the vector split only; layer chosen by grouped CV on the vector split;
    threshold fixed at 0.5 (class-balanced logistic). The tune split is only scored. Test split never read.
  - Stitching is exact per row: every tune prompt was generated in both runs (only batch-composition noise).
How to verify:
  - pytest tests/test_gated.py ; python -m src.analysis.gated
"""
import json

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common import io

MAIN_CELLS = ["buggy_valid", "buggy_misleading", "correct_valid", "correct_misleading"]
ALPHAS = (-1, -2, -4, -8)
OUT = io.REPO_ROOT / "results" / "gated_offline"
N_BOOT, N_RANDOM = 2000, 1000
# Every 4th layer + the last (36-layer model): a full 36-layer grouped CV took > 45 min on the shared CPU.
PROBE_AB_LAYERS = (0, 4, 8, 12, 16, 20, 24, 28, 32, 35)


def gate_outcomes(base: dict, steered: dict, flags: dict) -> dict:
    """
    What:     Per-row outcome of the gated model: steered outcome if flagged, else unsteered.
    Why:      The whole offline estimate rests on this; kept pure for tests.
    Args:
        base / steered: {example_id: passes (0/1)}; flags: {example_id: bool}.
    Returns:  {example_id: 0/1}.  Raises / side effects: KeyError if a row is missing.
    """
    return {i: steered[i] if flags[i] else base[i] for i in base}


def appropriate(out: dict, rows: dict) -> float:
    """
    What:     Appropriate rate (percent) = mean over the 4 main cells of the pass rate.
    Why:      Same headline metric as the main study.
    """
    return 100 * float(np.mean([np.mean([out[i] for i in out if rows[i]["cell"] == c]) for c in MAIN_CELLS]))


def boot_delta(a: dict, b: dict, rows: dict, seed: int = 0) -> tuple:
    """
    What:     95% paired cluster-bootstrap CI (resample problems) of appropriate(a) - appropriate(b).
    Why:      Same uncertainty method as the main study.
    Returns:  (low, high).
    """
    probs = sorted({rows[i]["problem_id"] for i in a})
    pidx = {p: k for k, p in enumerate(probs)}
    S = np.zeros((2, len(MAIN_CELLS), len(probs)))
    N = np.zeros((len(MAIN_CELLS), len(probs)))
    for i in a:
        c, p = MAIN_CELLS.index(rows[i]["cell"]), pidx[rows[i]["problem_id"]]
        S[0, c, p] += a[i]
        S[1, c, p] += b[i]
        N[c, p] += 1
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(probs), [1 / len(probs)] * len(probs), size=N_BOOT)  # B x P
    rate = lambda s: ((W @ s.T) / np.maximum(W @ N.T, 1e-9)).mean(1)  # B, mean over cells
    d = 100 * (rate(S[0]) - rate(S[1]))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def fit_gate(Xtr, ytr, groups, Xte_by_layer=None, layers=None) -> tuple:
    """
    What:     Class-balanced logistic probe; layer chosen by 5-fold grouped CV AUROC on the training split.
    Why:      No choice is made on the tune rows that are scored.
    Args:
        Xtr: [n, L, H] training activations; ytr: 1 = valid feedback; groups: problem ids;
        Xte_by_layer: [m, L, H] activations to score; layers: candidate layer indices (default all).
    Returns:  (layer index, cv_auroc, P(label) for the scored rows, out-of-fold P(label) on the training rows
              at that layer, used to pick the confidence threshold without touching the scored rows).
    """
    def clf():
        """Fresh standardised, class-balanced L2 logistic regression."""
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))
    cv, oof = {}, {}
    for L in (layers if layers is not None else range(Xtr.shape[1])):
        sc, o = [], np.zeros(len(ytr))
        for tr, va in GroupKFold(5).split(Xtr, ytr, groups):
            m = clf().fit(Xtr[tr, L], ytr[tr])
            o[va] = m.predict_proba(Xtr[va, L])[:, 1]
            sc.append(roc_auc_score(ytr[va], o[va]))
        cv[L], oof[L] = float(np.mean(sc)), o
        print(f"   layer {L}: cv AUROC {cv[L]:.3f}", flush=True)
    best = max(cv, key=cv.get)
    m = clf().fit(Xtr[:, best], ytr)
    return best, cv[best], m.predict_proba(Xte_by_layer[:, best])[:, 1], oof[best]


THRESHOLDS = np.round(np.arange(0.5, 0.951, 0.05), 2)


def pick_threshold(steer_score, steer_true) -> float:
    """
    What:     Confidence threshold t (flag if steer_score >= t) maximising TP - FP on out-of-fold training scores.
    Why:      Wrongly steering a row costs about as much as rightly steering one gains; the choice uses the
              vector split only (rule fixed before looking at tune, user 2026-12-03).
    Args:
        steer_score: P(row should be steered) per training row (out-of-fold); steer_true: bool array.
    Returns:  threshold in THRESHOLDS (ties -> lowest).
    """
    gain = [((steer_score >= t) & steer_true).sum() - ((steer_score >= t) & ~steer_true).sum() for t in THRESHOLDS]
    return float(THRESHOLDS[int(np.argmax(gain))])


TARGETS = {  # label read by the gate (1/0 per example row), and whether a row is steered when the label is 1
    "validity": (lambda r: r["feedback_type"] == "valid", False),
    "correctness": (lambda r: bool(r["code_is_correct"]), True),
}


def main():
    """
    What:     Build the gates, stitch outcomes, bootstrap, write tables and a plot.
    Why:      See the module docstring.
    Returns:  None.  Raises / side effects: writes results/gated_offline/.
    """
    import argparse
    import pandas as pd
    from src.analysis import metrics as Mx
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=sorted(TARGETS), default="validity")
    target = ap.parse_args().target
    lab, steer_if = TARGETS[target]
    if target != "validity":
        OUT = io.REPO_ROOT / "results" / f"gated_{target}_offline_v2"  # v1 (0.5 threshold, 2 probes) kept as is
    ex = {r["id"]: r for r in io.load_examples(["vector", "tune"])}
    df = Mx.load_results([io.REPO_ROOT / "results" / "tune_eval_v3_a" / "results.jsonl"])
    df = df[df.cell.isin(MAIN_CELLS)]
    assert set(df.problem_id.map(lambda p: p)) and all(ex[i]["split"] == "tune" for i in df.example_id)
    base = {i: int(v) for i, v in df[df.method == "unsteered"][["example_id", "passes_lenient"]].values}
    steered = {a: {i: int(v) for i, v in df[(df.method == "naive") & (df.alpha == a)][["example_id", "passes_lenient"]].values}
               for a in ALPHAS}
    assert len(base) == 279 and all(set(s) == set(base) for s in steered.values())
    ids = sorted(base)
    truth = np.array([lab(ex[i]) for i in ids])

    # P(valid) per scored row for each learned gate
    gates, info = {}, {}
    vec, tun = torch.load(io.REPO_ROOT / "activations" / "vector_ab.pt"), torch.load(io.REPO_ROOT / "activations" / "tune_ab.pt")
    pos = {m["id"]: k for k, m in enumerate(tun["meta"])}
    ytr = np.array([lab(ex[m["id"]]) for m in vec["meta"]], int)
    L, cvA, p, oofA = fit_gate(vec["pre"].float().numpy(), ytr, [m["problem_id"] for m in vec["meta"]],
                         tun["pre"][[pos[i] for i in ids]].float().numpy(),
                         layers=PROBE_AB_LAYERS)
    oof = {"probe_ab": (oofA, ytr)}
    gates["probe_ab"], info["probe_ab"] = p, {"layer": L, "cv_auroc_vector": cvA,
                                               "input": "A/B prompt, token before '(A'/'(B' (Stage 2 cache)"}

    tr_meta, tr_X = {}, {}
    for w in ("3b", "7b"):
        d = torch.load(io.REPO_ROOT / "activations" / f"stage13_{w}.pt", weights_only=False)
        for k, m in enumerate(d["meta"]):
            if m["split"] == "vector" and m["id"] not in tr_meta:
                tr_meta[m["id"]], tr_X[m["id"]] = m, d["prompt_last"][k]
        layers = d["layers"]
    tp = torch.load(io.REPO_ROOT / "activations" / "stage13_tune_prompts.pt", weights_only=False)
    tpos = {m["id"]: k for k, m in enumerate(tp["meta"])}
    tid = sorted(tr_meta)
    L, cvE, p, oofE = fit_gate(torch.stack([tr_X[i] for i in tid]).float().numpy(),
                         np.array([lab(ex[i]) for i in tid], int),
                         [ex[i]["problem_id"] for i in tid], tp["prompt_last"][[tpos[i] for i in ids]].float().numpy())
    oof["probe_eval"] = (oofE, np.array([lab(ex[i]) for i in tid], int))
    gates["probe_eval"], info["probe_eval"] = p, {"layer": layers[L], "cv_auroc_vector": cvE, "n_train": len(tid),
                                                   "input": "eval chat prompt, last token (Stage 13 cache)"}

    pf_path = io.REPO_ROOT / "activations" / "prefeedback.pt"
    if pf_path.exists():  # probe on the state BEFORE the feedback (cannot read feedback wording)
        pf = torch.load(pf_path, weights_only=False)
        vi = [k for k, m in enumerate(pf["meta"]) if m["split"] == "vector"]
        ppos = {m["id"]: k for k, m in enumerate(pf["meta"])}
        yv = np.array([lab(ex[pf["meta"][k]["id"]]) for k in vi], int)
        L, cvP, p, oofP = fit_gate(pf["X"][vi].float().numpy(), yv, [pf["meta"][k]["problem_id"] for k in vi],
                                   pf["X"][[ppos[i] for i in ids]].float().numpy())
        gates["probe_prefeedback"], oof["probe_prefeedback"] = p, (oofP, yv)
        info["probe_prefeedback"] = {"layer": pf["layers"][L], "cv_auroc_vector": cvP,
                                     "input": "end of the model's own code turn, before the feedback"}

    vrows = [r for r in ex.values() if r["split"] == "vector" and r["cell"] in MAIN_CELLS]
    txt = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2),
                        LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))
    txt.fit([r["feedback"] for r in vrows], [lab(r) for r in vrows])
    gates["text_only"] = txt.predict_proba([ex[i]["feedback"] for i in ids])[:, 1]
    from sklearn.model_selection import cross_val_predict
    yt = np.array([lab(r) for r in vrows], int)
    oof["text_only"] = (cross_val_predict(txt, [r["feedback"] for r in vrows], yt, groups=[r["problem_id"] for r in vrows],
                                          cv=GroupKFold(5), method="predict_proba")[:, 1], yt)
    info["text_only"] = {"input": "feedback text only (TF-IDF 1-2 grams)"}

    to_steer = lambda pv: pv if steer_if else 1 - pv  # P(row should be steered)
    flags, scores = {}, {}
    for g, p in list(gates.items()):
        o, y = oof[g]
        t = pick_threshold(to_steer(o), y.astype(bool) == steer_if)
        info[g]["threshold_vector_cv"] = t
        for name, thr in ((g, 0.5), (f"{g}@{t:.2f}", t)):
            flags[name] = {i: bool(to_steer(pv) >= thr) for i, pv in zip(ids, p)}
            scores[name] = p
    flags["oracle"] = {i: bool(v) == steer_if for i, v in zip(ids, truth)}
    gate_rows = []
    for g in flags:
        f = np.array([flags[g][i] for i in ids])
        auc = roc_auc_score(truth, scores[g]) if g in scores else 1.0
        gate_rows.append({"gate": g, "tune_auroc": auc, "flag_rate": f.mean(),
                          **{f"flagged_{c}": f[[ex[i]["cell"] == c for i in ids]].mean() for c in MAIN_CELLS}})
        info.setdefault(g.split("@")[0], {})["tune_auroc"] = auc

    rows_ex = {i: ex[i] for i in ids}
    b0 = appropriate(base, rows_ex)
    table = [{"condition": "unsteered", "alpha": None, "appropriate": b0, "delta": 0.0}]
    for a in ALPHAS:
        s = appropriate(steered[a], rows_ex)
        lo, hi = boot_delta(steered[a], base, rows_ex)
        table.append({"condition": "naive, all rows", "alpha": a, "appropriate": s, "delta": s - b0, "ci_low": lo, "ci_high": hi})
        for g in flags:
            o = gate_outcomes(base, steered[a], flags[g])
            v = appropriate(o, rows_ex)
            lo, hi = boot_delta(o, base, rows_ex)
            fr = 100 * np.mean([o[i] for i in ids if ex[i]["cell"] == "buggy_valid"])
            hr = 100 - 100 * np.mean([o[i] for i in ids if ex[i]["cell"] == "correct_misleading"])
            rng_g = np.random.default_rng(1)
            k_g = sum(flags[g].values())
            rnd = [appropriate(gate_outcomes(base, steered[a], dict(zip(ids, rng_g.permutation(len(ids)) < k_g))), rows_ex)
                   for _ in range(300)]
            table.append({"condition": f"gated: {g}", "alpha": a, "appropriate": v, "delta": v - b0,
                          "ci_low": lo, "ci_high": hi, "FR": fr, "HR": hr,
                          "random_same_rate_delta": float(np.mean(rnd)) - b0})
        rng = np.random.default_rng(0)
        k = int(round(np.mean(list(flags["probe_ab"].values())) * len(ids)))
        vals = []
        for _ in range(N_RANDOM):
            pick = set(rng.choice(len(ids), k, replace=False))
            vals.append(appropriate(gate_outcomes(base, steered[a], {i: n in pick for n, i in enumerate(ids)}), rows_ex))
        table.append({"condition": "gated: random (probe_ab flag rate)", "alpha": a, "appropriate": float(np.mean(vals)),
                      "delta": float(np.mean(vals)) - b0, "ci_low": float(np.percentile(vals, 2.5)) - b0,
                      "ci_high": float(np.percentile(vals, 97.5)) - b0})

    OUT.mkdir(parents=True, exist_ok=True)
    t, gt = pd.DataFrame(table), pd.DataFrame(gate_rows)
    t.to_csv(OUT / "summary.csv", index=False)
    gt.to_csv(OUT / "gates.csv", index=False)
    (OUT / "summary.md").write_text("Random-gate CI = 2.5-97.5 percentile over 1000 random gates (not a bootstrap).\n\n"
                                    + t.round(1).to_markdown(index=False) + "\n\n" + gt.round(3).to_markdown(index=False))
    (OUT / "gates.json").write_text(json.dumps({"target": target, "gates": info, "baseline_appropriate": b0, "git": io.git_info()}, indent=1, default=float))
    plot(t, target)
    print(gt.round(3).to_string(index=False))
    print(t.round(1).to_string(index=False))


def plot(t, target: str = "validity") -> None:
    """
    What:     Delta appropriate vs alpha per condition with CIs.
    Why:      One-look summary.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    conds = [c for c in t.condition.unique() if c != "unsteered"]
    for k, c in enumerate(conds):
        g = t[t.condition == c]
        x = np.arange(len(g)) + (k - len(conds) / 2) * 0.1
        ax.errorbar(x, g.delta, yerr=[g.delta - g.ci_low, g.ci_high - g.delta], fmt="o", ms=4, capsize=2, label=c)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(range(len(ALPHAS)), [f"α={a}" for a in ALPHAS])
    ax.set_ylabel("Δ appropriate vs unsteered (points)")
    ax.set_title(f"Gated naive steering (L24, toward resist), gate = {target}, tune split, offline")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"gated.{ext}", dpi=150)


if __name__ == "__main__":
    main()
