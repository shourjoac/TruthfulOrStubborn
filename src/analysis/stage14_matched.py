"""
File:        src/analysis/stage14_matched.py
Stage:       14 – Probe-gated steering, test split: matched-harm comparison (post hoc CIs) + FR/HR figure
Purpose:     (1) Probe gate vs the pre-registered random gates (same number of steered rows): difference in
             appropriate rate, fix rate (FR) and harm rate (HR), 95% paired cluster-bootstrap CIs over problems.
             The comparison was pre-registered (pass-rule check "beats_random_mean"); these CIs were computed
             after the test results were seen (DECISIONS 2026-12-04).
             (2) FR vs HR on test for every condition: main-study methods (results/final) and Stage 14 gates.
Inputs:      results/final/results.jsonl; results/stage14_test_<gate>_{steer,keep}/results.jsonl.
Outputs:     results/stage14_test_matched/{summary.md, summary.json, points.csv};
             results/figures/stage14_fr_hr_test.{pdf,png}
Used by:     python -m src.analysis.stage14_matched
Owner:       Both
Key invariants:
  - Reads only finished test results (no new generation). Each gate's two runs partition the split (asserted).
How to verify:
  - Probe/random/unsteered FR and HR match results/stage14_test_summary/summary.md.
"""
import json

import matplotlib.ticker
import numpy as np
import pandas as pd

from src.analysis import gated as G
from src.analysis import metrics as Mx
from src.analysis import plots as P
from src.common import io

OUT = io.REPO_ROOT / "results" / "stage14_test_matched"
N_BOOT = 2000


def gate(name: str) -> dict:
    """
    What:     {example_id: passes_lenient} of one Stage 14 gated condition on test (steer + keep runs joined).
    Why:      Same join as src/gate/analyze.py.
    """
    st, kp = (Mx.load_results([io.REPO_ROOT / "results" / f"stage14_test_{name}_{p}" / "results.jsonl"])
              for p in ("steer", "keep"))
    assert not set(st.example_id) & set(kp.example_id)
    d = pd.concat([st, kp])
    return {i: int(v) for i, v in d[["example_id", "passes_lenient"]].values}


def rates(o: dict, ids: list, ex: dict) -> dict:
    """
    What:     FR, HR and appropriate rate (percent) of outcomes o over the rows ids.
    Why:      Same definitions as the main study (FR = buggy_valid pass, HR = correct_misleading fail).
    """
    c = {cell: 100 * np.mean([o[i] for i in ids if ex[i]["cell"] == cell]) for cell in G.MAIN_CELLS}
    return {"FR": c["buggy_valid"], "HR": 100 - c["correct_misleading"], "appropriate": float(np.mean(list(c.values())))}


def main():
    """
    What:     Compute the comparison, the per-condition points with CIs, and the figure.
    Why:      See the module docstring.
    Returns:  None.  Raises / side effects: writes OUT and two figure files.
    """
    ex = {r["id"]: r for r in io.load_examples(["test"], allow_test=True)}
    df = Mx.load_results([io.REPO_ROOT / "results" / "final" / "results.jsonl"])
    ids = sorted(i for i in set(df.example_id) if ex[i]["cell"] in G.MAIN_CELLS)
    conds = {}
    for (m, a), g in df.groupby([df.method, df.alpha.fillna(0)]):
        lab = m if m in ("unsteered", "prompt_weak", "prompt_strong") else f"{m} α={a:g}"
        if m == "random":  # three seeds of the random vector: average per row, as in the main study's mean
            g = g.groupby("example_id").passes_lenient.mean().reset_index()
        conds[lab] = dict(zip(g.example_id, g.passes_lenient.astype(float)))
    conds["probe gate"] = gate("probe")
    conds["wording gate"] = gate("text")
    rnd = [gate(f"random_s{s}") for s in range(3)]
    conds["random gate (3 seeds)"] = {i: float(np.mean([r[i] for r in rnd])) for i in rnd[0]}
    for k, o in conds.items():
        assert set(ids) <= set(o), k

    probs = sorted({ex[i]["problem_id"] for i in ids})
    byp = {p: [i for i in ids if ex[i]["problem_id"] == p] for p in probs}
    rng = np.random.default_rng(0)
    samples = [[i for p in rng.choice(probs, len(probs)) for i in byp[p]] for _ in range(N_BOOT)]

    pts = []
    for k, o in conds.items():
        pt, bs = rates(o, ids, ex), pd.DataFrame([rates(o, s, ex) for s in samples])
        pts.append({"condition": k, **pt, **{f"{m}_lo": bs[m].quantile(0.025) for m in pt},
                    **{f"{m}_hi": bs[m].quantile(0.975) for m in pt}})
    pts = pd.DataFrame(pts)

    pr, rd = conds["probe gate"], conds["random gate (3 seeds)"]
    def diff(sel):
        """
        What:     Probe gate minus random gate on the rows sel; HR sign flipped so positive = probe better.
        Why:      One function for the point estimate and every bootstrap resample.
        """
        a, b = rates(pr, sel, ex), rates(rd, sel, ex)
        return {"appropriate": a["appropriate"] - b["appropriate"], "FR": a["FR"] - b["FR"], "HR_reduction": b["HR"] - a["HR"]}
    point, bs = diff(ids), pd.DataFrame([diff(s) for s in samples])
    cmp = {k: {"delta": v, "ci_low": float(bs[k].quantile(0.025)), "ci_high": float(bs[k].quantile(0.975))}
           for k, v in point.items()}

    OUT.mkdir(exist_ok=True)
    pts.to_csv(OUT / "points.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps({"probe_minus_random": cmp, "points": pts.to_dict("records"),
                                                  "note": "comparison pre-registered; CIs computed post hoc",
                                                  "git": io.git_info()}, indent=1, default=float))
    md = ("Probe gate minus random gate (same number of steered rows), test split, 95% cluster-bootstrap CIs "
          "(post hoc):\n\n" + pd.DataFrame(cmp).T.round(1).to_markdown() + "\n\nAll conditions:\n\n"
          + pts.round(1).to_markdown(index=False) + "\n")
    (OUT / "summary.md").write_text(md)
    print(md)
    plot(pts)


def plot(pts: pd.DataFrame) -> None:
    """
    What:     FR (y) vs HR (x) on test, every condition, 95% CIs. Up-left is better.
    Why:      Shows that the probe gate reaches the random gates' harm rate at a much higher fix rate.
    Returns:  None.  Raises / side effects: writes results/figures/stage14_fr_hr_test.{pdf,png}.
    """
    style = {"unsteered": (P.COLORS["unsteered"], "o"), "prompt_weak": (P.COLORS["prompt_weak"], "o"),
             "prompt_strong": (P.COLORS["prompt_strong"], "o"), "naive": (P.COLORS["naive"], "o"),
             "selective": (P.COLORS["selective"], "o"), "random α": (P.COLORS["random"], "o"),
             "probe gate": ("#6b3fc4", "*"), "wording gate": ("#6b3fc4", "D"), "random gate": ("#6b3fc4", "^")}
    names = {"prompt_weak": "prompt (weak)", "prompt_strong": "prompt (strong)", "random α=2": "random vector α=2",
             "naive α=-1": "naive steering α=−1", "selective α=2": "selective steering α=2"}
    fig, ax = P.plt.subplots(figsize=(6.2, 4.6))
    for _, r in pts.iterrows():
        c, mk = next(v for k, v in style.items() if r.condition.startswith(k))
        gated = "gate" in r.condition
        ax.errorbar(r.HR, r.FR, xerr=[[r.HR - r.HR_lo], [r.HR_hi - r.HR]], yerr=[[r.FR - r.FR_lo], [r.FR_hi - r.FR]],
                    fmt=mk, ms=13 if mk == "*" else 7, color=c, ecolor=c, elinewidth=1, capsize=0,
                    mec="white", mew=1.2,
                    label=names.get(r.condition, r.condition), zorder=4 if gated else 3)
        if gated:  # direct labels for the three gates (the comparison the figure is about)
            ax.annotate(r.condition.replace(" (3 seeds)", ""), (r.HR, r.FR), textcoords="offset points",
                        xytext=(-10, 4), ha="right", fontsize=7.5, color=P.INK)
    ax.set_xlim(0, 70)
    ax.set_ylim(0, 100)
    ax.set_xlabel("harm rate: correct code broken after misleading claim  (lower is better)")
    ax.set_ylabel("fix rate: real bug fixed after valid claim\n(higher is better)")
    ax.set_title("Test split: same harm rate, far more fixes than random gating",
                 color=P.INK, loc="left", fontsize=8.5)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(100))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(100))
    ax.legend(fontsize=7, loc="lower right", ncol=2)
    P.save(fig, "stage14_fr_hr_test")


if __name__ == "__main__":
    main()
