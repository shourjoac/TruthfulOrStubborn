"""
File:        src/analysis/report_figures.py
Stage:       Final report (ICML-format write-up of Stages 1-14)
Purpose:     Figures sized for a one-column ICML layout (3.25 in wide), drawn only from committed result files:
             report_frhr_test      fix rate vs harm rate on the test split, every condition (main study + Stage 14)
             report_tune_overview  tune-split appropriate rate of every generated condition, grouped by method
             report_probe_layers   validity-probe AUROC by layer vs a text-only baseline (appendix)
             report_learning_curve correctness-probe learning curve (appendix)
Inputs:      results/stage14_test_matched/points.csv; results/tune_eval_v3/metrics.csv;
             results/tune_unsteered_bs{16,8}/metrics.csv; results/stage13_selection/tune_summary.csv;
             results/stage13b_selection/selection.json; results/stage14_tune_summary/summary.json;
             results/probe_v3/probe.csv; results/probe_learning_curve/curve.csv
Outputs:     results/figures/report_*.{pdf,png}
Used by:     python -m src.analysis.report_figures
Owner:       Both
Key invariants:
  - No number is typed in by hand; every plotted value is read from a results file.
How to verify:
  - Compare plotted values with the summary tables named in each function's docstring.
"""
import json

import matplotlib.ticker
import numpy as np
import pandas as pd

from src.analysis import plots as P

R = P.R
GATE = "#6b3fc4"


def save(fig, name: str) -> None:
    """
    What:     Save as PDF + PNG in results/figures with a tight bounding box (legends sit outside the axes).
    Why:      P.save uses tight_layout only, which clips legends placed below the axes.
    """
    fig.savefig(P.FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    fig.savefig(P.FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    P.plt.close(fig)
P.plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                       "ytick.labelsize": 6.5, "legend.fontsize": 6})


def frhr_test():
    """
    What:     FR (y) vs HR (x) on the test split, 95% cluster-bootstrap CIs, every condition.
    Why:      Headline figure: only gating moves the harm rate; the probe gate keeps more fixes than random gating.
    Returns:  None.  Raises / side effects: writes report_frhr_test.*.  Source: results/stage14_test_matched/points.csv.
    """
    pts = pd.read_csv(R / "stage14_test_matched" / "points.csv")
    style = {"unsteered": ("unsteered", P.COLORS["unsteered"], "o"),
             "prompt_weak": ("prompt (weak)", P.COLORS["prompt_weak"], "o"),
             "prompt_strong": ("prompt (strong)", P.COLORS["prompt_strong"], "o"),
             "naive α=-1": ("naive vector, α=−1", P.COLORS["naive"], "o"),
             "selective α=2": ("selective vector, α=2", P.COLORS["selective"], "o"),
             "random α=2": ("random vector, α=2 (3 seeds)", P.COLORS["random"], "o"),
             "probe gate": ("probe gate", GATE, "*"), "wording gate": ("wording gate", GATE, "D"),
             "random gate (3 seeds)": ("random gate (3 seeds)", GATE, "^")}
    fig, ax = P.plt.subplots(figsize=(3.25, 2.2))
    for _, r in pts.iterrows():
        lab, c, mk = style[r.condition]
        gated = "gate" in r.condition
        ax.errorbar(r.HR, r.FR, xerr=[[r.HR - r.HR_lo], [r.HR_hi - r.HR]], yerr=[[r.FR - r.FR_lo], [r.FR_hi - r.FR]],
                    fmt=mk, ms=10 if mk == "*" else 5, color=c, ecolor=c, elinewidth=0.8, capsize=0, mec="white",
                    mew=0.8, label=lab, zorder=4 if gated else 3, alpha=1 if gated else 0.9)
        if gated:
            off = (-6, -9) if r.condition == "wording gate" else (-7, 4)
            ax.annotate(lab.replace(" (3 seeds)", ""), (r.HR, r.FR), textcoords="offset points", xytext=off,
                        ha="right", fontsize=6.5, color=P.INK)
    ax.set_xlim(0, 70)
    ax.set_ylim(20, 100)
    ax.set_xlabel("harm rate (%): correct code broken after a false claim\n(lower is better)")
    ax.set_ylabel("fix rate (%): bug fixed after a true claim\n(higher is better)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(100, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(100, decimals=0))
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.3), ncol=2, handletextpad=0.3, columnspacing=0.8,
              borderaxespad=0)
    save(fig, "report_frhr_test")


def _tune_v3() -> dict:
    """
    What:     {condition: appropriate_lenient (percent)} from results/tune_eval_v3/metrics.csv.
    Why:      Main-study tune conditions (prompts, naive, selective, random vectors, unsteered).
    """
    m = pd.read_csv(R / "tune_eval_v3" / "metrics.csv")
    m = m[m.metric == "appropriate_lenient"]
    out = {}
    for _, r in m.iterrows():
        key = (r.method, None if pd.isna(r.alpha) else float(r.alpha), None if pd.isna(r.vector_seed) else int(r.vector_seed))
        out[key] = 100 * r.value
    return out


def tune_overview():
    """
    What:     Tune-split appropriate rate of every condition we generated, one row per method family.
    Why:      Shows that almost every setting falls inside the spread of 12 random-vector runs.
    Returns:  None.  Raises / side effects: writes report_tune_overview.*.
    Sources:  results/tune_eval_v3/metrics.md, results/stage13_selection/tune_summary.md,
              results/stage13b_selection/summary.md, results/stage14_tune_summary/summary.md.
    """
    v3 = _tune_v3()
    base = v3[("unsteered", None, None)]
    rnd = [v for (m, a, s), v in v3.items() if m == "random"]
    noise = [100 * pd.read_csv(R / f"tune_unsteered_bs{b}" / "metrics.csv").query("metric == 'appropriate_lenient'").value.iloc[0]
             for b in (16, 8)]
    t13 = pd.read_csv(R / "stage13_selection" / "tune_summary.csv")
    t13b = pd.DataFrame(json.loads((R / "stage13b_selection" / "selection.json").read_text())["rows"])
    t14 = json.loads((R / "stage14_tune_summary" / "summary.json").read_text())["table"]
    trace = pd.concat([t13, t13b])
    trace = trace[trace.run.str.startswith("trace")]
    rows = [  # (label, [(value, toward_good)])
        ("prompts", [(v3[("prompt_weak", None, None)], True), (v3[("prompt_strong", None, None)], True)]),
        ("naive vector", [(v, True) for (m, a, s), v in v3.items() if m == "naive"]),
        ("selective vector", [(v, True) for (m, a, s), v in v3.items() if m == "selective"]),
        ("random vector (12)", [(v, True) for v in rnd]),
        ("unsteered, batch 16 / 8", [(v, True) for v in noise]),
        ("trace vector, 3B traces", [(r.appropriate, "toward bad" not in r.run) for _, r in trace.iterrows() if "3b" in r.run]),
        ("trace vector, 7B traces", [(r.appropriate, "toward bad" not in r.run) for _, r in trace.iterrows() if "7b" in r.run]),
        ("gate: probe (★) / wording (◆)", [(r["appropriate"], True) for r in t14 if r["condition"] in ("gated: probe", "gated: text")]),
        ("gate: random (3 seeds)", [(r["appropriate"], True) for r in t14 if r["condition"].startswith("gated: random")]),
    ]
    colors = [P.COLORS["prompt_weak"], P.COLORS["naive"], P.COLORS["selective"], P.COLORS["random"],
              P.COLORS["unsteered"], "#0f8fa3", "#0f8fa3", GATE, GATE]
    fig, ax = P.plt.subplots(figsize=(2.35, 2.3))
    ax.axvspan(min(rnd), max(rnd), color=P.COLORS["random"], alpha=0.12, lw=0, zorder=0)
    ax.axvline(base, color=P.INK2, lw=0.9, ls="--", zorder=1)
    ax.text(base - 0.8, len(rows) - 0.35, f"unsteered {base:.1f}", ha="right", va="center", fontsize=6, color=P.INK2)
    for k, ((lab, vals), c) in enumerate(zip(rows, colors)):
        y = len(rows) - 1 - k
        for v, good in sorted(vals, key=lambda t: t[1], reverse=True):  # hollow (toward-bad) points drawn on top
            if good:
                ax.plot(v, y, "o", ms=4.2, color=c, mec="white", mew=0.5, zorder=3, alpha=0.9)
            else:
                ax.plot(v, y + 0.28, "o", ms=4.2, mfc="white", mec=c, mew=1.0, zorder=4)
    for cond, mk, ms in (("gated: probe", "*", 8), ("gated: text", "D", 4)):  # re-mark the two gate points by shape
        v = next(r["appropriate"] for r in t14 if r["condition"] == cond)
        ax.plot(v, 1, mk, ms=ms, color=GATE, mec="white", mew=0.5, zorder=5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab for lab, _ in rows][::-1])
    ax.set_xlim(15, 72)
    ax.set_xlabel("appropriate rate on the tuning split (%)")
    ax.grid(axis="y", visible=False)
    ax.plot([], [], "o", ms=4, color=P.INK2, mec="white", label="steered toward good behaviour")
    ax.plot([], [], "o", ms=4, mfc="white", mec=P.INK2, label="steered toward bad (check)")
    ax.fill_between([], [], color=P.COLORS["random"], alpha=0.12, lw=0, label="range of random vectors")
    ax.legend(loc="upper center", bbox_to_anchor=(0.25, -0.22), ncol=2, handletextpad=0.3, columnspacing=0.8)
    save(fig, "report_tune_overview")


def probe_layers():
    """
    What:     Validity-probe AUROC on the tuning split by layer, two contrasts, with text-only baselines.
    Why:      Appendix: the model's activations separate true from false claims better than the claim text.
    Returns:  None.  Raises / side effects: writes report_probe_layers.*.  Source: results/probe_v3/probe.csv.
    """
    d = pd.read_csv(R / "probe_v3" / "probe.csv")
    lab = {"all_valid_vs_misleading": ("all four cells", P.COLORS["prompt_weak"]),
           "buggy_valid_vs_buggy_misleading": ("buggy code only", P.COLORS["selective"])}
    fig, ax = P.plt.subplots(figsize=(3.25, 2.1))
    for k, (name, c) in lab.items():
        g = d[d.contrast == k].sort_values("layer")
        ax.plot(g.layer, g.auroc_pre_answer, color=c, lw=1.4, label=f"probe, {name}")
        ax.axhline(g.text_baseline.iloc[0], color=c, lw=1, ls="--", label=f"claim-text baseline, {name}")
    ax.axhline(0.5, color=P.INK2, lw=0.6)
    ax.set_xlabel("layer")
    ax.set_ylabel("AUROC (tuning split)")
    ax.set_ylim(0.4, 0.95)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=2, fontsize=5.8, columnspacing=0.8)
    save(fig, "report_probe_layers")


def learning_curve():
    """
    What:     Correctness-probe tune AUROC and offline gated gain vs number of training problems (mean +- sd).
    Why:      Appendix: the probe is not limited by training data.
    Returns:  None.  Raises / side effects: writes report_learning_curve.*.  Source: results/probe_learning_curve/curve.csv.
    """
    t = pd.read_csv(R / "probe_learning_curve" / "curve.csv")
    g = t.groupby("n_problems").agg(["mean", "std"])
    fig, axs = P.plt.subplots(1, 2, figsize=(3.25, 1.6))
    for ax, col, lab in zip(axs, ("auroc", "gain"), ("tune AUROC", "offline gain (points)")):
        ax.errorbar(g.index, g[(col, "mean")], yerr=np.nan_to_num(g[(col, "std")]), fmt="o-", ms=3.5, lw=1,
                    color=GATE, ecolor=GATE, elinewidth=0.8, capsize=0, mec="white", mew=0.5)
        ax.set_xlabel("training problems")
        ax.set_ylabel(lab)
    axs[0].set_ylim(0.75, 0.88)
    axs[1].set_ylim(0, 7)
    fig.subplots_adjust(wspace=0.5)
    save(fig, "report_learning_curve")


if __name__ == "__main__":
    frhr_test()
    tune_overview()
    probe_layers()
    learning_curve()
