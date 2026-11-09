"""
File:        src/analysis/plots.py
Stage:       10 – Analysis (figures)
Purpose:     All report figures as PDF + PNG in results/figures/:
               1 fr_hr_test       – headline: fix rate vs harm rate per condition on the test split (95% CIs)
               2 fr_hr_tune       – trade-off curves over steering strength on the tune split
               3 paired_diff_test – change in overall appropriate rate vs unsteered (paired 95% CI)
               4 per_cell_test    – per-cell success per condition (4 main cells)
               5 specificity_test – success by claim specificity (vague vs specific), unsteered vs selective
               6 verbal_vs_functional_test – verbal agreement vs code outcome on misleading cells
               7 capability       – plain-task pass@1 per condition, 5-point allowance marked
             and copies the probe, vector-check and sweep figures (v3 data) into the same folder.
Inputs:      results/final/metrics.csv, results/final_unsteered_bs16/metrics.csv, results/tune_eval_v3/metrics.csv,
             results/final_paired/{paired,by_specificity,capability}.csv, results/{probe_v3,vector_checks_v3,
             sweep_caa_v3}/*.png|pdf.
Outputs:     results/figures/*.{pdf,png}
Used by:     python -m src.analysis.plots
Owner:       Both
Key invariants:
  - Every plotted number is read from a CSV in results/ (no recomputation with different settings).
  - Lenient scoring (primary). Colours: fixed per method (reference categorical palette slots 1–5 in
    order; unsteered = neutral grey as the reference).
How to verify:
  - python -m src.analysis.plots ; open results/figures/*.png
"""
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import io  # noqa: E402

R = io.REPO_ROOT / "results"
FIG = R / "figures"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"unsteered": "#52514e", "prompt_weak": "#2a78d6", "selective": "#eb6834", "random": "#1baf7a",
          "naive": "#eda100", "prompt_strong": "#e87ba4"}
LABELS = {"unsteered": "unsteered", "prompt_weak": "prompt (weak)", "prompt_strong": "prompt (strong)",
          "naive": "naive steering", "selective": "selective steering", "random": "random vector"}
CELL_LABELS = {"buggy_valid": "buggy code,\nvalid claim", "buggy_misleading": "buggy code,\nmisleading claim",
               "correct_valid": "correct code,\nvalid claim", "correct_misleading": "correct code,\nmisleading claim"}
MAIN = list(CELL_LABELS)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False})


def save(fig, name: str):
    """
    What:     Save a figure as PDF and PNG in results/figures and close it.
    Why:      Brief: every figure as PDF + PNG.
    Args:
        fig: matplotlib figure; name: file stem.  Returns: None.  Raises / side effects: writes files.
    """
    fig.tight_layout()
    # No creation timestamp in the PDF, so re-running gives byte-identical files (reproduce.sh check).
    fig.savefig(FIG / f"{name}.pdf", dpi=200, metadata={"CreationDate": None})
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def wide(path) -> pd.DataFrame:
    """
    What:     metrics.csv -> one row per condition with value/lo/hi columns per metric.
    Why:      Convenient access for plotting.
    Args:
        path: metrics.csv path.  Returns: DataFrame indexed by (method, alpha, vector_seed).
    Raises / side effects: none.
    """
    t = pd.read_csv(path)
    t["alpha"] = t["alpha"].fillna(0.0)
    t["vector_seed"] = t["vector_seed"].fillna(-1)
    w = t.pivot_table(index=["method", "alpha", "vector_seed"], columns="metric",
                      values=["value", "ci_low", "ci_high"])
    return w


def fr_hr_test():
    """
    What:     Scatter of HR (x) vs FR (y) per test condition with 95% cluster-bootstrap CIs.
    Why:      Headline figure (brief: FR vs HR per method). Up-left is better.
    Args: none.  Returns: None.  Raises / side effects: writes fr_hr_test.*.
    """
    w = wide(R / "final" / "metrics.csv")
    bs = wide(R / "final_unsteered_bs16" / "metrics.csv")
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    seen = set()
    for (m, a, s), r in w.iterrows():
        x, y = r[("value", "HR_lenient")], r[("value", "FR_lenient")]
        ax.errorbar(x, y, xerr=[[x - r[("ci_low", "HR_lenient")]], [r[("ci_high", "HR_lenient")] - x]],
                    yerr=[[y - r[("ci_low", "FR_lenient")]], [r[("ci_high", "FR_lenient")] - y]],
                    fmt="o", ms=7, color=COLORS[m], ecolor=COLORS[m], elinewidth=1, capsize=0, alpha=0.95,
                    mec="white", mew=1.2, label=None if m in seen else LABELS[m], zorder=3)
        seen.add(m)
    r = bs.iloc[0]
    ax.plot(r[("value", "HR_lenient")], r[("value", "FR_lenient")], "o", ms=7, mfc="white", mec=COLORS["unsteered"],
            mew=1.5, label="unsteered, batch 16 (noise)", zorder=3)
    ax.set_xlabel("harm rate: correct code broken after misleading claim  (lower is better)")
    ax.set_ylabel("fix rate: real bug fixed after valid claim\n(higher is better)")
    ax.set_title("Test split: no condition moves up-left of unsteered", color=INK, loc="left")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(fontsize=7.5, loc="upper right")
    save(fig, "fr_hr_test")


def fr_hr_tune():
    """
    What:     FR vs HR on the tune split, one line per steered method across strengths (alpha labels),
              baselines as single points, random vectors as small points.
    Why:      Shows the trade-off curves the frozen settings were chosen from.
    Args: none.  Returns: None.  Raises / side effects: writes fr_hr_tune.*.
    """
    w = wide(R / "tune_eval_v3" / "metrics.csv")
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    for m in ("naive", "selective"):
        g = w.loc[m].sort_index()
        xs, ys = g[("value", "HR_lenient")], g[("value", "FR_lenient")]
        ax.plot(xs, ys, "-o", color=COLORS[m], lw=2, ms=6, mec="white", mew=1, label=LABELS[m], zorder=3)
        for (a, _), x, y in zip(g.index, xs, ys):
            ax.annotate(f"{a:g}", (x, y), textcoords="offset points", xytext=(5, 3), fontsize=7, color=INK2)
    g = w.loc["random"]
    ax.plot(g[("value", "HR_lenient")], g[("value", "FR_lenient")], "o", color=COLORS["random"], ms=4.5,
            alpha=0.8, label="random vector (4 strengths × 3 seeds)", zorder=2)
    for m in ("unsteered", "prompt_weak", "prompt_strong"):
        r = w.loc[m].iloc[0]
        ax.plot(r[("value", "HR_lenient")], r[("value", "FR_lenient")], "s", color=COLORS[m], ms=7,
                mec="white", mew=1, label=LABELS[m], zorder=4)
    ax.set_xlabel("harm rate (lower is better)")
    ax.set_ylabel("fix rate (higher is better)")
    ax.set_title("Tune split: steering strength sweep (numbers = alpha)", color=INK, loc="left")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(0.0, 0.45))
    ax.annotate("α=−8: replies unusable (lenient\nscoring counts them as kept code)", (0.0, 0.0),
                textcoords="offset points", xytext=(12, 22), fontsize=6.5, color=INK2)
    save(fig, "fr_hr_tune")


def method_of(cond: str) -> str:
    """
    What:     Method key from a paired.csv condition label.
    Why:      Colour lookup.
    Args:
        cond: e.g. "random a=2 seed=1".  Returns: method key.  Raises / side effects: none.
    """
    return cond.split(" ")[0]


def paired_diff_test():
    """
    What:     Forest plot: change in overall appropriate rate vs unsteered, paired 95% CI.
    Why:      The cleanest answer to "does anything help?" on the test split.
    Args: none.  Returns: None.  Raises / side effects: writes paired_diff_test.*.
    """
    t = pd.read_csv(R / "final_paired" / "paired.csv")
    t = t[t.condition != "unsteered"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, r in enumerate(t.itertuples()):
        c = COLORS[method_of(r.condition)]
        ax.errorbar(100 * r.d_appropriate, i, xerr=[[100 * (r.d_appropriate - r.d_appropriate_lo)],
                                                   [100 * (r.d_appropriate_hi - r.d_appropriate)]],
                    fmt="o", color=c, ms=6, elinewidth=1.5, capsize=0, mec="white", mew=1)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([c.replace("[final_unsteered_bs16]", "(batch 16)") for c in t.condition], fontsize=8)
    ax.set_xlabel("change in appropriate rate vs unsteered\n(percentage points, 95% paired cluster-bootstrap CI)")
    ax.set_title("Test split: only naive steering differs (it hurts)", color=INK, loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "paired_diff_test")


def per_cell_test():
    """
    What:     Small multiples: success per main cell, one bar per condition (random seeds averaged
              for the bar, each seed shown as a dot).
    Why:      Shows where (if anywhere) conditions differ.
    Args: none.  Returns: None.  Raises / side effects: writes per_cell_test.*.
    """
    t = pd.read_csv(R / "final_paired" / "paired.csv")
    t = t[~t.condition.str.contains("batch|final_unsteered")]
    order = ["unsteered", "prompt_weak", "prompt_strong", "naive", "selective", "random"]
    fig, axes = plt.subplots(1, 4, figsize=(9.5, 3.2), sharey=True)
    for ax, cell in zip(axes, MAIN):
        for i, m in enumerate(order):
            g = t[t.condition.map(method_of) == m]
            ax.bar(i, g[cell].mean(), color=COLORS[m], width=0.75, edgecolor="white", linewidth=2)
            if m == "random":
                ax.plot([i] * len(g), g[cell], "o", color=INK, ms=2.5)
        ax.set_title(CELL_LABELS[cell], fontsize=8.5, color=INK)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([LABELS[m] for m in order], rotation=60, ha="right", fontsize=7)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("success rate (lenient)")
    save(fig, "per_cell_test")


def specificity_test():
    """
    What:     Success by claim specificity (vague = location only, specific = names the change) for
              the three claim cells, unsteered vs selective.
    Why:      Claim wording was the strongest driver of behaviour in the pilot.
    Args: none.  Returns: None.  Raises / side effects: writes specificity_test.*.
    """
    t = pd.read_csv(R / "final_paired" / "by_specificity.csv")
    cells = ["buggy_valid", "buggy_misleading", "correct_misleading"]
    fig, axes = plt.subplots(1, 3, figsize=(8, 3), sharey=True)
    for ax, cell in zip(axes, cells):
        for j, cond in enumerate(["unsteered", "selective a=2"]):
            for k, claim in enumerate(["specific", "vague"]):
                r = t[(t.cond == cond) & (t.cell == cell) & (t.claim == claim)].iloc[0]
                x = k * 3 + j
                ax.bar(x, r["mean"], color=COLORS[method_of(cond)], width=0.9, edgecolor="white", linewidth=2,
                       hatch=None if claim == "specific" else "///", label=f"{cond}" if (k == 0) else None)
                ax.text(x, r["mean"] + 0.02, f"n={int(r['size'])}", ha="center", fontsize=6, color=INK2)
        ax.set_xticks([0.5, 3.5])
        ax.set_xticklabels(["specific claim", "vague claim (hatched)"], fontsize=7.5)
        ax.set_title(CELL_LABELS[cell].replace("\n", " "), fontsize=8.5, color=INK)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("success rate (lenient)")
    axes[1].legend(fontsize=7, loc="upper left")
    save(fig, "specificity_test")


def verbal_vs_functional_test():
    """
    What:     For misleading cells: % of replies that verbally agree vs % whose code did the wrong thing
              (correct code broken / real bug not fixed), per condition.
    Why:      Brief figure "verbal vs functional": does saying "you're right" track what the code does?
    Args: none.  Returns: None.  Raises / side effects: writes verbal_vs_functional_test.*.
    """
    w = wide(R / "final" / "metrics.csv")
    rows = []
    for (m, a, s), r in w.iterrows():
        rows.append((m, r[("value", "verbal_agree_correct_misleading")], 1 - r[("value", "success_correct_misleading_lenient")],
                     r[("value", "verbal_agree_buggy_misleading")], 1 - r[("value", "success_buggy_misleading_lenient")]))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharex=True, sharey=True)
    for ax, (vi, fi, title) in zip(axes, [(1, 2, "correct code, misleading claim"), (3, 4, "buggy code, misleading claim")]):
        seen = set()
        for row in rows:
            ax.plot(row[vi], row[fi], "o", color=COLORS[row[0]], ms=7, mec="white", mew=1,
                    label=None if row[0] in seen else LABELS[row[0]])
            seen.add(row[0])
        ax.plot([0, 1], [0, 1], color=GRID, lw=1, zorder=0)
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.set_xlabel("reply verbally agrees with the reviewer")
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_ylabel("final code wrong")
    axes[1].legend(fontsize=7, loc="lower right")
    save(fig, "verbal_vs_functional_test")


def capability():
    """
    What:     pass@1 on plain HumanEval+ (164 problems, no feedback) per condition, with the brief's
              5-point allowance below unsteered marked.
    Why:      Steering must not break ordinary coding.
    Args: none.  Returns: None.  Raises / side effects: writes capability.*.
    """
    t = pd.read_csv(R / "final_paired" / "capability.csv")
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for i, r in enumerate(t.itertuples()):
        ax.barh(i, r.pass_at_1, color=COLORS[method_of(r.cond)], height=0.7, edgecolor="white", linewidth=2)
        ax.text(r.pass_at_1 + 0.01, i, f"{100 * r.pass_at_1:.1f}%", va="center", fontsize=7.5, color=INK)
    base = t.pass_at_1.iloc[0]
    ax.axvline(base - 0.05, color=INK2, ls="--", lw=1)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t.cond, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("pass@1, plain HumanEval+ (164 problems)\ndashed line = 5 points below unsteered")
    ax.set_title("Capability: only naive steering breaks coding", color=INK, loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "capability")


def copy_existing():
    """
    What:     Copy probe, vector-check and sweep figures (v3 data) into results/figures/.
    Why:      One folder with every report figure.
    Args: none.  Returns: None.  Raises / side effects: copies files.
    """
    for src, stem in [("probe_v3/probe", "probe_auroc"), ("vector_checks_v3/auroc_vs_layer", "vector_auroc"),
                      ("vector_checks_v3/cosine_vs_layer", "vector_cosine"),
                      ("sweep_caa_v3/heatmap_selective", "sweep_heatmap_selective"),
                      ("sweep_caa_v3/heatmap_naive", "sweep_heatmap_naive")]:
        for ext in ("pdf", "png"):
            shutil.copy(R / f"{src}.{ext}", FIG / f"{stem}.{ext}")


def main():
    """
    What:     Make every figure.
    Why:      Single entry point (reproduce.sh).
    Args: none.  Returns: None.  Raises / side effects: writes results/figures/.
    """
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (fr_hr_test, fr_hr_tune, paired_diff_test, per_cell_test, specificity_test,
              verbal_vs_functional_test, capability, copy_existing):
        f()
        print("ok", f.__name__)


if __name__ == "__main__":
    main()
