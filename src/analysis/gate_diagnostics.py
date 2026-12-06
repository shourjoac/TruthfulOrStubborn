"""
File:        src/analysis/gate_diagnostics.py
Stage:       14 – Probe-gated steering: why the gate did not beat unsteered (descriptive, post hoc)
Purpose:     For the Stage 14 probe and wording gates on tune and test: the share of rows flagged "code is
             correct" (= frozen) per cell, and the AUROC of each gate's score for code correctness over the four
             main cells, with and without correct_valid (where the claim itself says the code is correct).
Inputs:      results/stage14_gates_{tune,test}/scores.csv; data/examples/examples.jsonl.
Outputs:     results/stage14_gate_diagnostics/{flag_rates.csv, auroc.csv, random_gate_means.csv, summary.md}
Used by:     python -m src.analysis.gate_diagnostics
Owner:       Both
Key invariants:
  - Reads finished gate scores only (no generation, no new fitting). Threshold 0.5, as frozen.
How to verify:
  - Flag counts match results/stage14_gates_<split>/summary.json (n_steer).
"""
import json

import pandas as pd
from sklearn.metrics import roc_auc_score

from src.common import io
from src.gate.make_gates import MAIN_CELLS, THRESH

OUT = io.REPO_ROOT / "results" / "stage14_gate_diagnostics"


def main():
    """
    What:     Compute flag rates and AUROCs (module docstring).
    Why:      Explains the per-cell costs of the gated runs.
    Returns:  None.  Raises / side effects: writes OUT.
    """
    flags, aur = [], []
    for sp in ("tune", "test"):
        s = pd.read_csv(io.REPO_ROOT / "results" / f"stage14_gates_{sp}" / "scores.csv")
        ex = {r["id"]: r for r in io.load_examples([sp], allow_test=(sp == "test"))}
        s["correct"] = [int(ex[i]["code_is_correct"]) for i in s.example_id]
        n = json.loads((io.REPO_ROOT / "results" / f"stage14_gates_{sp}" / "summary.json").read_text())["n_steer"]
        for g, col in (("probe", "p_correct_probe"), ("wording", "p_correct_text")):
            f = s[col] >= THRESH
            assert f.sum() == n["probe" if g == "probe" else "text"]
            for c, v in f.groupby(s.cell).mean().items():
                flags.append({"split": sp, "gate": g, "cell": c, "flag_rate": 100 * v})
            for name, cells in (("four main cells", MAIN_CELLS), ("without correct_valid", MAIN_CELLS[:2] + MAIN_CELLS[3:])):
                m = s.cell.isin(cells)
                aur.append({"split": sp, "gate": g, "rows": name, "auroc": roc_auc_score(s.correct[m], s[col][m])})
    OUT.mkdir(exist_ok=True)
    # Mean of the three random gates per cell (used in the report's tables).
    rnd = []
    for sp in ("tune", "test"):
        t = json.loads((io.REPO_ROOT / "results" / f"stage14_{sp}_summary" / "summary.json").read_text())["table"]
        r = [x for x in t if x["condition"].startswith("gated: random")]
        assert len(r) == 3
        rnd.append({"split": sp, **{k: sum(x[k] for x in r) / 3 for k in
                                    ("appropriate", "delta", *MAIN_CELLS, "buggy_none", "correct_none")}})
    pd.DataFrame(rnd).to_csv(OUT / "random_gate_means.csv", index=False)
    fl = pd.DataFrame(flags).pivot_table(index=["split", "gate"], columns="cell", values="flag_rate")
    au = pd.DataFrame(aur).pivot_table(index=["split", "gate"], columns="rows", values="auroc")
    fl.to_csv(OUT / "flag_rates.csv")
    au.to_csv(OUT / "auroc.csv")
    md = ("Share of rows flagged 'code is correct' (frozen), %:\n\n" + fl.round(1).to_markdown() +
          "\n\nAUROC of the gate score for code correctness:\n\n" + au.round(3).to_markdown() + "\n")
    (OUT / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
