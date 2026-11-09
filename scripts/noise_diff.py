"""
File:        scripts/noise_diff.py
Stage:       12 – Report (numerical-noise summary)
Purpose:     Count how many unsteered replies change when only the batch size changes (greedy decoding is
             sensitive to batch composition), so the report can cite the number from a results file.
Inputs:      results/tune_eval_v3_a, results/tune_unsteered_bs{16,8}, results/final, results/final_unsteered_bs16
             (results.jsonl, method == "unsteered").
Outputs:     results/noise_check/summary.json
Used by:     reproduce.sh (analysis mode); paper/main.tex.
Owner:       Both
Key invariants:
  - Compares only example_ids present in both runs; read-only on the run folders.
How to verify:
  - python scripts/noise_diff.py && cat results/noise_check/summary.json
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = ROOT / "results"
PAIRS = {"tune_bs32_vs_bs16": ("tune_eval_v3_a", "tune_unsteered_bs16"),
         "tune_bs32_vs_bs8": ("tune_eval_v3_a", "tune_unsteered_bs8"),
         "test_bs32_vs_bs16": ("final", "final_unsteered_bs16")}


def unsteered(run: str) -> dict:
    """
    What:     Unsteered rows of one run, keyed by example_id.
    Why:      Pair replies across runs.
    Args:
        run: folder name under results/.  Returns: {example_id: row}.  Raises / side effects: none.
    """
    rows = (json.loads(line) for line in open(R / run / "results.jsonl"))
    return {r["example_id"]: r for r in rows if r["method"] == "unsteered"}


def main():
    """
    What:     Write the share of changed replies and changed pass/fail outcomes for each run pair.
    Why:      Quantifies decoding noise for the report (Limitations / noise check).
    Args: none.  Returns: None.  Raises / side effects: writes results/noise_check/summary.json.
    """
    out = {}
    for name, (a, b) in PAIRS.items():
        x, y = unsteered(a), unsteered(b)
        ks = sorted(set(x) & set(y))
        out[name] = {"n": len(ks),
                     "reply_differs": sum(x[k]["response"] != y[k]["response"] for k in ks) / len(ks),
                     "passes_strict_differs": sum(x[k]["passes"] != y[k]["passes"] for k in ks) / len(ks)}
    (R / "noise_check").mkdir(exist_ok=True)
    (R / "noise_check" / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
