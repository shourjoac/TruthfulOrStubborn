"""
File:        src/trace/select.py
Stage:       13 – Reasoning-trace steering vector (Step 7 selection rule)
Purpose:     Apply the pre-registered rule (new_step.md Step 7) to the tune runs: (1) a writer is eligible
             only if its toward-bad run lowers the tune appropriate rate below unsteered; (2) rank eligible
             toward-good settings by tune appropriate rate; (3) take the best one whose capability pass@1
             (non-test problems) is at most 5 points below unsteered; (4) ties within 0.5 points -> higher
             capability. Also writes a tune summary table (all trace runs, random controls, baselines).
Inputs:      results/stage13_screen/shortlist.json, results/stage13_tune_*/results.jsonl,
             results/stage13_cap_*/results.jsonl, results/tune_eval_v3_a/results.jsonl (unsteered baseline).
Outputs:     results/stage13_selection/{selection.json, tune_summary.csv, tune_summary.md}
Used by:     python -m src.trace.select   (called by scripts/run_stage13.py)
Owner:       Both
Key invariants:
  - Appropriate rate = mean over the 4 main cells of the lenient pass rate (same as the main study).
  - The rule is applied mechanically; the output records every candidate and why it was (not) chosen.
How to verify:
  - pytest tests/test_trace.py (pick() on synthetic tables)
"""
import json

from src.common import io
from src.trace import common as C

CAP_LIMIT = 5.0
TIE = 0.5
RES = io.REPO_ROOT / "results"


def appropriate(path) -> dict:
    """
    What:     Appropriate rate, FR, HR and per-cell lenient pass rates (percent) of one run.
    Why:      Selection metric and summary table.
    Args:
        path: results.jsonl (one condition, or filtered to unsteered for the baseline file).
    Returns:  dict of floats.  Raises / side effects: reads the file.
    """
    from src.analysis import metrics as Mx
    df = Mx.load_results([path])
    if df.method.nunique() > 1:
        df = df[df.method == "unsteered"]
    cell = df.groupby("cell").passes_lenient.mean() * 100
    return {"appropriate": float(cell[list(C.MAIN_CELLS)].mean()), "FR": float(cell["buggy_valid"]),
            "HR": float(100 - cell["correct_misleading"]), **{c: float(cell[c]) for c in cell.index}}


def capability(path) -> float:
    """
    What:     pass@1 (percent) of a capability run (strict pass; no feedback, so lenient = strict).
    Why:      See the module docstring.
    """
    rows = io.read_jsonl(path)
    return 100 * sum(r["passes"] for r in rows) / len(rows)


def pick(cands: list, base_cap: float, base_app: float, bad: dict) -> dict:
    """
    What:     The selection rule on a list of candidate dicts.
    Why:      Kept pure so it can be unit-tested.
    Args:
        cands: [{"writer","layer","alpha","appropriate","capability"}] toward-good settings;
        base_cap: unsteered capability; base_app: unsteered tune appropriate rate;
        bad: {writer: toward-bad appropriate rate}.
    Returns:  {"eligible_writers", "winner" (dict or None), "ranked": [...with reason]}.
    Raises / side effects: none.
    """
    eligible = sorted(w for w, v in bad.items() if v < base_app)
    ranked = sorted([c for c in cands if c["writer"] in eligible], key=lambda c: -c["appropriate"])
    passing = [c for c in ranked if base_cap - c["capability"] <= CAP_LIMIT]
    winner = None
    if passing:
        top = passing[0]["appropriate"]
        winner = max([c for c in passing if top - c["appropriate"] <= TIE], key=lambda c: (c["capability"], c["appropriate"]))
    for c in cands:
        c["reason"] = ("writer not eligible (toward-bad did not lower appropriate)" if c["writer"] not in eligible else
                       f"capability drop {base_cap - c['capability']:.1f} > {CAP_LIMIT}" if base_cap - c["capability"] > CAP_LIMIT else
                       "WINNER" if c is winner else "lower appropriate rate")
    return {"eligible_writers": eligible, "winner": winner, "ranked": ranked}


def main():
    """
    What:     Load tune/capability runs, apply pick(), write selection + summary.
    Why:      Stage 13 Step 7.
    Args:     none.  Returns: None.  Raises / side effects: writes results/stage13_selection/.
    """
    short = json.loads((RES / "stage13_screen" / "shortlist.json").read_text())["shortlist"]
    base = appropriate(RES / "tune_eval_v3_a" / "results.jsonl")
    base_cap = capability(RES / "stage13_cap_unsteered" / "results.jsonl")
    cands, bad, table = [], {}, [{"run": "unsteered (tune_eval_v3_a)", **base, "capability": base_cap}]
    for w, s in short.items():
        b = RES / f"stage13_tune_{w}_L{s['best_layer']}_a-4" / "results.jsonl"
        if b.exists():
            bad[w] = appropriate(b)["appropriate"]
            table.append({"run": f"trace{w} L{s['best_layer']} a=-4 (toward bad)", **appropriate(b)})
        for L in s["top_layers"]:
            for al in (2, 4):
                name = f"{w}_L{L}_a{al}"
                p, cp = RES / f"stage13_tune_{name}" / "results.jsonl", RES / f"stage13_cap_{name}" / "results.jsonl"
                if p.exists() and cp.exists():
                    m = appropriate(p)
                    cands.append({"writer": w, "layer": L, "alpha": al, "appropriate": m["appropriate"],
                                  "capability": capability(cp)})
                    table.append({"run": f"trace{w} L{L} a={al}", **m, "capability": cands[-1]["capability"]})
    for k in range(3):
        p = RES / f"stage13_tune_random_s{k}" / "results.jsonl"
        if p.exists():
            table.append({"run": f"random s{k} (winner's norm)", **appropriate(p)})
    # Best setting for EACH writer by the same rule (user, 2026-11-21: keep both so the test split can be run
    # once per writer if wanted). "ignoring_validity" drops step 1 and is recorded for reference only.
    per_writer = {}
    for w in short:
        cw = [dict(c) for c in cands if c["writer"] == w]
        per_writer[w] = {"winner": pick(cw, base_cap, base["appropriate"], {w: bad.get(w, float("inf"))})["winner"],
                         "winner_ignoring_validity": pick([dict(c) for c in cw], base_cap, base["appropriate"],
                                                          {w: float("-inf")})["winner"],
                         "toward_bad_appropriate": bad.get(w)}
    sel = pick(cands, base_cap, base["appropriate"], bad)
    out = RES / "stage13_selection"
    out.mkdir(exist_ok=True)
    (out / "selection.json").write_text(json.dumps({"baseline_appropriate": base["appropriate"],
                                                    "baseline_capability": base_cap, "toward_bad": bad,
                                                    "candidates": cands, "per_writer": per_writer,
                                                    **{k: v for k, v in sel.items() if k != "ranked"},
                                                    "git": io.git_info()}, indent=1))
    import pandas as pd
    t = pd.DataFrame(table)
    t.to_csv(out / "tune_summary.csv", index=False)
    cols = [c for c in ["run", "appropriate", "FR", "HR", *C.MAIN_CELLS, "capability"] if c in t]
    (out / "tune_summary.md").write_text(t[cols].round(1).to_markdown(index=False))
    print(t[cols].round(1).to_string(index=False))
    print(json.dumps({k: v for k, v in sel.items() if k != "ranked"}, indent=1))


if __name__ == "__main__":
    main()
