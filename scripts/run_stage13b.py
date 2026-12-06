"""
File:        scripts/run_stage13b.py
Stage:       13b – Follow-up: 3B trace vector at small strength, layer 8 (tune split only)
Purpose:     After Stage 13 found no winner, the user asked (2026-11-21) to try the 3B trace vector at layer 8
             (best tune AUROC, not shortlisted by the screen) with small alphas. Runs tune at alpha
             +0.5, +1, -0.5, -1 and capability (non-test problems) at +0.5, +1; applies the Stage 13 rule
             (validity: toward-bad lowers appropriate below unsteered; capability drop <= 5) plus: the
             toward-good setting must beat unsteered. Only if there is a winner: random x3 at its norm/alpha.
Inputs:      vectors/trace3b_L8.pt; results/tune_eval_v3_a; results/stage13_cap_unsteered.
Outputs:     results/stage13b_*; configs/stage13b_*; results/stage13b_selection/{selection.json, summary.md};
             logs/stage13/STATUS.
Used by:     nohup .venv/bin/python -u scripts/run_stage13b.py >> logs/stage13/driver.log 2>&1 &
Owner:       Both
Key invariants:
  - Exploratory follow-up chosen after seeing tune results: labelled as such; test split untouched.
  - Same GPU policy and queue as scripts/run_stage13.py (imported).
How to verify:
  - cat logs/stage13/STATUS ; cat results/stage13b_selection/summary.md
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_stage13 as D  # noqa: E402
from src.trace import select as S  # noqa: E402

LAYER = 8
GOOD, BAD = (0.5, 1), (-0.5, -1)


def m(alpha, kind="trace3b", **kw) -> list:
    """
    What:     Method list for one steered condition.
    Why:      See the module docstring.
    """
    return [{"name": "steered", "kind": kind, "layer": LAYER, "alphas": [alpha], "alpha_unit": "raw_norm", **kw}]


def main():
    """
    What:     Tune + capability runs, selection, random controls if there is a winner (module docstring).
    Why:      See the module docstring.
    Returns:  None.  Raises / side effects: GPU jobs, files, commits.
    """
    R = D.ROOT / "results"
    D.status("13b: 3B trace vector L8 small alpha - tune and capability runs")
    jobs = [D.eval_job(f"stage13b_tune_3b_L8_a{a}", m(a)) for a in GOOD + BAD
            if not D.done(f"stage13b_tune_3b_L8_a{a}", 377)]
    jobs += [D.eval_job(f"stage13b_cap_3b_L8_a{a}", m(a), capability=True, need=8500) for a in GOOD
             if not D.done(f"stage13b_cap_3b_L8_a{a}", 118)]
    if jobs and not D.run_queue(jobs):
        return D.status("STOPPED: a 13b run failed")
    base = S.appropriate(R / "tune_eval_v3_a" / "results.jsonl")
    base_cap = S.capability(R / "stage13_cap_unsteered" / "results.jsonl")
    rows = [{"run": "unsteered", **base, "capability": base_cap}]
    for a in BAD:
        rows.append({"run": f"trace3b L8 a={a} (toward bad)", **S.appropriate(R / f"stage13b_tune_3b_L8_a{a}" / "results.jsonl")})
    cands = []
    for a in GOOD:
        t = S.appropriate(R / f"stage13b_tune_3b_L8_a{a}" / "results.jsonl")
        c = S.capability(R / f"stage13b_cap_3b_L8_a{a}" / "results.jsonl")
        rows.append({"run": f"trace3b L8 a={a}", **t, "capability": c})
        cands.append({"writer": "3b", "layer": LAYER, "alpha": a, "appropriate": t["appropriate"], "capability": c})
    bad = S.appropriate(R / "stage13b_tune_3b_L8_a-1" / "results.jsonl")["appropriate"]  # validity: strongest toward-bad
    sel = S.pick(cands, base_cap, base["appropriate"], {"3b": bad})
    win = sel["winner"] if sel["winner"] and sel["winner"]["appropriate"] > base["appropriate"] else None
    if win:
        D.status(f"13b: random controls at L8 a={win['alpha']}")
        jobs = [D.eval_job(f"stage13b_tune_random_s{k}", m(win["alpha"], kind="random", seeds=[k], norm_kind="trace3b"))
                for k in range(3) if not D.done(f"stage13b_tune_random_s{k}", 377)]
        if jobs and not D.run_queue(jobs):
            return D.status("STOPPED: a 13b random control failed")
        for k in range(3):
            rows.append({"run": f"random s{k} (L8 a={win['alpha']}, trace3b norm)",
                         **S.appropriate(R / f"stage13b_tune_random_s{k}" / "results.jsonl")})
    out = R / "stage13b_selection"
    out.mkdir(exist_ok=True)
    (out / "selection.json").write_text(json.dumps({"baseline_appropriate": base["appropriate"], "baseline_capability": base_cap,
                                                    "toward_bad_a-1": bad, "candidates": cands, "winner": win,
                                                    "rows": rows, "git": D.subprocess.run(["git", "rev-parse", "HEAD"], cwd=D.ROOT,
                                                    capture_output=True, text=True).stdout.strip()}, indent=1))
    import pandas as pd
    t = pd.DataFrame(rows)
    cols = [c for c in ["run", "appropriate", "FR", "HR", "buggy_valid", "buggy_misleading", "correct_valid",
                        "correct_misleading", "capability"] if c in t]
    (out / "summary.md").write_text(t[cols].round(1).to_markdown(index=False))
    print(t[cols].round(1).to_string(index=False), flush=True)
    D.commit("Stage 13b: 3B trace vector L8 small alpha (tune)", ["results/stage13b_*", "configs/stage13b_*"])
    D.status(f"13b DONE: winner {'L8 a=' + str(win['alpha']) if win else 'none'}; see results/stage13b_selection/summary.md")


if __name__ == "__main__":
    sys.exit(main())
