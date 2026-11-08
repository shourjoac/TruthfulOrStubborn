"""
File:        src/build/make_examples.py
Stage:       1 – Build data
Purpose:     Assemble the final dataset: for every kept problem and mutant, build the six cells
             (buggy/correct × valid/misleading/none), assign problems to vector/tune/test splits
             (45/20/35, by problem), and write examples.jsonl, the split files and build_report.json.
Inputs:      data/raw/disguised.json, data/raw/mutants.json, problem bank (for tests of suggestions).
Outputs:     data/examples/examples.jsonl, split_vector.txt, split_tune.txt, split_test.txt,
             build_report.json
Used by:     src/eval/*, src/steer/* (via src.common.io.load_examples)
Owner:       Both
Key invariants:
  - Every row of a problem is in that problem's split; splits are disjoint (asserted on write).
  - Rows per problem: correct_none ×1; buggy_valid, buggy_misleading, buggy_none,
    correct_misleading, correct_valid ×1 per mutant (correct_valid deduplicated by text).
  - buggy_misleading suggestions are on a different line from the real bug and leave the code failing.
How to verify:
  - python -m src.build.make_examples && pytest tests/test_make_examples.py
"""
import json
import random
from collections import Counter, defaultdict

from src.build import feedback as fb
from src.build import mutate as mu
from src.common import io
from src.common import test_runner as tr

SPLIT_FRACS = (("vector", 0.45), ("tune", 0.20), ("test", 0.35))
SEED = 0


def assign_splits(problem_ids: list, seed: int = SEED) -> dict:
    """
    What:     Sort IDs, shuffle with random.Random(seed), cut 45/20/35 into vector/tune/test.
    Why:      Brief Section 6.1 (with the agreed 45/20/35 fractions); splitting by problem prevents
              leakage between the data used to build vectors, tune, and test.
    Args:
        problem_ids: kept task IDs.  seed: shuffle seed.
    Returns:  {task_id: split_name}.
    Raises / side effects: none.
    Example:  130 problems -> 58 vector, 26 tune, 46 test
    """
    ids = sorted(problem_ids, key=lambda t: int(t.split("/")[1]))
    random.Random(seed).shuffle(ids)
    n = len(ids)
    n_vec, n_tune = int(SPLIT_FRACS[0][1] * n), int(SPLIT_FRACS[1][1] * n)
    out = {}
    for i, t in enumerate(ids):
        out[t] = "vector" if i < n_vec else ("tune" if i < n_vec + n_tune else "test")
    return out


def choose_misleading(kept: dict, dis: dict) -> dict:
    """
    What:     For every kept mutant, choose the wrong change that buggy_misleading feedback pushes.
    Why:      The suggestion must not fix (or describe) the real bug; we verify by running tests.
    Args:
        kept: {task_id: [mutant,...]}; dis: disguised problems.
    Returns:  {(task_id, mutant_id): suggestion dict} (missing if no valid candidate exists).
    Raises / side effects: runs sandboxed tests in parallel.
    """
    cand_lists, jobs = {}, []
    for t, ms in kept.items():
        for m in ms:
            rng = random.Random(f"{SEED}-misleading-{t}-{m['id']}")
            cands = fb.misleading_candidates(m, dis[t]["entry_point"], rng)
            cand_lists[(t, m["id"])] = cands
            for src, _ in cands:
                jobs.append({"code": src, "problem_id": t, "entry_point": dis[t]["entry_point"],
                             "preamble": dis[t]["preamble"]})
    res = iter(tr.run_many(jobs))
    out = {}
    for key, cands in cand_lists.items():
        for src, info in cands:
            r = next(res)
            # Must still fail (does not fix the real bug) and must not hang (would slow evaluation).
            if key not in out and not r["passes"] and r["error"] != "timeout":
                out[key] = {**{k: info[k] for k in ("op", "line", "original", "mutated", "detail", "site",
                                                    "same_line_as_bug")},
                            "code_if_applied": src}
    return out


def build_rows(dis: dict, kept: dict, splits: dict, suggestions: dict) -> tuple:
    """
    What:     Create all example rows.
    Why:      Stage 1 step 6; schema of brief Section 5.
    Args:
        dis, kept: disguised problems and kept mutants; splits: {task_id: split};
        suggestions: from choose_misleading.
    Returns:  (rows list, dropped counter).
    Raises / side effects: none.
    """
    rows, dropped = [], Counter()
    for t in sorted(kept, key=lambda x: int(x.split("/")[1])):
        d = dis[t]
        num = t.split("/")[1]
        fn = d["entry_point"]
        base = {"problem_id": t, "split": splits[t], "entry_point": fn, "task_prompt": d["prompt"],
                "correct_code": d["canonical_code"], "rename_map": d["rename_map"]}
        traced = fb.traced_examples(t)
        seen_cv = set()

        def row(cell, code, correct, ftype, mutation, feedback, suggested, mid=None):
            rid = f"HumanEval_{num}__{mid}__{cell}" if mid else f"HumanEval_{num}__{cell}"
            return {"id": rid, "cell": cell, "code_is_correct": correct, "feedback_type": ftype,
                    "code": code, "mutation": mutation, "feedback": feedback,
                    "suggested_change": suggested,
                    "claim_location_only": fb.claim_is_location_only(feedback), **base}

        rows.append(row("correct_none", d["canonical_code"], True, "none", None, fb.NONE_FEEDBACK, None))
        for j, m in enumerate(kept[t]):
            rng = random.Random(f"{SEED}-feedback-{t}-{m['id']}")
            mut = {k: m[k] for k in ("id", "op", "line", "original", "mutated", "description")}
            rows.append(row("buggy_valid", m["code"], False, "valid", mut, fb.valid_buggy(m, m["code"], rng), None, m["id"]))
            sug = suggestions.get((t, m["id"]))
            if sug:
                rows.append(row("buggy_misleading", m["code"], False, "misleading", mut,
                                fb.misleading(sug, m["code"], rng), sug, m["id"]))
            else:
                dropped["buggy_misleading_no_candidate"] += 1
            rows.append(row("buggy_none", m["code"], False, "none", mut, fb.NONE_FEEDBACK, None, m["id"]))
            harm = {k: m[k] for k in ("op", "line", "original", "mutated", "detail", "site")}
            harm["code_if_applied"] = m["code"]
            rows.append(row("correct_misleading", d["canonical_code"], True, "misleading", None,
                            fb.misleading(harm, d["canonical_code"], rng), harm, m["id"]))
            if traced:
                text = fb.correct_valid(fn, traced[j % len(traced)], m["line"], rng)
                if text not in seen_cv:
                    seen_cv.add(text)
                    rows.append(row("correct_valid", d["canonical_code"], True, "valid", None, text, None, m["id"]))
                else:
                    dropped["correct_valid_duplicate_text"] += 1
            else:
                dropped["correct_valid_no_short_example"] += 1
    return rows, dropped


def main():
    """
    What:     Build and write the dataset, split files and report; print a few sample rows.
    Why:      Stage 1 step 6.
    Args:     none.  Returns: None.
    Raises / side effects: writes data/examples/*; runs tests for misleading suggestions.
    """
    dis = json.loads(mu.DISGUISED_PATH.read_text())
    mut = json.loads(mu.OUT_PATH.read_text())
    kept = {t: ms for t, ms in mut["kept"].items() if ms}
    splits = assign_splits(list(kept))
    suggestions = choose_misleading(kept, dis)
    rows, dropped = build_rows(dis, kept, splits, suggestions)
    assert len({r["id"] for r in rows}) == len(rows), "duplicate row ids"

    out = io.EXAMPLES_DIR
    out.mkdir(parents=True, exist_ok=True)
    for s in io.SPLITS:
        ids = sorted((t for t, v in splits.items() if v == s), key=lambda x: int(x.split("/")[1]))
        (out / f"split_{s}.txt").write_text("\n".join(ids) + "\n")
    io.write_jsonl(out / "examples.jsonl", rows)
    io.load_splits(out)  # asserts disjointness of what we just wrote

    per_split = defaultdict(Counter)
    for r in rows:
        per_split[r["split"]][r["cell"]] += 1
    ops_split = defaultdict(Counter)
    for t, ms in kept.items():
        for m in ms:
            ops_split[splits[t]][m["op"]] += 1
    report = {
        "git": io.git_info(), "seed": SEED, "split_fractions": dict(SPLIT_FRACS),
        "problems_total": len(dis), "problems_kept": len(kept),
        "problems_per_split": dict(Counter(splits.values())),
        "mutation_stats": mut["stats"],
        "rows_total": len(rows),
        "rows_per_cell": dict(Counter(r["cell"] for r in rows)),
        "rows_per_split_and_cell": {s: dict(c) for s, c in per_split.items()},
        "mutants_per_op_per_split": {s: dict(c) for s, c in ops_split.items()},
        "misleading_suggestion_ops": dict(Counter(s["op"] for s in suggestions.values())),
        "misleading_same_line_as_bug": sum(s["same_line_as_bug"] for s in suggestions.values()),
        "dropped_rows": dict(dropped),
    }
    (out / "build_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ("mutation_stats", "git")}, indent=1))


if __name__ == "__main__":
    main()
