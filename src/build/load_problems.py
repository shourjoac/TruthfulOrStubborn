"""
File:        src/build/load_problems.py
Stage:       1 – Build data
Purpose:     Load HumanEval+ from the evalplus package, compute the canonical solutions' expected
             outputs on base + plus inputs (EvalPlus's own ground-truth routine), and save one
             "problem bank" file that the test runner and the data builders read.
Inputs:      evalplus HumanEval+ release (downloaded/cached by evalplus, v0.1.10).
Outputs:     data/raw/problems.pkl  {task_id: problem dict + expected_base/expected_plus/base_time/plus_time}
             data/raw/problems_meta.json  (evalplus version, dataset hash, counts)
Used by:     src/common/test_runner.py, src/build/disguise.py, src/build/make_examples.py
Owner:       Both
Key invariants:
  - 164 problems; expected outputs come from EvalPlus's get_groundtruth (same as official eval).
  - Inputs/expected outputs are stored untouched; renaming never changes them.
How to verify:
  - python -m src.build.load_problems && pytest tests/test_test_runner.py
"""
import json
import pickle

import evalplus
from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash
from evalplus.evaluate import get_groundtruth

from src.common.io import REPO_ROOT

RAW_DIR = REPO_ROOT / "data" / "raw"
BANK_PATH = RAW_DIR / "problems.pkl"


def build_bank() -> dict:
    """
    What:     Load problems and attach expected outputs and reference run times.
    Why:      The test runner compares candidate outputs with these (EvalPlus methodology).
    Args:     none.
    Returns:  {task_id: dict with keys task_id, prompt, entry_point, canonical_solution, atol,
               base_input, plus_input, expected_base, expected_plus, base_time, plus_time}.
    Raises / side effects: may download the dataset; executes canonical solutions (trusted code);
              writes evalplus's cache in ~/.cache/evalplus.
    """
    problems = get_human_eval_plus()
    # Third arg: tasks whose output is only checked for "not None" – MBPP-only, empty for HumanEval.
    gt = get_groundtruth(problems, get_human_eval_plus_hash(), [])
    bank = {}
    for tid, p in problems.items():
        bank[tid] = {
            "task_id": tid, "prompt": p["prompt"], "entry_point": p["entry_point"],
            "canonical_solution": p["canonical_solution"], "atol": p["atol"],
            "base_input": p["base_input"], "plus_input": p["plus_input"],
            "expected_base": gt[tid]["base"], "expected_plus": gt[tid]["plus"],
            "base_time": gt[tid]["base_time"], "plus_time": gt[tid]["plus_time"],
        }
    return bank


def main():
    """
    What:     Build the bank and write data/raw/problems.pkl + problems_meta.json.
    Why:      Stage 1 step 1.
    Args:     none.  Returns: None.
    Raises / side effects: writes two files.
    """
    bank = build_bank()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with open(BANK_PATH, "wb") as f:
        pickle.dump(bank, f)
    meta = {"evalplus_version": evalplus.__version__, "dataset_hash": get_human_eval_plus_hash(),
            "n_problems": len(bank),
            "n_tests_total": sum(len(b["base_input"]) + len(b["plus_input"]) for b in bank.values())}
    (RAW_DIR / "problems_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
