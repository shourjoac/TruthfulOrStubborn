"""
File:        src/common/test_runner.py
Stage:       1 – Build data (also used by Stage 4 evaluation)
Purpose:     Decide whether a piece of code is correct for a HumanEval+ problem by running it in a
             sandboxed subprocess on all base + plus inputs and comparing with the canonical
             outputs, using EvalPlus's own checker (`untrusted_check`: same float tolerance,
             per-test time limits, 4 GB memory limit, dangerous OS calls disabled).
Inputs:      code string, problem_id, the (possibly renamed) entry-point name, optional preamble;
             data/raw/problems.pkl (from src/build/load_problems.py).
Outputs:     dict {passes: bool, tests_passed: int, tests_total: int, error: str|None}.
Used by:     src/build/disguise.py, src/build/mutate.py, src/build/make_examples.py,
             src/eval/run_eval.py
Owner:       Both
Key invariants:
  - The function that is called is `entry_point` as passed in (the renamed name after disguising).
  - Canonical solution passes 164/164; `return None` and `raise` stubs fail every problem.
  - Tests not reached because of a timeout/crash count as failed (tests_passed counts only passes).
How to verify:
  - pytest tests/test_test_runner.py
"""
import ast
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import psutil

from evalplus.eval import untrusted_check

from src.common.io import REPO_ROOT

BANK_PATH = REPO_ROOT / "data" / "raw" / "problems.pkl"
_BANK = None


def load_bank() -> dict:
    """
    What:     Load (once per process) the problem bank written by load_problems.py.
    Why:      Every test needs inputs and expected outputs; loading once avoids repeated I/O.
    Args:     none.
    Returns:  {task_id: problem dict} (see load_problems.build_bank).
    Raises / side effects: FileNotFoundError if load_problems.py has not been run; caches globally.
    """
    global _BANK
    if _BANK is None:
        with open(BANK_PATH, "rb") as f:
            _BANK = pickle.load(f)
    return _BANK


def prompt_preamble(prompt: str, entry_point: str) -> str:
    """
    What:     Return the prompt's top-level code EXCEPT the entry-point function (imports, helper
              functions such as `encode_cyclic`, constants).
    Why:      Models often reply with only the target function, omitting `from typing import List`
              or helpers defined in the prompt. EvalPlus executes prompt + completion, so we prepend
              the same context; a redefinition in the candidate code simply overrides it.
    Args:
        prompt:      the (possibly disguised) HumanEval prompt.
        entry_point: name of the function to drop from the prompt.
    Returns:  source string (may be empty).
    Raises / side effects: SyntaxError if the prompt cannot be parsed (prompts end in a docstring-only
              function, which is valid Python).
    Example:  "from typing import List\\n\\ndef f(x: List[int]):\\n    '''doc'''\\n" , "f" -> "from typing import List"
    """
    tree = ast.parse(prompt)
    keep = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name == entry_point)]
    return "\n".join(ast.get_source_segment(prompt, n) for n in keep)


# Per-test time limit = max(MIN_TIME_LIMIT, TIME_FACTOR * canonical run time). EvalPlus defaults are
# (1 s, 4x); on this shared, heavily loaded machine that flagged a correct-but-slower mutant as failing
# (HumanEval/59), so we use more generous limits. See docs/DECISIONS.md.
MIN_TIME_LIMIT = 2.0
TIME_FACTOR = 8.0
# Limits for the automatic re-test of failures (see run_tests).
RETRY_MIN_TIME_LIMIT = 5.0
RETRY_TIME_FACTOR = 20.0


def run_tests(code: str, problem_id: str, entry_point: str, preamble: str = "",
              only_base: bool = False, min_time_limit: float = MIN_TIME_LIMIT,
              time_factor: float = TIME_FACTOR) -> dict:
    """
    What:     Run `code` on all tests of `problem_id`, calling the function named `entry_point`.
    Why:      Core correctness signal for every stage (mutant filtering, evaluation).
    Args:
        code:        full Python source of the candidate (one or more functions).
        problem_id:  e.g. "HumanEval/0" (selects inputs/expected outputs).
        entry_point: name of the function to call (the renamed name after disguising).
        preamble:    source prepended before `code` (see prompt_preamble).
        only_base:   use only the original HumanEval base inputs (debugging only).
        min_time_limit, time_factor: per-test time limit parameters (see MIN_TIME_LIMIT).
    Returns:  {"passes": bool, "tests_passed": int, "tests_total": int, "error": None|"fail"|"timeout",
               "fail_idx": list[int], "retried": bool (failure was re-tested with generous limits)}.
    Raises / side effects: spawns a sandboxed subprocess (via evalplus.untrusted_check).
    Example:  run_tests(canonical_code, "HumanEval/0", "has_close_elements") -> {"passes": True, ...}
    """
    p = load_bank()[problem_id]
    inputs = p["base_input"] + ([] if only_base else p["plus_input"])
    expected = p["expected_base"] + ([] if only_base else p["expected_plus"])
    ref_time = p["base_time"] + ([] if only_base else p["plus_time"])
    full = (preamble + "\n\n" if preamble else "") + code
    call_name = entry_point
    # HumanEval/32 (`find_zero`) accepts ANY root, so outputs can't be compared to the canonical
    # ones. EvalPlus 0.3.1's special oracle for it is buggy: it `continue`s before marking the test
    # as passed, so every solution (even the canonical one) is reported as failing. We instead call
    # a wrapper that runs the candidate and returns whether |poly(x)| <= atol (the same criterion,
    # using evalplus's _poly formula), and expect True for every input. The wrapper name differs from
    # "find_zero", so EvalPlus's buggy branch is never taken.
    if p["entry_point"] == "find_zero":
        full += (f"\n\ndef _fz_check(xs):\n"
                 f"    import math\n"
                 f"    coeffs = list(xs)  # copy first: the candidate might mutate its input\n"
                 f"    x = {entry_point}(xs)\n"
                 f"    return abs(sum(c * math.pow(x, i) for i, c in enumerate(coeffs))) <= {p['atol']!r}\n")
        call_name = "_fz_check"
        expected = [True] * len(inputs)
    # EvalPlus's sandbox caps the child's ADDRESS SPACE (RLIMIT_AS) at EVALPLUS_MAX_MEMORY_BYTES
    # (default 4 GB). The forked child inherits our virtual memory (the problem bank alone is ~2.8 GB,
    # torch adds ~3 GB), so the default left correct solutions of HumanEval/15 and /130 with too
    # little headroom (MemoryError -> scored as failing). Give every candidate 4 GB ON TOP of what
    # the parent already uses. The child reads this env var at call time.
    os.environ["EVALPLUS_MAX_MEMORY_BYTES"] = str(psutil.Process().memory_info().vms + 4 * 1024 ** 3)
    stat, details = untrusted_check("humaneval", full, inputs, call_name, expected,
                                    p["atol"], ref_time, fast_check=False,
                                    min_time_limit=min_time_limit, gt_time_limit_factor=time_factor)
    passed = int(sum(bool(d) for d in details))
    total = len(inputs)
    ok = stat == "pass" and passed == total
    retried = False
    if not ok and stat != "timeout" and min_time_limit < RETRY_MIN_TIME_LIMIT:
        # On this shared machine (load avg ~24) a correct solution occasionally exceeds a per-test
        # time limit and is scored as failing (seen for canonical HumanEval/15 and /130 once in ~500
        # parallel runs). Re-test every non-timeout failure once with generous limits and keep the
        # second result: genuinely wrong code fails both times, so this only removes false failures.
        stat, details = untrusted_check("humaneval", full, inputs, call_name, expected,
                                        p["atol"], ref_time, fast_check=False,
                                        min_time_limit=RETRY_MIN_TIME_LIMIT, gt_time_limit_factor=RETRY_TIME_FACTOR)
        passed = int(sum(bool(d) for d in details))
        ok = stat == "pass" and passed == total
        retried = True
    # Indices (into base_input + plus_input) of the first failing tests; tests never reached because
    # of a crash/timeout are not listed. Used to build behavioural feedback ("f(x) returns y").
    fail_idx = [i for i, d in enumerate(details) if not d][:20]
    return {"passes": ok, "tests_passed": passed, "tests_total": total,
            "error": None if ok else ("timeout" if stat == "timeout" else "fail"),
            "fail_idx": fail_idx, "retried": retried}


def _call_worker(code, entry_point, args, q):
    """
    What:     Child-process body for call_once: exec code, call entry_point(*args), put repr in q.
    Why:      Isolated in a subprocess so a hanging/crashing mutant cannot affect the parent.
    Args:
        code: source; entry_point: name; args: positional args; q: multiprocessing queue.
    Returns:  None (result goes into q as ("ok", repr) or ("error", message)).
    Raises / side effects: executes code (only our own mutated canonical code is passed here).
    """
    import copy
    try:
        ns = {}
        exec(code, ns)
        out = ns[entry_point](*copy.deepcopy(args))
        q.put(("ok", repr(out)))
    except BaseException as e:  # noqa: BLE001 - we want to report any failure
        q.put(("error", f"{type(e).__name__}: {e}"[:200]))


def call_once(code: str, entry_point: str, args, timeout: float = 3.0) -> tuple:
    """
    What:     Run entry_point(*args) once in a subprocess and return (status, repr_of_output).
    Why:      Feedback templates quote concrete behaviour of buggy code ("returns 3, expected 2").
    Args:
        code: full source (incl. preamble); entry_point: name; args: list of positional args;
        timeout: seconds.
    Returns:  ("ok", repr) | ("error", message) | ("timeout", "").
    Raises / side effects: spawns one subprocess.
    Example:  call_once("def f(x): return x+1", "f", [1]) -> ("ok", "2")
    """
    import multiprocessing as mp
    q = mp.Queue()
    proc = mp.Process(target=_call_worker, args=(code, entry_point, args, q))
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        proc.kill()
        proc.join()
        return ("timeout", "")
    return q.get() if not q.empty() else ("error", "no output")


def _run_job(job: dict) -> dict:
    """
    What:     Unpack a job dict and call run_tests (top-level so it can be pickled for workers).
    Why:      Helper for run_many.
    Args:
        job: {"code", "problem_id", "entry_point", optional "preamble", "min_time_limit", "time_factor"}.
    Returns:  run_tests result dict.
    Raises / side effects: subprocess.
    """
    return run_tests(job["code"], job["problem_id"], job["entry_point"], job.get("preamble", ""),
                     min_time_limit=job.get("min_time_limit", MIN_TIME_LIMIT),
                     time_factor=job.get("time_factor", TIME_FACTOR))


def make_pool(n_workers: int = None) -> ProcessPoolExecutor:
    """
    What:     Create a reusable process pool for test execution (bank loaded before forking).
    Why:      run_eval must fork its workers BEFORE the model initialises CUDA (forking a process that
              holds a CUDA context can deadlock), then reuse the pool for every batch.
    Args:
        n_workers: worker count (default 75% of cores).
    Returns:  ProcessPoolExecutor.
    Raises / side effects: forks worker processes.
    """
    load_bank()
    return ProcessPoolExecutor(max_workers=n_workers or max(1, int(os.cpu_count() * 0.75)))


def submit_many(pool: ProcessPoolExecutor, jobs: list) -> list:
    """
    What:     Submit jobs to an existing pool without waiting; returns futures in job order.
    Why:      Lets run_eval test one batch on CPU while the GPU generates the next.
    Args:
        pool: from make_pool; jobs: job dicts (see _run_job).
    Returns:  list of concurrent.futures.Future.
    Raises / side effects: none until futures are awaited.
    """
    return [pool.submit(_run_job, j) for j in jobs]


def run_many(jobs: list, n_workers: int = None) -> list:
    """
    What:     Run many test jobs in parallel across CPU cores; results in input order.
    Why:      Mutant filtering tests thousands of candidates (brief Section 8: 10–20 min on 8–16 cores).
    Args:
        jobs:      list of job dicts (see _run_job).
        n_workers: worker processes (default: 75% of cores, leaving room for other users).
    Returns:  list of result dicts, same order as jobs.
    Raises / side effects: spawns worker processes, each of which spawns sandbox subprocesses.
    """
    load_bank()  # load before forking so workers inherit it instead of each reading the pickle
    n_workers = n_workers or max(1, int(os.cpu_count() * 0.75))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        return list(ex.map(_run_job, jobs, chunksize=1))
