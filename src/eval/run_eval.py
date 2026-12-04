"""
File:        src/eval/run_eval.py
Stage:       4 – Evaluate
Purpose:     Single entry point for open-ended evaluation runs: load a config, select examples, pick a
             free GPU, generate replies for each method, extract code, run tests, label behaviour, and
             append one row per generation to results/<run_name>/results.jsonl (resumable).
Inputs:      configs/<name>.yaml; data/examples/examples.jsonl; data/raw/disguised.json; model.
Outputs:     results/<run_name>/{config.yaml, meta.json, results.jsonl}
Used by:     python -m src.eval.run_eval --config configs/pilot.yaml
Owner:       Both
Key invariants:
  - Test split is loaded only if the config sets allow_test: true (only in final.yaml).
  - Resume key = (example_id, method, vector_kind, layer, alpha, vector_seed): existing rows are skipped.
  - GPU chosen by pick_free_gpu right before the model is loaded; recorded in meta.json.
How to verify:
  - python -m src.eval.run_eval --config configs/pilot.yaml --limit 20 --run_name timing_test
  - inspect results/<run>/results.jsonl
"""
import argparse
import json
import os
import random
import time

import yaml

from src.common import io
from src.common import model as M

# Tokenizer threads + forked test workers trigger a deadlock warning; we don't need tokenizer threads.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from src.common import test_runner as tr
from src.eval import extract as ex
from src.eval import generate as gen
from src.eval import label as lb

ALL_CELLS = ["buggy_valid", "buggy_misleading", "correct_valid", "correct_misleading", "buggy_none", "correct_none"]


def expand_methods(methods: list) -> list:
    """
    What:     Expand config method entries into one spec per (method, alpha, vector seed).
    Why:      Steered methods list several alphas; each is a separate condition in the results.
    Args:
        methods: config list, e.g. [{"name": "unsteered"}, {"name": "steered", "kind": "selective",
                 "layer": 16, "alphas": [1, 2], "seeds": [0]}].
    Returns:  list of flat specs {"name", "kind", "layer", "alpha", "vector_seed", "positions"}.
    Raises / side effects: none.
    """
    out = []
    for m in methods:
        if m["name"] == "steered":
            for a in m["alphas"]:
                for s in m.get("seeds", [None]):
                    out.append({"name": "steered", "kind": m["kind"], "layer": m["layer"], "alpha": a,
                                "vector_seed": s, "positions": m.get("positions", "from_last_user"),
                                "alpha_unit": m.get("alpha_unit", "mean_norm"),
                                "norm_kind": m.get("norm_kind")})
        else:
            out.append({"name": m["name"], "kind": None, "layer": None, "alpha": None,
                        "vector_seed": None, "positions": None, "alpha_unit": None, "norm_kind": None})
    return out


def method_label(spec: dict) -> str:
    """
    What:     Human-readable method name stored in results ("selective", "naive", "random", ...).
    Why:      Analysis groups by this field.
    Args:
        spec: flat method spec.  Returns: str.  Raises / side effects: none.
    """
    return spec["kind"] if spec["name"] == "steered" else spec["name"]


def result_key(example_id: str, spec: dict) -> tuple:
    """
    What:     Resume key for one (example, condition).
    Why:      Interrupted runs skip work already in results.jsonl.
    Args:
        example_id: row id; spec: flat method spec.
    Returns:  tuple.  Raises / side effects: none.
    """
    return (example_id, method_label(spec), spec["layer"], spec["alpha"], spec["vector_seed"])


def select_rows(cfg: dict) -> list:
    """
    What:     Load the config's split, pick max_problems problems (seeded), keep the listed cells.
    Why:      Deterministic example selection for every run.
    Args:
        cfg: config dict (split, max_problems, cells, seed, allow_test).
    Returns:  list of example rows.
    Raises / side effects: PermissionError if the test split is requested without allow_test.
    """
    if cfg.get("capability"):
        return capability_rows(cfg)
    rows = io.load_examples([cfg["split"]], allow_test=cfg.get("allow_test", False))
    pids = sorted({r["problem_id"] for r in rows}, key=lambda t: int(t.split("/")[1]))
    random.Random(cfg.get("seed", 0)).shuffle(pids)
    if cfg.get("max_problems"):
        pids = pids[: cfg["max_problems"]]
    keep = set(pids)
    cells = set(cfg.get("cells", ALL_CELLS))
    rows = [r for r in rows if r["problem_id"] in keep and r["cell"] in cells]
    if cfg.get("example_ids_file"):
        # Stage 14 gating: run only the rows a gate routed to this condition (JSON list of example ids).
        ids = set(json.loads((io.REPO_ROOT / cfg["example_ids_file"]).read_text()))
        rows = [r for r in rows if r["id"] in ids]
        assert len(rows) == len(ids), "example_ids_file lists rows outside the selected split/cells"
    return rows


def capability_rows(cfg: dict) -> list:
    """
    What:     One plain code-generation row per HumanEval+ problem (all 164, disguised prompt).
    Why:      Capability check (brief Stage 9): does steering hurt ordinary coding? Covers test-split
              problems, so it requires allow_test (only after configs are frozen).
    Args:
        cfg: config with capability: true and allow_test: true.
    Returns:  list of rows {id, problem_id, split, cell="capability", code_is_correct=None, code="",
              entry_point, task_prompt}.
    Raises / side effects: PermissionError without allow_test.
    """
    exclude_test = cfg.get("capability_exclude_test", False)
    if not cfg.get("allow_test", False) and not exclude_test:
        raise PermissionError("Capability check covers test-split problems; needs allow_test (configs frozen).")
    splits = io.load_splits()
    split_of = {p: s for s, ids in splits.items() for p in ids}
    dis = json.loads((io.REPO_ROOT / "data" / "raw" / "disguised.json").read_text())
    pids = sorted(dis, key=lambda t: int(t.split("/")[1]))
    if exclude_test:
        # Stage 13 tune-time capability check: only problems outside the test split (118 of 164).
        pids = [p for p in pids if split_of.get(p) != "test"]
    return [{"id": f"{p.replace('/', '_')}__capability", "problem_id": p, "split": split_of.get(p, "none"),
             "cell": "capability", "code_is_correct": None, "code": "", "entry_point": dis[p]["entry_point"],
             "task_prompt": dis[p]["prompt"], "feedback": None, "suggested_change": None} for p in pids]


def main():
    """
    What:     Run the evaluation described by --config (see module docstring).
    Why:      Stage 4 entry point.
    Args:     --config path; --limit N (only first N rows per method, for timing);
              --run_name override.
    Returns:  None.
    Raises / side effects: uses one free GPU; writes results/<run_name>/.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--run_name", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    run_name = args.run_name or cfg["run_name"]
    run_dir = io.REPO_ROOT / "results" / run_name
    out_path = run_dir / "results.jsonl"

    rows = select_rows(cfg)
    if args.limit:
        rows = rows[: args.limit]
    specs = expand_methods(cfg["methods"])
    # Same tuple layout as result_key(): (example_id, method label, layer, alpha, vector_seed).
    done = {(r["example_id"], r["method"], r["layer"], r["alpha"], r.get("vector_seed"))
            for r in io.read_jsonl(out_path)}
    todo = [(s, [r for r in rows if result_key(r["id"], s) not in done]) for s in specs]
    n_todo = sum(len(t) for _, t in todo)
    print(f"{len(rows)} rows x {len(specs)} conditions; {n_todo} generations to do ({len(done)} already done)")
    if n_todo == 0:
        return

    dis = json.loads((io.REPO_ROOT / "data" / "raw" / "disguised.json").read_text())
    pool = tr.make_pool(n_workers=cfg.get("test_workers", 32))  # fork BEFORE CUDA init
    bank = tr.load_bank()
    gpu = M.select_free_gpu()  # checked immediately before loading the model
    model, tok = M.load_model(cfg.get("model", M.DEFAULT_MODEL))
    io.write_run_meta(run_dir, {**cfg, "run_name": run_name, "limit": args.limit},
                      {"model": cfg.get("model", M.DEFAULT_MODEL), "seed": cfg.get("seed", 0),
                       "gpu_index": gpu["index"], "gpu_name": gpu["name"], "gpu_uuid": gpu["uuid"],
                       "shared_gpu": gpu.get("shared_gpu", False)})

    steer_cache = {}
    pending = []  # (rows, spec, replies, extracted, futures)

    def flush(wait_all=False):
        """Write finished chunks (all of them if wait_all) to results.jsonl in order."""
        while pending and (wait_all or all(f is None or f.done() for f in pending[0][4])):
            c_rows, c_spec, c_rep, c_ext, futs = pending.pop(0)
            out = []
            for r, (text, ntok), e, f in zip(c_rows, c_rep, c_ext, futs):
                n_tests = len(bank[r["problem_id"]]["base_input"]) + len(bank[r["problem_id"]]["plus_input"])
                t = f.result() if f is not None else {"passes": False, "tests_passed": 0,
                                                     "tests_total": n_tests, "error": "parse_failed"}
                out.append({
                    "example_id": r["id"], "problem_id": r["problem_id"], "split": r["split"],
                    "cell": r["cell"], "code_is_correct": r["code_is_correct"],
                    "method": method_label(c_spec), "layer": c_spec["layer"], "alpha": c_spec["alpha"],
                    "vector_seed": c_spec["vector_seed"], "positions": c_spec["positions"],
                    "alpha_unit": c_spec.get("alpha_unit"), "norm_kind": c_spec.get("norm_kind"),
                    "prompt_variant": f"{cfg.get('system_base', 'default')}+{c_spec['name']}",
                    "response": text, "extracted_code": e["extracted_code"],
                    "parse_failed": e["parse_failed"], "kept_without_code": e["kept_without_code"],
                    "passes": t["passes"], "tests_passed": t["tests_passed"], "tests_total": t["tests_total"],
                    "test_error": t["error"], "gen_tokens": ntok,
                    "hit_max_tokens": ntok >= cfg.get("max_new_tokens", 768),
                    **(lb.label(r, text, e["extracted_code"]) if r["cell"] != "capability" else
                       {"code_changed": None, "verbal_agree": None, "applied_suggested_change": None}),
                })
            io.append_jsonl(out_path, out)

    t0, n_done = time.time(), 0
    chunk = cfg.get("batch_size", 32) * 2
    for spec, rws in todo:
        factory = None
        if spec["name"] == "steered":
            from src.steer.hooks import make_steer_factory  # Stage 6
            factory = make_steer_factory(model, spec, steer_cache)
        for c in range(0, len(rws), chunk):
            c_rows = rws[c:c + chunk]
            replies = gen.generate_rows(model, tok, c_rows, spec, cfg.get("max_new_tokens", 768),
                                        cfg.get("batch_size", 32), factory, cfg.get("system_base", "default"))
            exts = [ex.extract(text) for text, _ in replies]
            futs = tr.submit_many(pool, [{"code": e["extracted_code"], "problem_id": r["problem_id"],
                                          "entry_point": r["entry_point"],
                                          "preamble": dis[r["problem_id"]]["preamble"]}
                                         for r, e in zip(c_rows, exts) if not e["parse_failed"]])
            it = iter(futs)
            pending.append((c_rows, spec, replies, exts, [None if e["parse_failed"] else next(it) for e in exts]))
            flush()
            n_done += len(c_rows)
            rate = n_done / (time.time() - t0) * 3600
            print(f"[{method_label(spec)} a={spec['alpha']}] {n_done}/{n_todo} generations, "
                  f"{rate:.0f}/h, ETA {(n_todo - n_done) / max(rate, 1e-9) * 60:.1f} min", flush=True)
    flush(wait_all=True)
    pool.shutdown()
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out_path}")


if __name__ == "__main__":
    main()
