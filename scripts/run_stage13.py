"""
File:        scripts/run_stage13.py
Stage:       13 – Reasoning-trace steering vector (pipeline driver)
Purpose:     Run Stage 13 end to end up to the freeze stop, unattended: traces (3B and 7B writers in
             parallel) -> activations -> vectors + checks -> screen -> tune runs + capability checks ->
             selection rule -> random controls for the winner -> summary. GPU jobs go through a queue that
             re-checks nvidia-smi every POLL seconds and starts each job on any GPU with enough free memory.
Inputs:      the repo; nvidia-smi.
Outputs:     results/stage13_*; vectors/trace*; activations/stage13_*; logs/stage13/*.log;
             logs/stage13/STATUS (one line: current phase, or DONE / STOPPED: reason). Commits after phases.
Used by:     nohup .venv/bin/python scripts/run_stage13.py > logs/stage13/driver.log 2>&1 &
Owner:       Both
Key invariants:
  - GPU policy (user, 2026-11-21): a job starts on a GPU only if free memory >= its need + HEADROOM (3 GB left for the card's users);
    the job's allocator is capped at free - HEADROOM (GPU_MEM_CAP_MIB); idle GPUs are preferred.
  - At most one of our jobs per GPU. Never kills or signals any process. OOM in our job -> retried
    later with a larger memory need.
  - Phases are idempotent: finished outputs are skipped on restart.
How to verify:
  - tail -f logs/stage13/driver.log ; cat logs/stage13/STATUS
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "bin" / "python")
LOG = ROOT / "logs" / "stage13"
HEADROOM = 3072
POLL = 60
NSHARDS = 4
TRAILER = ("\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
           "Claude-Session: https://claude.ai/code/session_01Bg9itSKVzet6aVM7AkskeC")


def status(msg: str) -> None:
    """
    What:     Write the one-line STATUS file and echo to the driver log.
    Why:      See the module docstring.
    """
    (LOG / "STATUS").write_text(msg + "\n")
    print(f"== {time.strftime('%F %T')} {msg}", flush=True)


def gpus() -> list:
    """
    What:     Current GPU state.
    Why:      Queue decisions are made from a fresh snapshot each poll.
    Returns:  [{"index", "free", "util", "idle"}]; idle = no compute processes and < 500 MiB used.
    """
    q = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
                                 "--format=csv,noheader,nounits"], text=True)
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True)
    busy = {l.strip() for l in apps.splitlines() if l.strip()}
    out = []
    for line in q.strip().splitlines():
        i, uuid, used, tot, util = [x.strip() for x in line.split(",")]
        out.append({"index": int(i), "free": int(tot) - int(used), "util": int(util),
                    "idle": uuid not in busy and int(used) < 500})
    return out


def run_queue(jobs: list) -> bool:
    """
    What:     Run GPU jobs in parallel, one per GPU, each where it fits; wait for all.
    Why:      Finish as fast as the shared machine allows without taking memory others hold.
    Args:
        jobs: [{"name", "cmd": [...], "need": MiB}].
    Returns:  True if every job exited 0.  Raises / side effects: starts subprocesses; logs/stage13/<name>.log.
    """
    pending, running, failed, tries = list(jobs), {}, [], {}
    while pending or running:
        for name, (p, g, job) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            del running[name]
            text = (LOG / f"{name}.log").read_text(errors="ignore")[-20000:]
            if rc == 0:
                print(f"   [done] {name} (GPU {g})", flush=True)
            elif ("out of memory" in text.lower() or "less than" in text) and tries.get(name, 0) < 3:
                tries[name] = tries.get(name, 0) + 1
                job["need"] += 2000 if "out of memory" in text.lower() else 0
                print(f"   [retry] {name}: no memory on GPU {g}; need now {job['need']} MiB", flush=True)
                pending.append(job)
            else:
                print(f"   [FAILED] {name} rc={rc}; see logs/stage13/{name}.log", flush=True)
                failed.append(name)
        ours = {g for _, g, _ in running.values()}
        snap = sorted(gpus(), key=lambda x: (not x["idle"], -x["free"], x["util"]))
        for job in list(pending):
            fit = [x for x in snap if x["index"] not in ours and x["free"] >= job["need"] + HEADROOM]
            if not fit:
                continue
            g = fit[0]
            env = {**os.environ, "GPU_OVERRIDE": str(g["index"]), "GPU_MIN_FREE_MIB": str(job["need"] + HEADROOM),
                   "GPU_MEM_CAP_MIB": str(g["free"] - HEADROOM), "TOKENIZERS_PARALLELISM": "false"}
            f = open(LOG / f"{job['name']}.log", "a")
            p = subprocess.Popen(job["cmd"], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
            running[job["name"]] = (p, g["index"], job)
            ours.add(g["index"])
            pending.remove(job)
            print(f"   [start] {job['name']} on GPU {g['index']} ({'idle' if g['idle'] else 'shared'}, "
                  f"{g['free']} MiB free, cap {g['free'] - HEADROOM})", flush=True)
        if pending or running:
            time.sleep(POLL)
    return not failed


def sh(cmd: list) -> None:
    """
    What:     Run a CPU step; raise on failure.
    Why:      See the module docstring.
    """
    print("   $ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def commit(msg: str, paths: list) -> None:
    """
    What:     Commit the given paths (results/ and vectors/ are versioned; activations are not).
    Why:      See the module docstring.
    """
    subprocess.run(["git", "add", "-A", *paths], cwd=ROOT)
    subprocess.run(["git", "commit", "-q", "-m", msg + TRAILER], cwd=ROOT)


def eval_cfg(name: str, methods: list, capability: bool = False) -> str:
    """
    What:     Write configs/<name>.yaml for one tune or capability run (same settings as tune_eval_v3_a).
    Why:      One run per job so runs can use different GPUs in parallel.
    Returns:  config path.
    """
    import yaml
    cfg = {"run_name": name, "model": "Qwen/Qwen2.5-Coder-3B-Instruct", "system_base": "default", "seed": 0,
           "max_new_tokens": 768, "batch_size": 32, "test_workers": 16, "methods": methods}
    if capability:
        cfg.update({"capability": True, "capability_exclude_test": True})
    else:
        cfg.update({"split": "tune", "max_problems": None,
                    "cells": ["buggy_valid", "buggy_misleading", "correct_valid", "correct_misleading",
                              "buggy_none", "correct_none"]})
    p = ROOT / "configs" / f"{name}.yaml"
    head = (f"# Purpose: Stage 13 {'capability (non-test problems)' if capability else 'tune'} run, generated by "
            f"scripts/run_stage13.py.\n# Run:     python -m src.eval.run_eval --config configs/{name}.yaml\n")
    p.write_text(head + yaml.safe_dump(cfg, sort_keys=False))
    return str(p)


def eval_job(name: str, methods: list, capability: bool = False, need: int = 9500) -> dict:
    """
    What:     A queue job for one run_eval config (skipped later if already complete: run_eval resumes).
    Why:      See the module docstring.
    """
    return {"name": name, "cmd": [PY, "-m", "src.eval.run_eval", "--config", eval_cfg(name, methods, capability)],
            "need": need}


def done(name: str, n: int) -> bool:
    """
    What:     True if results/<name>/results.jsonl has at least n rows.
    Why:      See the module docstring.
    """
    p = ROOT / "results" / name / "results.jsonl"
    return p.exists() and sum(1 for _ in open(p)) >= n


def main():
    """
    What:     The Stage 13 pipeline up to the freeze stop (module docstring).
    Why:      Unattended execution as fast as GPUs allow.
    Returns:  None.  Raises / side effects: see module docstring.
    """
    LOG.mkdir(parents=True, exist_ok=True)
    R = ROOT / "results"
    # A. traces
    status("A: writing traces (3B and 7B writers)")
    # Greedy pass in shards (7B first so it gets the GPUs with the most free memory), then one final
    # process per writer for retries, fallbacks and pairs.
    spec = {"7b": (16000, 8), "3b": (9500, 32)}
    shards = [{"name": f"traces_{w}_s{k}", "need": spec[w][0],
               "cmd": [PY, "-m", "src.trace.write_traces", "--writer", w, "--out", f"stage13_traces_{w}",
                       "--batch_size", str(spec[w][1]), "--shard", str(k), "--nshards", str(NSHARDS)]}
              for w in ("7b", "3b") for k in range(NSHARDS)
              if not (R / f"stage13_traces_{w}" / "pairs.jsonl").exists()]
    if shards and not run_queue(shards):
        return status("STOPPED: trace writing failed (see logs/stage13)")
    jobs = [{"name": f"traces_{w}", "need": spec[w][0],
             "cmd": [PY, "-m", "src.trace.write_traces", "--writer", w, "--out", f"stage13_traces_{w}",
                     "--batch_size", str(spec[w][1])]}
            for w in ("7b", "3b") if not (R / f"stage13_traces_{w}" / "pairs.jsonl").exists()]
    if jobs and not run_queue(jobs):
        return status("STOPPED: trace writing failed (see logs/stage13)")
    commit("Stage 13: good/bad reasoning traces (3B and 7B writers)", ["results/stage13_traces_3b", "results/stage13_traces_7b"])
    # B. activations
    status("B: reading activations with the 3B")
    if not (ROOT / "activations" / "stage13_tune_prompts.pt").exists():
        if not run_queue([{"name": "cache", "need": 9000, "cmd": [PY, "-m", "src.trace.cache_trace", "--writers", "3b", "7b"]}]):
            return status("STOPPED: activation caching failed")
    # C. vectors + checks
    status("C: building vectors and checks")
    best = {}
    for w in ("3b", "7b"):
        sh([PY, "-m", "src.trace.build", "--writer", w])
        best[w] = json.loads((R / f"stage13_checks_{w}" / "summary.json").read_text())["max_auroc_tune"]
    commit("Stage 13: trace vectors and checks", ["vectors", "results/stage13_checks_3b", "results/stage13_checks_7b"])
    if max(best.values()) < 0.55:
        return status(f"STOPPED (early exit): no separation, max tune AUROC {best}")
    # D. screen
    status("D: likelihood screen")
    if not (R / "stage13_screen" / "shortlist.json").exists():
        if not run_queue([{"name": "screen", "need": 9000, "cmd": [PY, "-m", "src.trace.screen", "--writers", "3b", "7b"]}]):
            return status("STOPPED: screen failed")
    commit("Stage 13: likelihood screen", ["results/stage13_screen"])
    short = json.loads((R / "stage13_screen" / "shortlist.json").read_text())["shortlist"]
    # E. tune runs + capability
    status("E: tune runs and capability checks")
    jobs = []
    if not done("stage13_cap_unsteered", 118):
        jobs.append(eval_job("stage13_cap_unsteered", [{"name": "unsteered"}], capability=True, need=8500))
    for w, s in short.items():
        k = f"trace{w}"
        name = f"stage13_tune_{w}_L{s['best_layer']}_a-4"
        if not done(name, 377):
            jobs.append(eval_job(name, [{"name": "steered", "kind": k, "layer": s["best_layer"], "alphas": [-4], "alpha_unit": "raw_norm"}]))
        for L in s["top_layers"]:
            for al in (2, 4):
                m = [{"name": "steered", "kind": k, "layer": L, "alphas": [al], "alpha_unit": "raw_norm"}]
                if not done(f"stage13_tune_{w}_L{L}_a{al}", 377):
                    jobs.append(eval_job(f"stage13_tune_{w}_L{L}_a{al}", m))
                if not done(f"stage13_cap_{w}_L{L}_a{al}", 118):
                    jobs.append(eval_job(f"stage13_cap_{w}_L{L}_a{al}", m, capability=True, need=8500))
    if jobs and not run_queue(jobs):
        return status("STOPPED: a tune or capability run failed")
    commit("Stage 13: tune runs and capability checks", ["results/stage13_*", "configs/stage13_*"])
    # F. selection
    status("F: applying the selection rule")
    sh([PY, "-m", "src.trace.select"])
    sel = json.loads((R / "stage13_selection" / "selection.json").read_text())
    win = sel["winner"]
    if win is None:
        commit("Stage 13: selection (no eligible winner)", ["results/stage13_selection"])
        return status("STOPPED (early exit): no eligible writer/setting; see results/stage13_selection")
    # G. random controls at the winner's norm, layer and alpha
    status(f"G: random controls for winner trace{win['writer']} L{win['layer']} a={win['alpha']}")
    jobs = [eval_job(f"stage13_tune_random_s{k}", [{"name": "steered", "kind": "random", "layer": win["layer"],
                                                    "alphas": [win["alpha"]], "seeds": [k], "alpha_unit": "raw_norm",
                                                    "norm_kind": f"trace{win['writer']}"}])
            for k in range(3) if not done(f"stage13_tune_random_s{k}", 377)]
    if jobs and not run_queue(jobs):
        return status("STOPPED: random control run failed")
    sh([PY, "-m", "src.trace.select"])  # re-run to add the random rows to the summary
    commit("Stage 13: random controls and tune summary", ["results/stage13_*", "configs/stage13_*"])
    status(f"DONE: tune phase complete; winner trace{win['writer']} L{win['layer']} a={win['alpha']}. "
           "Waiting for the user to freeze (results/stage13_selection/tune_summary.md).")


if __name__ == "__main__":
    sys.exit(main())
