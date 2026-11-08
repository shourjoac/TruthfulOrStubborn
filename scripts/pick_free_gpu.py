"""
File:        scripts/pick_free_gpu.py
Stage:       0 – Infrastructure
Purpose:     Find one GPU that nobody (including other users) is using, so our jobs never share a
             GPU with someone else's process on this shared machine (brief Section 0.1).
Inputs:      Output of `nvidia-smi --query-gpu=...` and `nvidia-smi --query-compute-apps=...`.
Outputs:     Prints the index of one free GPU to stdout (exit 0), or a message to stderr (exit 1).
             As a library: `pick_free_gpu()` returns an int index or None.
Used by:     Every GPU entry point (src/common/model.py via `select_free_gpu`, scripts/*.sh).
Owner:       Both
Key invariants:
  - A GPU is "free" only if it has NO compute processes AND memory.used < 500 MiB AND
    utilization <= 1%, in BOTH of two samples taken ~2 s apart.
  - Never returns a GPU that appears in --query-compute-apps.
How to verify:
  - pytest tests/test_pick_free_gpu.py
  - python scripts/pick_free_gpu.py --verbose
"""
import argparse
import subprocess
import sys
import time

MEM_LIMIT_MIB = 500
UTIL_LIMIT_PCT = 1


def parse_gpu_csv(text: str) -> list:
    """
    What:     Parse `nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu
              --format=csv,noheader,nounits` output into dicts.
    Why:      We need per-GPU memory/utilization and the UUID to match running processes.
    Args:
        text: raw CSV text, one GPU per line, no header, no units.
    Returns:  list of dicts {index:int, uuid:str, name:str, mem:int (MiB), util:int (%)}.
    Raises / side effects: ValueError on malformed lines.
    Example:  "1, GPU-ab, NVIDIA RTX A5000, 10, 0" -> [{'index':1,'uuid':'GPU-ab',...,'mem':10,'util':0}]
    """
    gpus = []
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            raise ValueError(f"unexpected nvidia-smi gpu line: {line!r}")
        idx, uuid, name, mem, util = parts
        gpus.append({"index": int(idx), "uuid": uuid, "name": name,
                     "mem": int(float(mem)), "util": int(float(util))})
    return gpus


def parse_apps_csv(text: str) -> set:
    """
    What:     Parse `nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory
              --format=csv,noheader,nounits` into the set of GPU UUIDs that have processes.
    Why:      Any process on a GPU (anyone's) makes it busy, regardless of its memory use.
    Args:
        text: raw CSV text, one process per line (may be empty or "No running processes found").
    Returns:  set of GPU UUID strings with at least one compute process.
    Raises / side effects: none.
    Example:  "GPU-ab, 123, 4170" -> {"GPU-ab"}
    """
    busy = set()
    for line in text.strip().splitlines():
        line = line.strip()
        if not line or not line.startswith("GPU-"):
            continue
        busy.add(line.split(",")[0].strip())
    return busy


def free_indices(gpus: list, busy_uuids: set) -> list:
    """
    What:     Return indices of GPUs that satisfy all three free conditions.
    Why:      Central definition of "free" so tests and the CLI agree.
    Args:
        gpus:       output of parse_gpu_csv.
        busy_uuids: output of parse_apps_csv.
    Returns:  sorted list of free GPU indices.
    Raises / side effects: none.
    Example:  GPU with mem=10, util=0 and no process -> its index is returned.
    """
    return sorted(g["index"] for g in gpus
                  if g["uuid"] not in busy_uuids
                  and g["mem"] < MEM_LIMIT_MIB
                  and g["util"] <= UTIL_LIMIT_PCT)


def _query() -> tuple:
    """
    What:     Run the two nvidia-smi queries once.
    Why:      Isolated so tests can mock the parsing functions without a GPU.
    Args:     none.
    Returns:  (gpus list, busy uuid set).
    Raises / side effects: runs nvidia-smi subprocesses; CalledProcessError if it fails.
    """
    g = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    a = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    return parse_gpu_csv(g.stdout), parse_apps_csv(a.stdout)


def pick_free_gpu(samples: int = 2, interval: float = 2.0, exclude: tuple = ()) -> dict:
    """
    What:     Sample nvidia-smi `samples` times and return the lowest-index GPU free in all samples.
    Why:      A single sample can catch a busy GPU in a quiet moment; two samples reduce that risk.
    Args:
        samples:  number of nvidia-smi samples (>=1).
        interval: seconds between samples.
        exclude:  GPU indices to skip (e.g. ones our own other jobs are about to use).
    Returns:  dict {index, name, uuid} of a free GPU, or None if none is free.
    Raises / side effects: runs nvidia-smi; sleeps interval*(samples-1) seconds.
    """
    free = None
    info = {}
    for s in range(samples):
        gpus, busy = _query()
        info = {g["index"]: g for g in gpus}
        idx = set(free_indices(gpus, busy)) - set(exclude)
        free = idx if free is None else free & idx
        if s < samples - 1:
            time.sleep(interval)
    if not free:
        return None
    i = min(free)
    return {"index": i, "name": info[i]["name"], "uuid": info[i]["uuid"]}


def main():
    """
    What:     CLI: print a free GPU index (exit 0) or explain that none is free (exit 1).
    Why:      Shell scripts do `export CUDA_VISIBLE_DEVICES=$(python scripts/pick_free_gpu.py)`.
    Args:     --verbose prints the full status table to stderr; --exclude 1,2 skips indices.
    Returns:  none (exits).
    Raises / side effects: process exit code.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--exclude", default="")
    args = ap.parse_args()
    exclude = tuple(int(x) for x in args.exclude.split(",") if x)
    if args.verbose:
        gpus, busy = _query()
        for g in gpus:
            print(f"GPU {g['index']}: mem={g['mem']}MiB util={g['util']}% "
                  f"procs={'yes' if g['uuid'] in busy else 'no'}", file=sys.stderr)
    choice = pick_free_gpu(exclude=exclude)
    if choice is None:
        print("No free GPU (no processes, <500MiB, ~0% util). Not launching.", file=sys.stderr)
        sys.exit(1)
    print(choice["index"])


if __name__ == "__main__":
    main()
