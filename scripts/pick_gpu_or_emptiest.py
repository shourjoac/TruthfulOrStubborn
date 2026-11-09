"""
File:        scripts/pick_gpu_or_emptiest.py
Stage:       9 – Test-split evaluation (launcher helper)
Purpose:     Print the GPU a new job should use, following the user's Stage 9 instruction (2026-11-08):
             a completely free GPU if any (pick_free_gpu rules); otherwise the least-busy GPU (utilization,
             then memory) with >= 10 GB free memory, preferring GPUs not already running one of our jobs. Prints "<index> free" or
             "<index> shared"; exits 1 if nothing fits.
Inputs:      nvidia-smi; --exclude indices (GPUs our other jobs use).
Outputs:     stdout line.
Used by:     scripts/run_final_parallel.sh
Owner:       Both
Key invariants:
  - Never chooses a GPU with < 10 GB free.
  - A completely free GPU always wins over a shared one.
How to verify:
  - python scripts/pick_gpu_or_emptiest.py ; nvidia-smi
"""
import argparse
import subprocess
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from pick_free_gpu import pick_free_gpu  # noqa: E402


def main():
    """
    What:     Choose and print a GPU (see module docstring).
    Why:      Free GPUs first; the user allowed the emptiest shared GPU when none is free.
    Args:     --exclude: comma-separated indices to avoid when a shared GPU is needed.
    Returns:  None.  Raises / side effects: exit code 1 if no GPU has >= 10 GB free.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", default="")
    ex = {int(x) for x in ap.parse_args().exclude.split(",") if x}
    free = pick_free_gpu(exclude=tuple(ex))
    if free is not None:
        print(f"{free['index']} free")
        return
    # Utilization is spiky: average 5 samples 1 s apart; memory = the latest sample.
    import time
    util, mem = {}, {}
    for _ in range(5):
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                                       "--format=csv,noheader,nounits"], text=True)
        for line in out.strip().splitlines():
            i, used, tot, u = (int(x) for x in line.split(", "))
            util[i] = util.get(i, 0) + u / 5
            mem[i] = (used, tot)
        time.sleep(1)
    gpus = [(i in ex, round(util[i]), mem[i][0], i) for i in util if mem[i][1] - mem[i][0] >= 10_000]
    # order: not-ours first, then least busy (mean util), then least memory
    if not gpus:
        sys.exit(1)
    print(f"{min(gpus)[3]} shared")


if __name__ == "__main__":
    main()
