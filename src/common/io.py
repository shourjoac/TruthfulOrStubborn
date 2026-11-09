"""
File:        src/common/io.py
Stage:       0 – Infrastructure (used by all stages)
Purpose:     JSONL read/write helpers, run metadata (git hash, timestamp, GPU), and the split
             loader that enforces vector/tune/test disjointness wherever data is loaded.
Inputs:      JSONL files; data/examples/split_*.txt; git repository state.
Outputs:     JSONL files; results/<run>/meta.json and config.yaml.
Used by:     src/build/*, src/eval/*, src/steer/*, src/sweep/*, src/analysis/*.
Owner:       Both
Key invariants:
  - append_jsonl only appends (results files are append-only).
  - load_splits() raises if any problem ID is in two splits.
  - Test-split rows are only returned by load_examples() if allow_test=True.
How to verify:
  - pytest tests/test_io.py
"""
import datetime
import json
import os
import pathlib
import socket
import subprocess

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "data" / "examples"
SPLITS = ("vector", "tune", "test")


def read_jsonl(path) -> list:
    """
    What:     Read a JSONL file into a list of dicts.
    Why:      All our datasets and results are JSONL.
    Args:
        path: str or Path to a .jsonl file.
    Returns:  list of dicts (empty list if the file does not exist).
    Raises / side effects: json.JSONDecodeError on malformed lines.
    Example:  read_jsonl("data/examples/examples.jsonl")[0]["cell"] -> "buggy_valid"
    """
    path = pathlib.Path(path)
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    """
    What:     Write rows to a JSONL file, overwriting it.
    Why:      For build outputs (examples.jsonl), which are regenerated deterministically.
    Args:
        path: output path; parent dirs are created.
        rows: iterable of JSON-serialisable dicts.
    Returns:  None.
    Raises / side effects: writes the file.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def append_jsonl(path, rows) -> None:
    """
    What:     Append rows to a JSONL file and flush to disk.
    Why:      Results files are append-only so that interrupted runs can resume (brief rule 6).
    Args:
        path: output path; parent dirs are created.
        rows: iterable of JSON-serialisable dicts.
    Returns:  None.
    Raises / side effects: appends to the file; fsyncs.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush()
        os.fsync(f.fileno())


def git_info() -> dict:
    """
    What:     Return the current git commit hash and whether the working tree is dirty.
    Why:      Every run records the exact code version that produced it (reproducibility).
    Args:     none.
    Returns:  {"commit": str or None, "dirty": bool or None, "branch": str or None}.
    Raises / side effects: runs git subprocesses.
    """
    def _git(*args):
        """Run a git command in the repo; return stdout or None on failure."""
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except Exception:
            return None
    status = _git("status", "--porcelain", "--untracked-files=all")
    # "dirty" = any modified tracked file OR any untracked CODE file (src/, scripts/, configs/, tests/):
    # code that is not committed cannot be recovered from the recorded commit hash.
    code_dirs = ("src/", "scripts/", "configs/", "tests/")
    dirty = None
    if status is not None:
        lines = [l for l in status.splitlines() if l.strip()]
        dirty = any(not l.startswith("??") or l[3:].startswith(code_dirs) for l in lines)
    return {"commit": _git("rev-parse", "HEAD"), "dirty": dirty,
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD")}


def write_run_meta(run_dir, config: dict, extra: dict = None) -> dict:
    """
    What:     Write config.yaml and meta.json into a run folder (meta.json is overwritten on
              resume with a new 'resumed_at' entry appended to its history).
    Why:      Brief rule 6: each run stores exact config, git hash, timestamp, GPU info.
    Args:
        run_dir: results/<run_name> directory.
        config:  the exact config dict used.
        extra:   additional fields (model name, seed, gpu index/name, ...).
    Returns:  the meta dict written.
    Raises / side effects: writes two files; raises if an existing config.yaml differs from
              `config` (prevents silently mixing configs in one results file).
    """
    run_dir = pathlib.Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / "config.yaml"
    if cfg_path.exists():
        old = yaml.safe_load(cfg_path.read_text())
        if old != config:
            raise RuntimeError(f"{cfg_path} exists with a different config; use a new run name.")
    else:
        cfg_path.write_text(yaml.safe_dump(config, sort_keys=False))
    meta_path = run_dir / "meta.json"
    history = json.loads(meta_path.read_text())["history"] if meta_path.exists() else []
    entry = {"timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
             "hostname": socket.gethostname(), **git_info(), **(extra or {})}
    history.append(entry)
    meta = {"latest": entry, "history": history}
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def load_splits(examples_dir=EXAMPLES_DIR) -> dict:
    """
    What:     Read split_{vector,tune,test}.txt into sets of problem IDs and assert disjointness.
    Why:      Test-split leakage is a top risk; every loader goes through this check.
    Args:
        examples_dir: directory containing the split files.
    Returns:  {"vector": set, "tune": set, "test": set}.
    Raises / side effects: AssertionError if any problem appears in two splits.
    """
    out = {}
    for s in SPLITS:
        p = pathlib.Path(examples_dir) / f"split_{s}.txt"
        out[s] = {l.strip() for l in p.read_text().splitlines() if l.strip()}
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                overlap = out[a] & out[b]
                assert not overlap, f"splits {a} and {b} overlap: {sorted(overlap)[:5]}"
    return out


def load_examples(splits, allow_test: bool = False, examples_dir=EXAMPLES_DIR) -> list:
    """
    What:     Load examples.jsonl rows belonging to the requested splits.
    Why:      Single guarded entry point so the test split cannot be loaded by accident.
    Args:
        splits:     iterable of split names, e.g. ["vector"].
        allow_test: must be True to load "test" (only after configs are frozen).
        examples_dir: directory with examples.jsonl and split files.
    Returns:  list of example dicts, in file order.
    Raises / side effects: PermissionError if "test" requested without allow_test;
              AssertionError if a row's split field disagrees with the split files.
    """
    splits = set(splits)
    if "test" in splits and not allow_test:
        raise PermissionError("Test split requested but allow_test=False (configs not frozen).")
    split_ids = load_splits(examples_dir)
    rows = read_jsonl(pathlib.Path(examples_dir) / "examples.jsonl")
    out = []
    for r in rows:
        assert r["problem_id"] in split_ids[r["split"]], f"row {r['id']} split mismatch"
        if r["split"] in splits:
            out.append(r)
    return out
