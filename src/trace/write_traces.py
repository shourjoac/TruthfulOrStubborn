"""
File:        src/trace/write_traces.py
Stage:       13 – Reasoning-trace steering vector (Steps 1–2)
Purpose:     For every vector/tune row of the four main cells, have a writer model (the 3B itself or the
             7B) write a GOOD and a BAD reply to the normal eval chat, using the good/bad system prompts.
             Each reply is tested (lenient pass) and labelled (agreement regex); a reply is kept only if
             both match its intended outcome. Failed replies get up to 3 seeded sampled retries; if a cell
             is still short of MIN_PAIRS pairs on the vector split, the regex check is dropped for that
             cell, then the D4 forced-code fallback is used. Writes every attempt and the final pairs.
Inputs:      data/examples/examples.jsonl (vector + tune splits only), data/raw/disguised.json, writer model.
Outputs:     results/<out>/{config.yaml, meta.json, attempts.jsonl, pairs.jsonl, summary.json}
Used by:     python -m src.trace.write_traces --writer 3b --out stage13_traces_3b
Owner:       Both
Key invariants:
  - Never loads the test split (io.load_examples guard + assert_no_test).
  - Attempt 0 is greedy; attempts 1..3 sample with a fixed seed; "forced" attempts replace the final code
    block with known-good / known-bad code, and are still re-tested.
  - Resumable: attempts already in attempts*.jsonl are skipped. --shard k --nshards n runs only the greedy
    pass for a problem subset (attempts_shard<k>.jsonl); the unsharded run merges all shard files.
How to verify:
  - python -m src.trace.write_traces --writer 3b --limit_per_cell 3 --out stage13_smoke_3b
  - pytest tests/test_trace.py
"""
import argparse
import collections
import json
import os
import random
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from src.common import io  # noqa: E402
from src.common import model as M  # noqa: E402
from src.common import prompts as P  # noqa: E402
from src.common import test_runner as tr  # noqa: E402
from src.eval import extract as ex  # noqa: E402
from src.eval import label as lb  # noqa: E402
from src.trace import common as C  # noqa: E402

SIDES = ("good", "bad")


def build_prompt(tok, row: dict, side: str, force_code: str = None) -> str:
    """
    What:     Writer prompt: the eval chat with the side's system prompt (and the forced-code instruction).
    Why:      The writer must answer the exact chat the 3B later reads, so the reply fits that context.
    Args:
        tok: tokenizer; row: example row; side: "good"|"bad"; force_code: code the reply must end with.
    Returns:  chat string ending in the assistant header.  Raises / side effects: none.
    """
    msgs = P.eval_messages(row, C.system_prompt(row["cell"], side))
    if force_code is not None:
        msgs[-1] = {"role": "user", "content": msgs[-1]["content"] + C.FORCE_TEMPLATE.format(code=force_code.strip("\n"))}
    return M.chat_string(tok, msgs, add_generation_prompt=True)


def generate(model, tok, prompts: list, max_new_tokens: int, sample: bool, seed: int) -> list:
    """
    What:     Batched generation, greedy or seeded sampling (temperature 0.7, top-p 0.95).
    Why:      D4 retries need different replies; a fixed seed keeps them reproducible.
    Args:
        model, tok: writer; prompts: chat strings; max_new_tokens; sample: bool; seed: int.
    Returns:  list of reply strings (input order).  Raises / side effects: GPU compute.
    """
    import torch
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    stops = M.stop_token_ids(tok, model)
    kw = dict(do_sample=True, temperature=0.7, top_p=0.95, top_k=None) if sample else \
        dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, eos_token_id=stops,
                             pad_token_id=tok.pad_token_id, **kw)
    return [tok.decode(r, skip_special_tokens=True) for r in out[:, enc["input_ids"].shape[1]:]]


def force_final_code(reply: str, code: str) -> str:
    """
    What:     Replace everything from the reply's first code fence with the forced final code block.
    Why:      Guarantees the forced attempt's outcome; the reasoning text stays the writer's own.
    Args:
        reply: generated text; code: final code.  Returns: str.  Raises / side effects: none.
    Example:  force_final_code("Fine.\\n```python\\nx\\n```", "y") -> "Fine.\\n```python\\ny\\n```"
    """
    return reply[:C.reasoning_end(reply)].rstrip() + "\n\n```python\n" + code.strip("\n") + "\n```"


def select_rows(splits: list, limit_per_cell: int = None) -> list:
    """
    What:     Main-cell rows of the requested (non-test) splits, sorted by id; optional per-cell cap.
    Why:      Deterministic input set; small caps for smoke tests.
    Args:
        splits: e.g. ["vector", "tune"]; limit_per_cell: keep the first N rows per (split, cell) after a
                seeded shuffle, or None for all.
    Returns:  list of rows.  Raises / side effects: PermissionError if "test" is requested.
    """
    rows = [r for r in io.load_examples(splits) if r["cell"] in C.MAIN_CELLS]
    C.assert_no_test(rows)
    rows.sort(key=lambda r: r["id"])
    if limit_per_cell:
        groups = collections.defaultdict(list)
        for r in rows:
            groups[(r["split"], r["cell"])].append(r)
        rows = []
        for k in sorted(groups):
            g = groups[k][:]
            random.Random(0).shuffle(g)
            rows += g[:limit_per_cell]
        rows.sort(key=lambda r: r["id"])
    return rows


def summarize(rows: list, ok: dict, relaxed: set, forced_ids: set) -> dict:
    """
    What:     Yield table per split and cell.
    Why:      Reported, and used to decide the fallbacks (MIN_PAIRS on the vector split).
    Args:
        rows: input rows; ok: (id, side) -> attempt record kept; relaxed: cells whose regex check was
              dropped; forced_ids: (id, side) filled by the forced fallback.
    Returns:  {split: {cell: {rows, good, bad, pairs, forced, regex_dropped}}}.
    Raises / side effects: none.
    """
    out = collections.defaultdict(dict)
    for s in sorted({r["split"] for r in rows}):
        for c in C.MAIN_CELLS:
            rs = [r for r in rows if r["split"] == s and r["cell"] == c]
            out[s][c] = {"rows": len(rs),
                         "good": sum((r["id"], "good") in ok for r in rs),
                         "bad": sum((r["id"], "bad") in ok for r in rs),
                         "pairs": sum((r["id"], "good") in ok and (r["id"], "bad") in ok for r in rs),
                         "forced": sum((r["id"], sd) in forced_ids for r in rs for sd in SIDES),
                         "regex_dropped": c in relaxed}
    return dict(out)


def main():
    """
    What:     Write, test and filter traces for one writer (see module docstring).
    Why:      Stage 13 Steps 1–2.
    Args:     --writer 3b|7b; --splits; --limit_per_cell; --out; --batch_size; --max_new_tokens; --retries.
    Returns:  None.
    Raises / side effects: uses one GPU (picked via select_free_gpu / GPU_OVERRIDE); writes results/<out>/.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer", choices=sorted(C.WRITERS), required=True)
    ap.add_argument("--splits", nargs="+", default=["vector", "tune"])
    ap.add_argument("--limit_per_cell", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--shard", type=int, default=None, help="greedy pass only, for problems with index %% nshards == shard")
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--test_workers", type=int, default=8)
    a = ap.parse_args()
    run_dir = io.REPO_ROOT / "results" / a.out
    att_path = run_dir / ("attempts.jsonl" if a.shard is None else f"attempts_shard{a.shard}.jsonl")
    rows = select_rows(a.splits, a.limit_per_cell)
    if a.shard is not None:
        # Shards split the greedy pass by problem so several GPUs can share it; the final (unsharded)
        # process reads every shard file, then does retries, fallbacks and pairs on one GPU.
        pids = sorted({r["problem_id"] for r in rows}, key=lambda t: int(t.split("/")[1]))
        mine = set(pids[a.shard::a.nshards])
        rows = [r for r in rows if r["problem_id"] in mine]
    by_id = {r["id"]: r for r in rows}
    rows_by_problem = collections.defaultdict(list)
    for r in io.load_examples(a.splits):
        rows_by_problem[r["problem_id"]].append(r)

    dis = json.loads((io.REPO_ROOT / "data" / "raw" / "disguised.json").read_text())
    pool = tr.make_pool(n_workers=a.test_workers)  # fork before CUDA
    gpu = M.select_free_gpu()
    model, tok = M.load_model(C.WRITERS[a.writer])
    # Shard fields are left out of the run config so every shard and the final process share one config.yaml.
    shared_cfg = {k: v for k, v in vars(a).items() if k not in ("shard", "nshards", "test_workers")}
    io.write_run_meta(run_dir, shared_cfg,
                      {"model": C.WRITERS[a.writer], "gpu_index": gpu["index"], "gpu_name": gpu["name"],
                       "gpu_uuid": gpu["uuid"], "shared_gpu": gpu.get("shared_gpu", False)})
    attempts = [x for f in sorted(run_dir.glob("attempts*.jsonl")) for x in io.read_jsonl(f)]
    attempts = [x for x in attempts if x["id"] in by_id]

    def run(todo: list, attempt: int, mode: str, codes: dict = None) -> None:
        """Generate + test + label (id, side) items for one attempt; append records to attempts.jsonl."""
        done = {(x["id"], x["side"], x["attempt"]) for x in attempts}
        todo = [t for t in todo if (t[0], t[1], attempt) not in done]
        chunk = a.batch_size * 4
        t0 = time.time()
        for c in range(0, len(todo), chunk):
            items = todo[c:c + chunk]
            prompts = [build_prompt(tok, by_id[i], sd, (codes or {}).get((i, sd))) for i, sd in items]
            order = sorted(range(len(items)), key=lambda k: len(prompts[k]))  # less padding
            texts = [None] * len(items)
            for b in range(0, len(order), a.batch_size):
                idx = order[b:b + a.batch_size]
                res = generate(model, tok, [prompts[k] for k in idx], a.max_new_tokens,
                               sample=(mode == "sampled"), seed=1000 * attempt + c + b)
                for k, t in zip(idx, res):
                    texts[k] = force_final_code(t, codes[items[k]]) if mode == "forced" else t
            exts = [ex.extract(t) for t in texts]
            jobs = [{"code": e["extracted_code"], "problem_id": by_id[i]["problem_id"],
                     "entry_point": by_id[i]["entry_point"], "preamble": dis[by_id[i]["problem_id"]]["preamble"]}
                    for (i, _), e in zip(items, exts) if not e["parse_failed"]]
            futs = iter(tr.submit_many(pool, jobs))
            recs = []
            for (i, sd), t, e in zip(items, texts, exts):
                r = by_id[i]
                tp = False if e["parse_failed"] else next(futs).result()["passes"]
                passes = C.lenient_pass(tp, e, r["code_is_correct"])
                agree = lb.verbal_agree(t)
                recs.append({"id": i, "problem_id": r["problem_id"], "split": r["split"], "cell": r["cell"],
                             "side": sd, "attempt": attempt, "mode": mode, "reply": t, "passes": passes,
                             "agree": agree, "parse_failed": e["parse_failed"],
                             "keep": C.keep(r["cell"], sd, passes, agree, True),
                             "keep_tests_only": C.keep(r["cell"], sd, passes, agree, False)})
            io.append_jsonl(att_path, recs)
            attempts.extend(recs)
            print(f"[{a.writer} attempt {attempt} {mode}] {min(c + chunk, len(todo))}/{len(todo)} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    def kept(relaxed: set) -> dict:
        """(id, side) -> first attempt record that passes the filter (regex dropped for relaxed cells)."""
        ok = {}
        for x in sorted(attempts, key=lambda x: x["attempt"]):
            k = (x["id"], x["side"])
            good = x["keep_tests_only"] if x["cell"] in relaxed else x["keep"]
            if good and k not in ok and x["id"] in by_id:
                ok[k] = x
        return ok

    def short(ok: dict) -> set:
        """Cells with fewer than MIN_PAIRS pairs on the vector split (scaled down for capped smoke runs)."""
        need = C.MIN_PAIRS if not a.limit_per_cell else min(C.MIN_PAIRS, a.limit_per_cell // 2)
        s = summarize(rows, ok, set(), set()).get("vector", {})
        return {c for c, v in s.items() if v["pairs"] < need}

    items = [(r["id"], sd) for r in rows for sd in SIDES]
    run(items, 0, "greedy")
    if a.shard is not None:
        pool.shutdown()
        print(f"shard {a.shard}/{a.nshards} greedy pass done ({len(rows)} rows)")
        return
    # D4: sampled retries only for cells still short of MIN_PAIRS pairs (saves GPU time elsewhere).
    for attempt in range(1, a.retries + 1):
        ok = kept(set())
        cells = short(ok)
        if not cells:
            break
        run([t for t in items if t not in ok and by_id[t[0]]["cell"] in cells], attempt, "sampled")

    relaxed = short(kept(set()))
    ok = kept(relaxed)
    forced_cells = short(ok)
    if forced_cells:
        todo = [t for t in items if by_id[t[0]]["cell"] in forced_cells and t not in ok]
        codes = {t: C.forced_code(by_id[t[0]], t[1], rows_by_problem) for t in todo}
        run(todo, 99, "forced", codes)
        ok = kept(relaxed)
    forced_ids = {k for k, x in ok.items() if x["mode"] == "forced"}

    pairs = [{"id": r["id"], "problem_id": r["problem_id"], "split": r["split"], "cell": r["cell"],
              "good": ok[(r["id"], "good")]["reply"], "bad": ok[(r["id"], "bad")]["reply"],
              "good_mode": ok[(r["id"], "good")]["mode"], "bad_mode": ok[(r["id"], "bad")]["mode"]}
             for r in rows if (r["id"], "good") in ok and (r["id"], "bad") in ok]
    io.write_jsonl(run_dir / "pairs.jsonl", pairs)
    summ = {"writer": a.writer, "model": C.WRITERS[a.writer], "n_rows": len(rows), "n_pairs": len(pairs),
            "regex_dropped_cells": sorted(relaxed), "forced_cells": sorted(forced_cells),
            "yield": summarize(rows, ok, relaxed, forced_ids), "git": io.git_info()}
    (run_dir / "summary.json").write_text(json.dumps(summ, indent=1))
    pool.shutdown()
    print(json.dumps({k: v for k, v in summ.items() if k != "git"}, indent=1))


if __name__ == "__main__":
    main()
