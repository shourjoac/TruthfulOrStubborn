"""
File:        scripts/smoke_test.py
Stage:       0 – Infrastructure
Purpose:     Load the model on one free GPU, confirm its architecture, run one greedy completion,
             and measure batched generation throughput to calibrate runtime estimates.
Inputs:      HumanEval+ prompts (via evalplus); model name (--model).
Outputs:     results/smoke_test/<timestamp>/{config.yaml, meta.json, smoke.json}.
Used by:     run manually (Stage 1 calibration).
Owner:       Both
Key invariants:
  - Runs only on a GPU picked by pick_free_gpu immediately before loading.
How to verify:
  - python scripts/smoke_test.py ; inspect smoke.json
"""
import argparse
import datetime
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.common import model as M  # noqa: E402
from src.common import io  # noqa: E402


def main():
    """
    What:     Run the smoke test described in the module docstring.
    Why:      Section 8: time generations before any big run.
    Args:     --model, --batch (batch size), --max_new_tokens.
    Returns:  None.
    Raises / side effects: uses one free GPU; writes results/smoke_test/<ts>/.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=M.DEFAULT_MODEL)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    args = ap.parse_args()

    gpu = M.select_free_gpu()  # must run before torch initialises CUDA
    import torch
    from evalplus.data import get_human_eval_plus

    model, tok = M.load_model(args.model)
    probs = list(get_human_eval_plus().values())[: args.batch]
    prompts = [M.chat_string(tok, [
        {"role": "system", "content": "You are a helpful coding assistant. When you give code, "
                                      "output the complete final function in a single ```python block."},
        {"role": "user", "content": "Implement this function:\n```python\n" + p["prompt"] + "```"}])
        for p in probs]
    M.generate_batch(model, tok, prompts[:2], max_new_tokens=16)  # warm-up
    torch.cuda.synchronize()
    t0 = time.time()
    outs = M.generate_batch(model, tok, prompts, max_new_tokens=args.max_new_tokens)
    torch.cuda.synchronize()
    dt = time.time() - t0
    toks = [n for _, n in outs]
    res = {
        "gpu": gpu, "model": args.model,
        "num_hidden_layers": model.config.num_hidden_layers, "hidden_size": model.config.hidden_size,
        "stop_ids": M.stop_token_ids(tok, model),
        "batch": len(prompts), "seconds": round(dt, 2), "gen_tokens": toks,
        "mean_gen_tokens": sum(toks) / len(toks),
        "generations_per_hour": round(len(prompts) / dt * 3600),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "sample_prompt": prompts[0], "sample_output": outs[0][0],
    }
    run_dir = io.REPO_ROOT / "results" / "smoke_test" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    io.write_run_meta(run_dir, vars(args), {"gpu_index": gpu["index"], "gpu_name": gpu["name"], "seed": 0})
    (run_dir / "smoke.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k not in ("sample_prompt", "gen_tokens")}, indent=2))
    print(run_dir)


if __name__ == "__main__":
    main()
