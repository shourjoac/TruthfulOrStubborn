# Decisions log

Small decisions made during implementation where the brief was underspecified (CLAUDE.md A.3).
Design-level decisions agreed with the user are in CLAUDE.md Section A.

| Date | Stage | Decision | Why |
|---|---|---|---|
| 2026-11-08 | 0 | Python 3.11 via uv; torch 2.5.1+cu121, transformers 4.46.3 | System Python 3.8 too old; driver 535 supports CUDA 12.2; versions with stable, well-known hook/generation APIs |
| 2026-11-08 | 0 | Free-GPU check samples nvidia-smi twice, 2 s apart; util threshold ≤ 1% | One sample can catch a busy GPU in a quiet moment |
| 2026-11-08 | 0 | `write_run_meta` refuses to reuse a run folder with a different config | Results files are append-only; mixing configs in one file would be a silent bug |
| 2026-11-08 | 1 | Test runner reuses `evalplus.eval.untrusted_check` (subprocess, per-test time limit max(1 s, 4× canonical time), 4 GB memory, OS calls disabled, EvalPlus float tolerance) | Matches official EvalPlus scoring instead of reimplementing it |
| 2026-11-08 | 1 | **EvalPlus 0.3.1 bug:** its `find_zero` (HumanEval/32) special oracle `continue`s before marking a test passed, so every solution fails. We call a wrapper `_fz_check` that applies the same criterion (abs(poly(x)) <= atol) and expect True | Without this, HumanEval/32 would always count as failing (silent bug) |
| 2026-11-08 | 1 | Candidate code is executed after a *preamble* = the prompt's top-level code minus the entry function (imports, helper functions) | Models often omit `from typing import List` or prompt helpers; EvalPlus itself executes prompt + completion |
| 2026-11-08 | 1 | `data/raw/problems.pkl` (261 MB, 124,253 tests) is gitignored; regenerate with `python -m src.build.load_problems` | Too large for git; deterministic from evalplus dataset v0.1.10 (hash in problems_meta.json) |
