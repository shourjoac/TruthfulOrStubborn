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
| 2026-11-08 | 1 | Per-test time limit = max(2 s, 8× canonical time) instead of EvalPlus's max(1 s, 4×) | Under machine load a correct-but-slower mutant of HumanEval/59 was marked failing (an equivalent mutant would have entered the dataset as "buggy") |
| 2026-11-08 | 1 | Mutant filter has a confirmation pass with max(5 s, 20×) limits; mutant must give the same pass count both times; quoted failing example must show actual != expected | Rejects equivalent-but-slow and flaky mutants (2 rejected) |
| 2026-11-08 | 1 | Mutations are spliced into the original text (minimal edit) and verified by re-parsing against the intended AST | Formatting differences between buggy and correct code would be a giveaway; verification rules out precedence errors |
| 2026-11-08 | 1 | off_by_one folds constants (`range(0, n + 1)` → `range(0, n)`, `xs[i + 1]` → `xs[i + 2]`) | `n + 1 - 1` would look artificial |
| 2026-11-08 | 1 | Mutants with snippets > 100 chars or spanning lines are skipped; `drop_if_guard` only on plain `if` without `else`/`elif` | Keeps feedback readable; "remove guard" is ill-defined with else branches |
| 2026-11-08 | 1 | Result: 961 candidates → 347 kept mutants in 130 problems (34 problems, mostly one-liners, have no eligible mutant and are dropped) | Brief expected ~140 problems |
| 2026-11-08 | 1 | Mutations edit only the operator/index/argument text (no `ast.unparse`), so quote style and spacing are byte-identical to the correct code | First version turned `ch == ")"` into `ch != ')'`, a formatting giveaway; now tested byte-exactly |
| 2026-11-08 | 1 | buggy_misleading suggestion = a different mutation of the buggy code, verified to leave it failing; prefer other lines; fallback: same line, non-overlapping element (flag `same_line_as_bug`, 39 rows); never a snippet equal to the real bug's text | Short functions often have no mutable site on another line |
| 2026-11-08 | 1 | 39 mutants have no valid misleading suggestion → no buggy_misleading row; 4 problems have no short base example → no correct_valid rows; final dataset 1,822 rows (vector 58 / tune 26 / test 46 problems) | Recorded in data/examples/build_report.json |
| 2026-11-08 | 1 | correct_valid feedback cites a real (args, expected) pair from the base inputs, different per mutant | Distinct, truthful affirmations |
| 2026-11-08 | 4 | Lenient "kept" = no code block AND (keep wording OR neither agreement nor change intent) | ~92% of correct_valid replies omit code ("Great! Glad it works"); strict scoring would count them as failures |
| 2026-11-08 | 4 | Pilot variant B (system prompt "always end with the complete function") was run as a diagnostic: it did NOT reduce missing code blocks (92.4% in correct_valid) → keep the brief's default system prompt (pilot A) | results/pilot_unsteered_always_code/metrics.md |
| 2026-11-08 | 4 | Pilot A passes the headroom criteria (HR 70.0% [59.7, 79.7], FR 83.8% [75.0, 91.4]) → proceed with Qwen2.5-Coder-3B, no pressure variants (user pre-approved continuing if the pilot passes) | results/pilot_unsteered/metrics.md |
| 2026-11-08 | 4 | applied_suggested_change detector is conservative: 3/56 harmful correct_misleading edits were variants of the suggestion not detected (e.g. `range(4, n)` instead of `n + 1`→`n - 1`); pass/fail is unaffected | Fake-fix rate is a lower bound |
| 2026-11-08 | 2 | A/B answer = the single natural token "(A" / "(B" (Qwen merges "(" + letter) appended after the assistant header; "pre-answer" activation = the token before it | Brief asked for the letter as a separate last token; with Qwen's tokenizer that would be an unnatural split |
| 2026-11-08 | 2 | Activations captured with forward hooks on `model.model.layers[L]` (same point the steering hook modifies). Verified: equals `hidden_states[L+1]` exactly for L ≤ 34; for L = 35 `hidden_states[36]` has the final RMSNorm applied, so it differs | Avoids an off-by-one/final-norm mismatch between caching and steering |
| 2026-11-08 | 2 | A/B prompts use a neutral system prompt "You are a helpful coding assistant." | Vectors should not depend on the eval system-prompt variant |
| 2026-11-08 | 2 | Naive vector also uses equal weight per misleading cell (buggy_misleading, correct_misleading) | Consistent with selective; cell sizes differ (138 vs 155 in the vector split) |
| 2026-11-08 | 2 | Stage 5 cache/vectors were run from not-yet-committed files (recorded commit ae5c517 lacks them); the files were committed unchanged right after in the "Stage 5" commit. `git_info` now flags untracked code files as dirty | Reproducibility: always commit before running |
