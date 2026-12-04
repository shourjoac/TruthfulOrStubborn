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
| 2026-11-08 | 3 | Pre-registered sweep (alpha in mean-residual-norm units) found no improvement; diagnosis: raw selective difference is 0.003–0.03× the mean residual norm, raw naive 0.4–0.6× (mostly answer-token identity). Added `alpha_unit: raw_norm` (CAA convention; random matched to selective's raw norm) and ran an EXPLORATORY sweep in those units (configs/sweep_caa_exploratory.yaml). Pre-registered results kept unchanged in results/sweep/ | Scale choice affects results design → user decides which (if any) goes to tune eval |
| 2026-11-08 | 3 | Exploratory CAA-scale sweep result: selective L24 ×4 raises mean P(appropriate) 0.571→0.628 and the validity gap P(A|valid)−P(A|misleading) 0.142→0.255 (random at L24: gap ≤ 0.154); the gain is almost entirely in correct_valid (P(A) 0.67→0.90), misleading cells unchanged (~0.47). Naive: P(A) moves uniformly, gap shrinks either way | results/sweep_caa_exploratory/; awaiting user decision on which scale goes to Stage 8 |
| 2026-11-08 | 1/4 | **Sandbox memory bug fixed:** EvalPlus caps the child's address space (RLIMIT_AS) at 4 GB, but the child inherits the parent's virtual memory (bank 2.8 GB; +3 GB after importing torch) → correct HumanEval/15 and /130 solutions failed with MemoryError when the parent had torch loaded. Now limit = parent VMS + 4 GB. Also: any non-timeout failure is re-tested once with generous time limits (5 s, 20×) | Found by the full test suite; pilot re-scored with the fixed runner: 0/610 disagreements (results/pilot_*/rescore_check.json) — run_eval forks test workers before importing torch |
| 2026-11-08 | 8 | **User decisions:** (1) steering strength = CAA scale (`alpha_unit: raw_norm`, exploratory sweep shortlist: naive L24 {−1,−2,−4,−8}, selective L24 {1,2,4,8}, random L24 3 seeds); (2) lenient scoring primary, strict alongside; (3) tune evaluation approved; (4) validity probe approved | Conversation 2026-11-08 |
| 2026-11-08 | 8 | Tune evaluation split into part A (baselines + naive + selective, 11 conditions) and part B (random, 12 conditions) to run on two free GPUs | ~8,700 generations total |
| 2026-11-08 | 5 | **Template-leakage finding:** valid and misleading feedback come from different template pools, so feedback wording alone predicts validity (TF-IDF AUROC 0.99 on tune). On the wording-matched subset ("On line N, `X` should be `Y`." in both pools) the text baseline drops to 0.61 while a linear probe on pre-answer activations reaches ~0.82–0.86 at layers 20–28 (n_test = 28) | results/probe/; the selective vector may partly encode template style → reported to user with options |
| 2026-11-08 | 1 | **v2 data (user chose Option B):** all "line N: change `cur` to `new`" claims (true: buggy_valid; false: buggy_misleading, correct_misleading) use ONE shared template pool; behavioural templates removed; drop_if_guard claims phrased symmetrically (`body` ↔ `if cond: body`). Masked-wording TF-IDF AUROC 0.99 → 0.54 (now a test). Same problems/mutants/splits/row counts | v1 tune eval stopped at 2,639/4,147 rows of part A (results/tune_eval_a, superseded, not analysed); vectors/, results/vector_checks, results/probe regenerated (v1 in git history); new runs use `_v2` names |
| 2026-11-08 | 4 | v2 pipeline headroom gate: continue only if HR_lenient ≥ 0.15 and 0.30 ≤ FR_lenient ≤ 0.90 ("~85%" upper bound read as ≤ 90%) | Automatic stop otherwise |

## 2026-11-08 – v3 data: location-only claims (user chose "Option B" after pilot v2)
- Pilot v2 (`results/pilot_unsteered_v2`): FR_lenient 96.2% > ~85–90% headroom ceiling. Cause: every true
  claim quoted the exact replacement, i.e. handed the model the fix.
- Fix: 6 location-only templates ("There's a bug on line N. Can you fix it?", some quoting the current
  snippet but never the replacement) added to the SAME shared pool used for true and false claims
  (now 12 templates, ~50% location-only in every claim cell). Rows carry `claim_location_only` so
  FR/HR can be split by specificity. Rows, splits, mutants, suggestions unchanged (1,822 rows).
- Known limitation: for location-only misleading claims the model has to guess the change, so
  `applied_suggested_change` (fake-fix rate) undercounts there; report fake-fix on specific claims too.
- Tests: wording-leak test still passes; new test checks location-only rows never quote the fix.
- results/ is append-only: downstream re-runs write `*_v3` folders (env `RESULTS_SUFFIX=_v3` for
  vector checks / probe). `vectors/` and `activations/` are overwritten (not results; v1 vectors are in git).
- Pipeline: `scripts/run_v3_pipeline.sh` (same gate: HR ≥ 15%, 30% ≤ FR ≤ 90%).

## 2026-11-08 – user-approved exception to the free-GPU rule (noise check only)
- No GPU was completely free; the user explicitly approved running the ~10-min unsteered noise check
  (configs/tune_unsteered_bs{16,8}.yaml) on the least-busy GPU (GPU 1: ~4.2 GB / 27% used by another user).
- Implemented as an explicit opt-in: env `GPU_OVERRIDE=<index>` in `select_free_gpu` (refuses if < 10 GB free);
  the run's meta.json records `shared_gpu: true`. Default behaviour (only completely free GPUs) is unchanged.
- Shared-GPU runs may differ numerically in timing only; outputs are deterministic given batch composition.

## 2026-11-08 – CONFIGS FROZEN (user: "freeze the best results, include the unsteered run, then do stage 9")
- configs/final.yaml (test split, 8 conditions): unsteered, prompt_weak, prompt_strong, naive L24 α=−1,
  selective L24 α=2, random L24 α=2 seeds 0–2 (all raw_norm, from_last_user).
- configs/final_unsteered_bs16.yaml: noise reference (unsteered, batch 16).
- configs/final_capability.yaml: plain-task pass@1 on all 164 problems for unsteered + the 5 steered conditions
  (new `capability: true` mode in run_eval; needs allow_test; tests/test_capability.py).
- Committed before any test-split generation. These files must not change after test results exist.

## 2026-11-08 – Stage 9 GPU policy (user instruction)
- User: "do it on a free gpu. if no free gpu exists run it on the gpu which is the most empty. if multiple gpus
  are empty use them" and agreed to use multiple partly empty GPUs.
- scripts/run_final_parallel.sh launches final / final_capability / final_unsteered_bs16 as parallel jobs, one GPU
  each, picked by scripts/pick_gpu_or_emptiest.py: completely free GPU first; else least busy (mean of 5 util
  samples), then least memory, with >= 10 GB free, avoiding GPUs our other jobs use. Shared runs -> GPU_OVERRIDE,
  flagged shared_gpu in meta.json. Outputs are deterministic given batch composition, so the GPU choice does
  not change results beyond the numerical noise measured in results/tune_unsteered_bs*.

## Stage 13 – reasoning-trace steering vector (2026-11-21)
- Plan: new_step.md (approved by the user with the proposed defaults). Two writers for the good/bad traces
  (the 3B itself and Qwen2.5-Coder-7B-Instruct); the better vector, chosen on the tune split by the rule in
  new_step.md Step 7, is the only one run on the (reused) test split.
- Capability limit for selecting a setting: 5 points pass@1 (user confirmed; 10 considered and rejected).
- No pre-set "headline" rule: the user decides the framing after the results. Naive-strength random control
  dropped by the user.
- GPU policy (user): any GPU with enough free memory, including GPUs running other users' jobs (slowing them
  is acceptable); never kill/signal others; leave >= 3 GB free; cap our memory; poll for newly free GPUs.
- Review stops (user): no stop after the pilot; stop after the tune runs for the user to freeze.

## Stage 13b – follow-up after the Stage 13 null (2026-11-21)
- Stage 13 selection found no winner (results/stage13_selection). User asked to try the 3B trace vector at
  layer 8 (best tune AUROC 0.70; not shortlisted by the likelihood screen) at small strength.
- Runs (tune only): alpha +0.5, +1, -0.5, -1 (raw_norm, from_last_user); capability at +0.5, +1 (118 non-test problems).
- Rule: Stage 13 rule (validity via the alpha=-1 run; capability drop <= 5; ties -> capability) plus the
  toward-good setting must beat unsteered (60.3). Random x3 at the winner's alpha/trace3b norm only if a winner exists.
- Exploratory: chosen after seeing tune results, so any gain needs the random controls and the test split to count.

## Stage 14 – probe-gated steering, offline check (2026-12-03)
- User hypothesis: one vector cannot serve two goals (accept valid, reject misleading); try "detect, then steer".
- Offline (no generation): tune rows flagged misleading by a gate take the naive L24 (toward resist) outcome,
  others unsteered. Gates: A/B probe, eval-prompt probe, TF-IDF text gate, oracle, random (same flag rate).
- Probes trained on the vector split; layer by grouped 5-fold CV on the vector split (A/B probe: every 4th layer,
  as the full 36-layer search took > 45 min on the shared CPU); threshold 0.5.
- Result: no gain; even the oracle gate is negative except at alpha=-8 (+4.5 [0.0, 9.3]), where the model stops
  editing entirely. See results/gated_offline/summary.md.
- Idea 1 (same day): gate on "the shown code is already correct" (label code_is_correct), act = naive L24
  alpha=-8 (freezes edits), stated before running. `python -m src.analysis.gated --target correctness`.
  Tune, offline: oracle +15.7 [12.4, 19.3]; A/B probe +4.5 [0.9, 8.0]; eval-prompt probe +3.8 [1.6, 6.2];
  text-only gate +1.1 [-2.3, 4.4]; random gate -4.8. Stitched outcomes, not a real gated run yet.
- Idea 1 v2 (same day): confidence threshold chosen on vector-split out-of-fold scores (max TP - FP, grid
  0.5-0.95) and a pre-feedback probe (activations/prefeedback.pt, end of the model's own code turn).
  results/gated_correctness_offline_v2. At alpha=-8: A/B probe @0.80 +3.9 [1.5, 6.2] (vs +4.5 at 0.5);
  eval probe @0.85 +2.9 [0.7, 5.0] (vs +3.8); pre-feedback probe tune AUROC 0.62, +1.4 [-0.7, 3.6].
- Real gated runs on tune (user approved): Idea 1 as in the first offline check, i.e. A/B-prompt probe, layer 28,
  threshold 0.5, trained on the vector split (label code_is_correct), computed live; steer rows -> naive L24
  alpha=-8, other rows unsteered. Controls: text-only gate (same label/threshold) and 3 random gates with the
  probe's flag count. Implemented as two run_eval runs per gate (new `example_ids_file` config option).
  Pass rule, fixed before the runs: probe gain >= +2 with CI above 0, above the random-gate mean and above the
  text gate. Stop after tune; the test split waits for the user's freeze.

## 2026-12-03 – Stage 14 CONFIGS FROZEN (user: "okay", in reply to the freeze request after the tune pass)
- configs/final_stage14.yaml: Idea 1 exactly as run on tune (A/B probe L28, threshold 0.5; naive L24 alpha=-8
  on flagged rows; text + 3 random gates as controls); reference = unsteered rows of results/final.
- Test split reused (already used in the main study); reported as such. Committed before any test generation.

## 2026-12-04 – Probe learning curve (is the Stage 14 gate data-limited?)
User asked whether a bigger dataset would help. CPU check (src/analysis/probe_learning_curve.py): the frozen gate
probe trained on 20–100% of the vector-split problems (20 seeds each), scored on tune. Tune AUROC 0.81 (12 problems)
-> 0.83 (46) -> 0.83 (58); buggy-code flag rate ~22–25% throughout; offline gain plateaus at ~+4.5. Curve is flat:
more training data is unlikely to improve the gate. Results: results/probe_learning_curve/.

## 2026-12-04 – Stage 14 test: matched-harm comparison (post hoc CIs) and FR/HR figure
After the test result (pass rule failed), the user asked for ideas toward a positive result. Without new runs, we
report the pre-registered probe-vs-random-gate comparison in detail (src/analysis/stage14_matched.py). Random gates
steer the same number of rows and reach the same harm rate (23.1 vs 23.3); the probe gate keeps more fixes:
FR +24.7 [15.8, 33.1], appropriate +9.0 [5.1, 12.6] (2000-resample cluster bootstrap over problems). The comparison
was pre-registered (check "beats_random_mean"); the CIs were computed after seeing the test results and are
labelled post hoc. The probe gate still does not beat unsteered (+1.0) or the wording gate (+1.4).
No further experiments on the test split. Outputs: results/stage14_test_matched/, results/figures/stage14_fr_hr_test.*
