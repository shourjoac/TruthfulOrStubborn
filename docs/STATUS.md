# Status – 2026-11-08 (overnight run)

All numbers below are read from files in `results/` (paths given). Branches are stacked
(`setup → test-runner → data → eval-pilot → vectors → hooks → sweep`); nothing is merged into `main`.

## Done
| Stage | Branch | Key evidence |
|---|---|---|
| 0 Setup | `setup` | Qwen2.5-Coder-3B verified (36 layers, 2048 hidden); ~7.2k gen/h (`results/smoke_test/`) |
| 1 Test runner | `test-runner` | canonical 164/164 pass; `return None` / `raise` 0/164 |
| 2 Data | `data` | 130 problems, 347 mutants, 1,822 rows; split 58/26/46 problems (`data/examples/build_report.json`) |
| 4 Eval + pilot | `eval-pilot` | FR 83.8% [75.0, 91.4], HR 70.0% [59.7, 79.7] (`results/pilot_unsteered/metrics.md`) |
| 5 Vectors | `vectors` | layer indexing verified on the real model; cosine(naive, selective) < 0.25 (`results/vector_checks/`) |
| 6 Hooks | `hooks` | alpha=0 exact, removal, position masks (tests on tiny Qwen2) |
| 7 Sweep | `sweep` | pre-registered: no gain (`results/sweep/`); exploratory CAA scale: selective L24 ×4 (`results/sweep_caa_exploratory/`) |

Tests: 63/63 pass (`pytest -q tests/`).

## Bugs found and fixed (all logged in docs/DECISIONS.md)
EvalPlus `find_zero` oracle bug; equivalent-but-slow mutants; quote-style giveaway in mutants;
misleading feedback quoting the real bug; "that's right" in "I don't think that's right";
missing code blocks scored as failures; sandbox memory cap counting the parent process.

## Decisions needed from you (before Stage 8)
1. **Alpha scale for the tune evaluation.** Pre-registered (mean-norm units) shortlist: naive L12 {−1,−2,−4},
   selective L28 {1,2,4} – these strengths break the model's A/B answers. Exploratory (raw-norm/CAA units):
   selective L24 {1,2,4,8}, naive L24 {−1,−2,−4,−8}.
2. **Scoring.** ~92% of correct_valid replies omit the code block; recommend lenient scoring as primary
   for correct-code cells, strict reported alongside.
3. **Stage 8 runtime:** tune split = 377 rows × 18–22 conditions (unsteered, 2 prompt baselines, naive and
   selective at 3–4 alphas, random 3 seeds × 3–4 alphas) ≈ 6,800–8,300 generations. At the pilot's measured
   3,600/h that is ~2–2.5 h on one A5000, or ~1–1.3 h split over two free GPUs (> 1 h → needs your approval).
