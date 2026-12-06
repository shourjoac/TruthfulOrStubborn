# Status – 2026-11-08 (all stages complete)

> Update 2026-12-06: this page describes the main study as of 2026-11-08. Since then two follow-ups were
> added, Stage 13 (reasoning-trace vectors, `src/trace/`) and Stage 14 (probe-gated steering, `src/gate/`);
> see the "Follow-ups" section of README.md. All branches are merged into `main` and pushed to GitHub, and
> `results/tune_eval_a` is committed. Statements below about nothing being pushed are out of date.

All numbers are read from files in `results/` (see README.md for the full results with sources).
Branches are stacked; nothing is merged into `main` and nothing is pushed (the user handles git).

## Branches
`setup → test-runner → data → eval-pilot → vectors → hooks → sweep → tune-eval → templates-v2 →
stage9-test-eval → stage10-analysis → stage11-release`. Tag `configs-frozen` marks the freeze commit
(configs/final*.yaml committed before any test-split run).

## Stages
| Stage | Evidence |
|---|---|
| 1 Data (v3: shared pool incl. location-only claims) | 1,822 rows, 130 problems (`data/examples/build_report.json`); wording-leak test AUROC < 0.65 |
| 4 Pilot v3 | FR 86.2%, HR 33.8% (`results/pilot_unsteered_v3/metrics.md`) – passes the headroom gate |
| 5 Vectors + probe | `results/vector_checks_v3/`, `results/probe_v3/` (probe 0.70 vs text 0.58 on buggy valid vs misleading) |
| 7 Sweep | `results/sweep_caa_v3/` (shortlist: selective L24 α 1–8, naive L24 α −1…−8) |
| 8 Tune eval + noise check | `results/tune_eval_v3/`, `results/tune_unsteered_bs{16,8}/` |
| 9 Test split (frozen) | `results/final/`, `results/final_unsteered_bs16/`, `results/final_capability/` |
| 10 Analysis | `results/figures/`, `results/final_paired/{paired,mcnemar,by_specificity,capability}.csv`, `error_dump.md` |
| 11 Release | `reproduce.sh` (analysis mode reproduces every table/figure byte-for-byte), README, `scripts/check_headers.py` (all OK) |

## Headline (test split)
Selective steering +0.6 points [−2.1, +3.4] vs unsteered (McNemar p = 0.87), indistinguishable from random
vectors and prompting; naive −12.3 [−19.3, −5.8] and −23.2 points capability. Clean null on H2.

## Superseded / not analysed
`results/tune_eval_a/` (v1, stopped, untracked), `results/check_tune_a20`, v1/v2 pilots and sweeps – kept for the
record (results/ is append-only); see docs/DECISIONS.md for why each was superseded.
