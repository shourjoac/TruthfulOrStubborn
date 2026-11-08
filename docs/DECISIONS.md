# Decisions log

Small decisions made during implementation where the brief was underspecified (CLAUDE.md A.3).
Design-level decisions agreed with the user are in CLAUDE.md Section A.

| Date | Stage | Decision | Why |
|---|---|---|---|
| 2026-11-08 | 0 | Python 3.11 via uv; torch 2.5.1+cu121, transformers 4.46.3 | System Python 3.8 too old; driver 535 supports CUDA 12.2; versions with stable, well-known hook/generation APIs |
| 2026-11-08 | 0 | Free-GPU check samples nvidia-smi twice, 2 s apart; util threshold ≤ 1% | One sample can catch a busy GPU in a quiet moment |
| 2026-11-08 | 0 | `write_run_meta` refuses to reuse a run folder with a different config | Results files are append-only; mixing configs in one file would be a silent bug |
