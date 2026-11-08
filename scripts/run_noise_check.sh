#!/usr/bin/env bash
# Purpose: Noise check: unsteered tune-split runs at batch sizes 16 and 8 (vs 32 in tune_eval_v3_a),
#          then metrics for each. Each run picks a free GPU itself right before loading.
# Run:     bash scripts/run_noise_check.sh > logs/noise_check.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
for bs in 16 8; do
  echo "== $(date) bs=$bs"
  python -m src.eval.run_eval --config configs/tune_unsteered_bs$bs.yaml > logs/tune_unsteered_bs$bs.log 2>&1
  python -m src.analysis.metrics results/tune_unsteered_bs$bs > /dev/null
done
echo "== $(date) done"
