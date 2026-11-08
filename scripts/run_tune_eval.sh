#!/usr/bin/env bash
# Purpose: Stage 8 launcher. Runs tune-eval part A now (one free GPU); launches part B as soon as a
#          SECOND GPU is completely free, or after part A finishes (then on whichever GPU is free).
#          Each run_eval call picks a free GPU itself right before loading the model (CLAUDE.md 0.1).
# Inputs:  configs/tune_eval_a.yaml, configs/tune_eval_b.yaml
# Outputs: results/tune_eval_{a,b}/, logs/tune_eval_{a,b}.log
# Run:     bash scripts/run_tune_eval.sh [suffix]   (suffix e.g. _v2 -> configs/tune_eval_v2_{a,b}.yaml)
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
S="${1:-}"
python -m src.eval.run_eval --config configs/tune_eval${S}_a.yaml > logs/tune_eval${S}_a.log 2>&1 &
PID_A=$!
# Wait until part A has loaded its model (meta.json is written after the GPU is taken), so the
# free-GPU check below cannot pick the same GPU before A occupies it.
until [ -f results/tune_eval${S}_a/meta.json ] || ! kill -0 $PID_A 2>/dev/null; do sleep 5; done
sleep 60
while kill -0 $PID_A 2>/dev/null; do
  if python scripts/pick_free_gpu.py >/dev/null 2>&1; then
    echo "second GPU free; launching part B in parallel"; break
  fi
  sleep 120
done
python -m src.eval.run_eval --config configs/tune_eval${S}_b.yaml > logs/tune_eval${S}_b.log 2>&1 &
PID_B=$!
wait $PID_A; echo "part A exit=$?"
wait $PID_B; echo "part B exit=$?"
