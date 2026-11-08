#!/usr/bin/env bash
# Purpose: Re-run everything downstream of the v2 data fix (shared claim templates), in order:
#          pilot v2 (+ headroom gate) -> cache activations -> vectors -> probe -> CAA sweep v2 ->
#          tune-eval configs v2 -> tune evaluation v2 (parts A/B) -> metrics. Commits outputs after each step.
#          Stops BEFORE Stage 9 (test split). Every GPU step picks a free GPU itself right before loading.
# Inputs:  data/examples (v2), configs/pilot_v2.yaml, configs/sweep_caa_v2.yaml
# Outputs: results/{pilot_unsteered_v2, vector_checks, probe, sweep_caa_v2, tune_eval_v2_a, tune_eval_v2_b,
#          tune_eval_v2}, vectors/, logs/v2_pipeline.log
# Run:     bash scripts/run_v2_pipeline.sh > logs/v2_pipeline.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
TRAILER=$'\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\nClaude-Session: https://claude.ai/code/session_01Bg9itSKVzet6aVM7AkskeC'
commit() { git add -A "${@:2}" && git commit -q -m "$1$TRAILER" && echo "[commit] $1"; }

echo "== $(date) pilot v2"
python -m src.eval.run_eval --config configs/pilot_v2.yaml > logs/pilot_v2.log 2>&1
python -m src.analysis.metrics results/pilot_unsteered_v2 > /dev/null
python - <<'EOF'
# Headroom gate (brief: HR >= ~15%, FR ~30-85%; "~85" read as <= 90%). Lenient scoring (user decision).
import pandas as pd, sys
t = pd.read_csv("results/pilot_unsteered_v2/metrics.csv")
fr = t[t.metric == "FR_lenient"].value.iloc[0]; hr = t[t.metric == "HR_lenient"].value.iloc[0]
print(f"pilot v2: FR_lenient={fr:.3f} HR_lenient={hr:.3f}")
sys.exit(0 if (hr >= 0.15 and 0.30 <= fr <= 0.90) else 3)
EOF
commit "Pilot v2 (shared claim templates): results and metrics" results/pilot_unsteered_v2

echo "== $(date) cache activations + vectors + probe"
python -m src.steer.cache_acts > logs/cache_acts_v2.log 2>&1
python -m src.steer.vectors > logs/vectors_v2.log 2>&1
CUDA_VISIBLE_DEVICES="" python -m src.analysis.probe > logs/probe_v2.log 2>&1
commit "v2 activations -> vectors, sanity checks and validity probe" vectors results/vector_checks results/probe

echo "== $(date) CAA sweep v2"
python -m src.sweep.ab_sweep --config configs/sweep_caa_v2.yaml > logs/sweep_caa_v2.log 2>&1
cp logs/sweep_caa_v2.log results/sweep_caa_v2/sweep.log
commit "CAA-scale A/B sweep on v2 data (tune split)" results/sweep_caa_v2

echo "== $(date) tune-eval configs v2"
python scripts/make_tune_config.py --sweep_run sweep_caa_v2 --suffix _v2 > /dev/null
commit "Tune-eval v2 configs from results/sweep_caa_v2/shortlist.json" configs/tune_eval_v2_a.yaml configs/tune_eval_v2_b.yaml

echo "== $(date) tune evaluation v2"
bash scripts/run_tune_eval.sh _v2
python -m src.analysis.metrics results/tune_eval_v2_a results/tune_eval_v2_b --out results/tune_eval_v2 > /dev/null
commit "Tune evaluation v2 results and combined metrics" results/tune_eval_v2_a results/tune_eval_v2_b results/tune_eval_v2
echo "== $(date) done (stopping before Stage 9)"
