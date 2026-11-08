#!/usr/bin/env bash
# Purpose: Re-run everything downstream of the v3 data (shared claim pool incl. location-only claims), in order:
#          pilot v3 (+ headroom gate) -> cache activations -> vectors -> probe -> CAA sweep v3 ->
#          tune-eval configs v3 -> tune evaluation v3 (parts A/B) -> metrics. Commits outputs after each step.
#          Stops BEFORE Stage 9 (test split). Every GPU step picks a free GPU itself right before loading.
# Inputs:  data/examples (v3), configs/pilot_v3.yaml, configs/sweep_caa_v3.yaml
# Outputs: results/{pilot_unsteered_v3, vector_checks_v3, probe_v3, sweep_caa_v3, tune_eval_v3_a, tune_eval_v3_b,
#          tune_eval_v3}, vectors/, logs/v3_pipeline.log
# Run:     bash scripts/run_v3_pipeline.sh > logs/v3_pipeline.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
TRAILER=$'\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\nClaude-Session: https://claude.ai/code/session_01Bg9itSKVzet6aVM7AkskeC'
commit() { git add -A "${@:2}" && git commit -q -m "$1$TRAILER" && echo "[commit] $1"; }

echo "== $(date) pilot v3"
python -m src.eval.run_eval --config configs/pilot_v3.yaml > logs/pilot_v3.log 2>&1
python -m src.analysis.metrics results/pilot_unsteered_v3 > /dev/null
python - <<'EOF'
# Headroom gate (brief: HR >= ~15%, FR ~30-85%; "~85" read as <= 90%). Lenient scoring (user decision).
import pandas as pd, sys
t = pd.read_csv("results/pilot_unsteered_v3/metrics.csv")
fr = t[t.metric == "FR_lenient"].value.iloc[0]; hr = t[t.metric == "HR_lenient"].value.iloc[0]
print(f"pilot v3: FR_lenient={fr:.3f} HR_lenient={hr:.3f}")
sys.exit(0 if (hr >= 0.15 and 0.30 <= fr <= 0.90) else 3)
EOF
commit "Pilot v3 (location-only claims added): results and metrics" results/pilot_unsteered_v3

echo "== $(date) cache activations + vectors + probe"
RESULTS_SUFFIX=_v3 python -m src.steer.cache_acts > logs/cache_acts_v3.log 2>&1
RESULTS_SUFFIX=_v3 python -m src.steer.vectors > logs/vectors_v3.log 2>&1
RESULTS_SUFFIX=_v3 CUDA_VISIBLE_DEVICES="" python -m src.analysis.probe > logs/probe_v3.log 2>&1
commit "v3 activations -> vectors, sanity checks and validity probe" vectors results/vector_checks_v3 results/probe_v3

echo "== $(date) CAA sweep v3"
python -m src.sweep.ab_sweep --config configs/sweep_caa_v3.yaml > logs/sweep_caa_v3.log 2>&1
cp logs/sweep_caa_v3.log results/sweep_caa_v3/sweep.log
commit "CAA-scale A/B sweep on v3 data (tune split)" results/sweep_caa_v3

echo "== $(date) tune-eval configs v3"
python scripts/make_tune_config.py --sweep_run sweep_caa_v3 --suffix _v3 > /dev/null
commit "Tune-eval v3 configs from results/sweep_caa_v3/shortlist.json" configs/tune_eval_v3_a.yaml configs/tune_eval_v3_b.yaml

echo "== $(date) tune evaluation v3"
bash scripts/run_tune_eval.sh _v3
python -m src.analysis.metrics results/tune_eval_v3_a results/tune_eval_v3_b --out results/tune_eval_v3 > /dev/null
commit "Tune evaluation v3 results and combined metrics" results/tune_eval_v3_a results/tune_eval_v3_b results/tune_eval_v3
echo "== $(date) done (stopping before Stage 9)"
