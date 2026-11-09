#!/usr/bin/env bash
# Purpose: Stage 9: run the frozen configs on the test split + capability check, then metrics. Each run picks
#          a completely free GPU right before loading (run_eval). Commits results after each run.
# Run:     bash scripts/run_final.sh > logs/final.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
TRAILER=$'\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\nClaude-Session: https://claude.ai/code/session_01Bg9itSKVzet6aVM7AkskeC'
commit() { git add -A "${@:2}" && git commit -q -m "$1$TRAILER" && echo "[commit] $1"; }
for c in final final_unsteered_bs16 final_capability; do
  echo "== $(date) $c"
  python -m src.eval.run_eval --config configs/$c.yaml > logs/$c.log 2>&1
  [ $c != final_capability ] && python -m src.analysis.metrics results/$c > /dev/null
  commit "Stage 9: $c results" results/$c
done
echo "== $(date) done"
