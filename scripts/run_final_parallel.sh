#!/usr/bin/env bash
# Purpose: Stage 9 launcher: the three frozen runs (final, final_unsteered_bs16, final_capability) as parallel
#          jobs, one GPU each: a completely free GPU if any, else the emptiest GPU with >= 10 GB free
#          (user instruction 2026-11-08; shared runs are flagged in meta.json). Jobs start 90 s apart so the
#          next pick sees the previous job's memory. Metrics + commit after each job (commits serialised).
# Run:     bash scripts/run_final_parallel.sh > logs/final.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
TRAILER=$'\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\nClaude-Session: https://claude.ai/code/session_01Bg9itSKVzet6aVM7AkskeC'
used=""
job() {  # $1 config name, $2 GPU index, $3 free|shared
  local c=$1 g=$2 mode=$3
  if [ "$mode" = shared ]; then
    GPU_OVERRIDE=$g python -m src.eval.run_eval --config configs/$c.yaml > logs/$c.log 2>&1
  else
    python -m src.eval.run_eval --config configs/$c.yaml > logs/$c.log 2>&1   # run_eval re-checks it is free
  fi
  local rc=$?
  echo "== $(date) $c exit=$rc"
  [ $rc -eq 0 ] && [ $c != final_capability ] && python -m src.analysis.metrics results/$c > /dev/null
  if [ $rc -eq 0 ]; then
    ( flock 9; git add -A results/$c && git commit -q -m "Stage 9: $c results$TRAILER" && echo "[commit] $c" ) 9>logs/.git_commit.lock
  fi
}
for c in final final_capability final_unsteered_bs16; do
  pick=$(python scripts/pick_gpu_or_emptiest.py --exclude "$used") || { echo "no GPU with >=10 GB free for $c"; exit 1; }
  set -- $pick; g=$1; mode=$2
  echo "== $(date) $c on GPU $g ($mode)"
  used="${used:+$used,}$g"
  job $c $g $mode &
  sleep 90
done
wait
echo "== $(date) done"
