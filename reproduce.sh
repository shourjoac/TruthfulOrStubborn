#!/usr/bin/env bash
# Purpose: Reproduce the project.
#   bash reproduce.sh analysis   (default, CPU, ~10 min) – recompute every table and figure from the committed
#                                 results (main study, Stage 13 trace vectors, Stage 14 gating, report figures);
#                                 it ends by printing any changed result line other than the recorded git commit.
#   bash reproduce.sh full       (GPU, ~8–9 h on one RTX A5000) – rebuild data, vectors, sweep, tune and test
#                                 runs, then the analysis. results/ is append-only and runs resume, so run this
#                                 in a fresh clone with the result folders below removed.
# Every GPU step picks a completely free GPU itself (scripts/pick_free_gpu.py) and refuses to start otherwise.
# Note: configs/final.yaml is the FROZEN choice made by hand from the tune results (docs/DECISIONS.md); `full` reuses it.
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-analysis}
if [ ! -d .venv ]; then
  uv venv --python 3.11 .venv
  source .venv/bin/activate
  uv pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1
  uv pip install -r requirements.txt
fi
source .venv/bin/activate
export TOKENIZERS_PARALLELISM=false

analysis() {
  echo "== analysis (tables, tests, figures)"
  python -m src.analysis.metrics results/pilot_unsteered_v3 > /dev/null
  python -m src.analysis.metrics results/tune_eval_v3_a results/tune_eval_v3_b --out results/tune_eval_v3 > /dev/null
  for r in tune_unsteered_bs16 tune_unsteered_bs8 final final_unsteered_bs16; do
    python -m src.analysis.metrics results/$r > /dev/null
  done
  python -m src.analysis.paired results/final results/final_unsteered_bs16 --out results/final_paired \
    --capability results/final_capability > /dev/null
  python -m src.analysis.stats results/final results/final_unsteered_bs16 --out results/final_paired > /dev/null
  python -m src.analysis.error_dump > /dev/null
  python scripts/noise_diff.py > /dev/null
  python -m src.analysis.plots > /dev/null
  echo "== Stage 13 (reasoning-trace vectors): selection table"
  python -m src.trace.select > /dev/null
  echo "== Stage 14 (probe-gated steering): summaries, diagnostics, matched-harm comparison"
  python -m src.gate.analyze --split tune > /dev/null
  python -m src.gate.analyze --split test > /dev/null
  python -m src.analysis.gate_diagnostics > /dev/null
  python -m src.analysis.stage14_matched > /dev/null
  echo "== report figures (report/figures are copies of results/figures/report_*)"
  python -m src.analysis.report_figures > /dev/null
  python scripts/check_headers.py
  # Summary JSONs record the git commit, branch and dirty flag they were made from; only those lines may differ.
  echo "== changed result lines other than git provenance (expect none):"
  git diff -U0 results/ | grep '^[-+][^-+]' | grep -v '"commit":\|"branch":\|"dirty":' || echo "   none in text files"
  git diff --name-only results/ | grep -v '\.json$' || echo "   no other file (figures, CSV, Markdown) changed"
  for f in report/figures/*.pdf; do cmp -s "$f" "results/figures/$(basename "$f")" || echo "   report figure differs: $f"; done
}

if [ "$MODE" = full ]; then
  for d in results/pilot_unsteered_v3 results/sweep_caa_v3 results/tune_eval_v3_a results/final; do
    [ -e "$d" ] && { echo "$d exists (results/ is append-only; runs would resume). Use a fresh clone and remove the v3/final result folders."; exit 1; }
  done
  echo "== tests";               pytest -q
  echo "== Stage 1: data (CPU)"
  python -m src.build.load_problems
  python -m src.build.disguise
  python -m src.build.mutate
  python -m src.build.make_examples
  pytest -q tests/test_make_examples.py
  echo "== Stage 4: pilot";      python -m src.eval.run_eval --config configs/pilot_v3.yaml
  echo "== Stage 5: vectors"
  RESULTS_SUFFIX=_v3 python -m src.steer.cache_acts
  RESULTS_SUFFIX=_v3 python -m src.steer.vectors
  RESULTS_SUFFIX=_v3 CUDA_VISIBLE_DEVICES="" python -m src.analysis.probe
  echo "== Stage 7: sweep";      python -m src.sweep.ab_sweep --config configs/sweep_caa_v3.yaml
  python scripts/make_tune_config.py --sweep_run sweep_caa_v3 --suffix _v3 > /dev/null
  echo "== Stage 8: tune eval"
  for c in tune_eval_v3_a tune_eval_v3_b tune_unsteered_bs16 tune_unsteered_bs8; do
    python -m src.eval.run_eval --config configs/$c.yaml
  done
  echo "== Stage 9: test split (frozen configs)"
  for c in final final_unsteered_bs16 final_capability; do
    python -m src.eval.run_eval --config configs/$c.yaml
  done
fi
analysis
