#!/usr/bin/env bash
# Targeted Go/No-Go Recheck Runner (Fixed Preemption-Resume & Resource Conservation).
# Runs Block R1 (Static-EWMA sweep + SimpleLoadRule + Lyapunov +/- KV Shedding) and
# Block R2 (2x3 Decoupled KV Shedding Factorial) on specified server cells, then packs results.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CELLS_ROOT="${CELLS_ROOT:-/mnt/primary/early-exit/main-experiments/cells}"
CONDA_ENV="${CONDA_ENV:-dynamic-parex-cpu}"
HW_PROFILE="${HW_PROFILE:-$REPO_ROOT/configs/hardware_rtx4090_24gb.json}"
OUT="${OUT:-/mnt/primary/early-exit/main-experiments/dynamic_parex/recheck_$(date +%Y%m%d_%H%M%S)}"
SEEDS="${SEEDS:-0-4}"
MODELS="${MODELS:-r1-distill-llama-8b}"
DATASETS="${DATASETS:-mmlu_pro}"
LOAD_SCALES="${LOAD_SCALES:-1.0}"
KV_CAPACITIES="${KV_CAPACITIES:-16384,32768,46080}"
EVERY="${EVERY:-512}"
LYAP_V="${LYAP_V:-5.0}"
MAX_REQUESTS="${MAX_REQUESTS:-}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg

if command -v conda >/dev/null 2>&1 && [[ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV" ]]; then
  set +u
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV"
  set -u
fi

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

echo "=== Targeted Go/No-Go Recheck (Fixed Simulator) ==="
echo "CELLS_ROOT:    $CELLS_ROOT"
echo "HW_PROFILE:    $HW_PROFILE"
echo "OUT:           $OUT"
echo "MODELS:        $MODELS"
echo "DATASETS:      $DATASETS"
echo "SEEDS:         $SEEDS"
echo "LOAD_SCALES:   $LOAD_SCALES"
echo "KV_CAPACITIES: $KV_CAPACITIES"

CMD=(
  python -m dynamic_parex.cli recheck
  --cells-root "$CELLS_ROOT"
  --out "$OUT"
  --hw "$HW_PROFILE"
  --seeds "$SEEDS"
  --load-scales "$LOAD_SCALES"
  --kv-capacities "$KV_CAPACITIES"
  --every "$EVERY"
  --V "$LYAP_V"
)

if [[ -n "$MODELS" ]]; then
  # shellcheck disable=SC2206
  MODEL_ARR=($MODELS)
  CMD+=(--models "${MODEL_ARR[@]}")
fi
if [[ -n "$DATASETS" ]]; then
  # shellcheck disable=SC2206
  DS_ARR=($DATASETS)
  CMD+=(--datasets "${DS_ARR[@]}")
fi
if [[ -n "$MAX_REQUESTS" ]]; then
  CMD+=(--max-requests "$MAX_REQUESTS")
fi

"${CMD[@]}"

echo "=== Packing summary archive ==="
tar -czf "${OUT}_results.tgz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
echo "DONE: ${OUT}_results.tgz"
