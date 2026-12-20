#!/usr/bin/env bash
# Phase 0 CPU Runner: executes E1-E6 continuous-batching simulations on existing server trace stores.
# Zero GPU required; read-only on CELLS_ROOT; writes to fresh OUT directory.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CELLS_ROOT="${CELLS_ROOT:-/mnt/primary/early-exit/main-experiments/cells}"
CONDA_ENV="${CONDA_ENV:-edge-early-exit-v2}"
HW_PROFILE="${HW_PROFILE:-$REPO_ROOT/configs/hardware_rtx4090_24gb.json}"
OUT="${OUT:-/mnt/primary/early-exit/main-experiments/dynamic_parex/phase0_$(date +%Y%m%d_%H%M%S)}"
EXPERIMENTS="${EXPERIMENTS:-E1,E2,E3,E4,E5,E6}"
SEEDS="${SEEDS:-0-4}"
MODELS="${MODELS:-r1-distill-llama-8b qwen3.5-9b}"
DATASETS="${DATASETS:-gsm8k math500_clean mmlu_pro}"
EVERY="${EVERY:-512}"
E3_STAGE_REQUESTS="${E3_STAGE_REQUESTS:-400}"
LYAP_V="${LYAP_V:-5.0}"
MAX_REQUESTS="${MAX_REQUESTS:-}"

# Keep BLAS single-threaded for deterministic timing and clean multi-process CPU scaling
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

if command -v conda >/dev/null 2>&1 && [[ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV" ]]; then
  set +u
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV"
  set -u
fi

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

echo "=== Phase 0 Lyapunov-PAREX Replay ==="
echo "CELLS_ROOT:  $CELLS_ROOT"
echo "HW_PROFILE:  $HW_PROFILE"
echo "OUT:         $OUT"
echo "EXPERIMENTS: $EXPERIMENTS"
echo "SEEDS:       $SEEDS"
echo "MODELS:      $MODELS"
echo "DATASETS:    $DATASETS"

CMD=(
  python -m dynamic_parex.cli run-server
  --cells-root "$CELLS_ROOT"
  --out "$OUT"
  --hw "$HW_PROFILE"
  --experiments "$EXPERIMENTS"
  --seeds "$SEEDS"
  --every "$EVERY"
  --e3-stage-requests "$E3_STAGE_REQUESTS"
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
