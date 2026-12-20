#!/usr/bin/env bash
# ConPAREX Phase 0 CPU Runner (C1-C6) on existing server trace stores.
# Zero GPU required; read-only on CELLS_ROOT; writes to fresh OUT directory + auto-audits & packs .tgz.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CELLS_ROOT="${CELLS_ROOT:-/mnt/primary/early-exit/main-experiments/cells}"
CONDA_ENV="${CONDA_ENV:-dynamic-parex-cpu}"
HW_PROFILE="${HW_PROFILE:-$REPO_ROOT/configs/hardware_rtx4090_24gb.json}"
OUT="${OUT:-/mnt/primary/early-exit/main-experiments/dynamic_parex/conparex_$(date +%Y%m%d_%H%M%S)}"
EXPERIMENTS="${EXPERIMENTS:-C1,C2,C3,C4,C5,C6}"
SEEDS="${SEEDS:-0-4}"
ROTATIONS="${ROTATIONS:-0-2}"
MODELS="${MODELS:-r1-distill-llama-8b}"
DATASETS="${DATASETS:-gsm8k math500_clean mmlu_pro}"
KV_CAPACITIES="${KV_CAPACITIES:-16384,24576,32768,46080}"
C1_LOADS="${C1_LOADS:-}"
C2_SCALES="${C2_SCALES:-}"
C4_STAGE_REQUESTS="${C4_STAGE_REQUESTS:-500}"
EVERY="${EVERY:-512}"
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

echo "=== ConPAREX Phase 0 Suite ==="
echo "CELLS_ROOT:    $CELLS_ROOT"
echo "HW_PROFILE:    $HW_PROFILE"
echo "OUT:           $OUT"
echo "EXPERIMENTS:   $EXPERIMENTS"
echo "MODELS:        $MODELS"
echo "DATASETS:      $DATASETS"
echo "SEEDS:         $SEEDS"
echo "ROTATIONS:     $ROTATIONS"
echo "KV_CAPACITIES: $KV_CAPACITIES"

CMD=(
  python -m dynamic_parex.cli conparex-server
  --cells-root "$CELLS_ROOT"
  --out "$OUT"
  --hw "$HW_PROFILE"
  --experiments "$EXPERIMENTS"
  --seeds "$SEEDS"
  --rotations "$ROTATIONS"
  --kv-capacities "$KV_CAPACITIES"
  --c4-stage-requests "$C4_STAGE_REQUESTS"
  --every "$EVERY"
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
if [[ -n "$C1_LOADS" ]]; then
  CMD+=(--c1-loads "$C1_LOADS")
fi
if [[ -n "$C2_SCALES" ]]; then
  CMD+=(--c2-scales "$C2_SCALES")
fi
if [[ -n "$MAX_REQUESTS" ]]; then
  CMD+=(--max-requests "$MAX_REQUESTS")
fi

STATUS=0
"${CMD[@]}" || STATUS=$?

echo "=== Packing archive ==="
if [[ -d "$OUT" ]]; then
  tar -czf "${OUT}_results.tgz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
  echo "DONE: ${OUT}_results.tgz (experiment exit status: $STATUS)"
fi
exit "$STATUS"
