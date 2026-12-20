#!/usr/bin/env bash
# ConPAREX Phase 1 Live GPU Serving Runner (C7a Hardware Calibration + C7b Live vLLM APC Serving).
# Assumes a live vLLM server with Automatic Prefix Caching (--enable-prefix-caching) at BASE_URL.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
MODEL="${MODEL:-deepseek-ai/DeepSeek-R1-Distill-Llama-8B}"
BASE_HW="${BASE_HW:-$REPO_ROOT/configs/hardware_rtx4090_24gb.json}"
PROMPTS_JSONL="${PROMPTS_JSONL:-}"
OUT="${OUT:-/mnt/primary/early-exit/main-experiments/dynamic_parex/conparex_live_$(date +%Y%m%d_%H%M%S)}"
ARRIVAL_RPS="${ARRIVAL_RPS:-0.35}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-12}"
SLO_S="${SLO_S:-45.0}"
LIMIT="${LIMIT:-200}"
STEP="${STEP:-all}"

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT"

if [[ "$STEP" == "calibrate" || "$STEP" == "all" ]]; then
  echo "=== C7a: Live GPU Calibration ==="
  python -m dynamic_parex.live.calibrate_gpu \
    --base-url "$BASE_URL" \
    --model "$MODEL" \
    --base-hw "$BASE_HW" \
    --out "$OUT/calibrated_hw.json" \
    --report "$OUT/calibration_report.json"
fi

if [[ "$STEP" == "serve" || "$STEP" == "all" ]]; then
  if [[ -z "$PROMPTS_JSONL" || ! -f "$PROMPTS_JSONL" ]]; then
    echo "ERROR: Set PROMPTS_JSONL=/path/to/prompts.jsonl (export via dynamic_parex.live.export_prompts)" >&2
    exit 1
  fi
  echo "=== C7b: Live Bursty Serving Comparison (ConPAREX vs Baselines) ==="
  for POL in full deer laser static_parex conparex_no_shed conparex; do
    echo "--- Running live policy: $POL ---"
    python -m dynamic_parex.live.vllm_runner \
      --base-url "$BASE_URL" \
      --model "$MODEL" \
      --prompts-jsonl "$PROMPTS_JSONL" \
      --policy "$POL" \
      --arrival-rps "$ARRIVAL_RPS" \
      --bursty \
      --max-concurrency "$MAX_CONCURRENCY" \
      --slo-s "$SLO_S" \
      --limit "$LIMIT" \
      --out "$OUT"
  done
fi

echo "=== Phase 1 Complete: $OUT ==="
