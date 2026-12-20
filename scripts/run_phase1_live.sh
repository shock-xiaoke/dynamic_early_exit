#!/usr/bin/env bash
# Phase 1 Live GPU Serving Runner (E7a Hardware Calibration + E7b Live vLLM Bursty Serving).
# Assumes a live vLLM server with Automatic Prefix Caching (--enable-prefix-caching) is reachable at BASE_URL.
#
# Example vLLM launch on RTX 4090 (24 GB):
#   CUDA_VISIBLE_DEVICES=0 vllm serve deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --dtype bfloat16 --enable-prefix-caching --gpu-memory-utilization 0.90 \
#     --max-model-len 10240 --port 8000
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
MODEL="${MODEL:-deepseek-ai/DeepSeek-R1-Distill-Llama-8B}"
BASE_HW="${BASE_HW:-$REPO_ROOT/configs/hardware_rtx4090_24gb.json}"
PROMPTS_JSONL="${PROMPTS_JSONL:-}"
OUT="${OUT:-/mnt/primary/early-exit/main-experiments/dynamic_parex/phase1_live_$(date +%Y%m%d_%H%M%S)}"
ARRIVAL_RPS="${ARRIVAL_RPS:-0.35}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-12}"
SLO_S="${SLO_S:-45.0}"
LYAP_V="${LYAP_V:-5.0}"
LIMIT="${LIMIT:-200}"
STEP="${STEP:-all}"

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT"

if [[ "$STEP" == "calibrate" || "$STEP" == "all" ]]; then
  echo "=== E7a: Live GPU Calibration ==="
  python -m dynamic_parex.live.calibrate_gpu \
    --base-url "$BASE_URL" \
    --model "$MODEL" \
    --base-hw "$BASE_HW" \
    --out "$OUT/calibrated_hw.json" \
    --report "$OUT/calibration_report.json"
fi

if [[ "$STEP" == "serve" || "$STEP" == "all" ]]; then
  if [[ -z "$PROMPTS_JSONL" || ! -f "$PROMPTS_JSONL" ]]; then
    echo "ERROR: Set PROMPTS_JSONL=/path/to/prompts.jsonl (each line: {task_id, rendered_prompt, budget, prompt_tokens})" >&2
    exit 1
  fi
  echo "=== E7b: Live Bursty Serving Comparison ==="
  for POL in full deer laser static_parex lyapunov_parex; do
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
      --V "$LYAP_V" \
      --limit "$LIMIT" \
      --out "$OUT"
  done
fi

echo "=== Phase 1 Complete: $OUT ==="
