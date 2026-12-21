#!/usr/bin/env bash
# Self-contained single-GPU RTX 4090 (24 GB) launcher for ConPAREX Phase 1 (C7a + C7b + Offline Grading).
#
# Automatically:
#   1. Exports prompts.jsonl + offline private gold sidecar from CELLS_ROOT (single cell or cross-domain);
#   2. Launches `vllm serve ... --enable-prefix-caching` on GPU 0 with guaranteed cleanup trap;
#   3. Runs C7a continuous-batching & APC calibration -> calibrated_hw.json;
#   4. Runs C7b live bursty concurrent serving across POLICIES (resume-safe via --skip-existing);
#   5. Runs offline paired endpoint-disagreement & gold grading + publication figures;
#   6. Packs `${OUT}_results.tgz`.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CELLS_ROOT="${CELLS_ROOT:-/mnt/primary/early-exit/main-experiments/cells}"
CONDA_ENV="${CONDA_ENV:-conparex-vllm}"
MODEL="${MODEL:-deepseek-ai/DeepSeek-R1-Distill-Llama-8B}"
CELL_MODEL="${CELL_MODEL:-r1-distill-llama-8b}"
CELL_DATASET="${CELL_DATASET:-mmlu_pro}"
PLAN_PATH="${PLAN_PATH:-}"
CROSS_DOMAIN_DATASETS="${CROSS_DOMAIN_DATASETS:-}"
BASE_HW="${BASE_HW:-$REPO_ROOT/configs/hardware_rtx4090_24gb.json}"
OUT="${OUT:-/mnt/primary/early-exit/main-experiments/dynamic_parex/live4090_$(date +%Y%m%d_%H%M%S)}"
PORT="${PORT:-8000}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-14336}"
HEALTH_TIMEOUT_S="${HEALTH_TIMEOUT_S:-900}"
MAX_BUDGET="${MAX_BUDGET:-}"
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"
RUN_CALIBRATE="${RUN_CALIBRATE:-1}"
LOAD_SCALE="${LOAD_SCALE:-1.0}"
ARRIVAL_RPS="${ARRIVAL_RPS:-auto}"
SLO_S="${SLO_S:-auto}"
WAVE_PROFILE="${WAVE_PROFILE:-5phase}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-12}"
MAX_ANSWER_TOKENS="${MAX_ANSWER_TOKENS:-64}"
KV_SHED_WATERMARK="${KV_SHED_WATERMARK:-0.92}"
LIMIT="${LIMIT:-160}"
STAGE_LIMIT="${STAGE_LIMIT:-60}"
ARRIVAL_SEED="${ARRIVAL_SEED:-777}"
POLICIES="${POLICIES:-full deer laser static_parex static_parex_shed conparex_no_shed conparex}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

export OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

if command -v conda >/dev/null 2>&1 && [[ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV" ]]; then
  set +u
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV"
  set -u
fi

mkdir -p "$OUT"
echo "=== ConPAREX Phase 1 Live RTX 4090 Runner ==="
echo "MODEL:         $MODEL"
echo "GPU_MEM_UTIL:  $GPU_MEM_UTIL"
echo "MAX_MODEL_LEN: $MAX_MODEL_LEN"
echo "OUT:           $OUT"
echo "POLICIES:      $POLICIES"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true

# 1. Discover & export live prompts (read-only on CELLS_ROOT)
PROMPTS_JSONL="${PROMPTS_JSONL:-$OUT/live_prompts.jsonl}"
GOLD_JSON="${PROMPTS_JSONL%.jsonl}_private_gold.json"
CELL_DIRS_FOR_CAL=()

if [[ ! -f "$PROMPTS_JSONL" ]]; then
  if [[ -n "$CROSS_DOMAIN_DATASETS" ]]; then
    PLAN_LIST=()
    for DS in $CROSS_DOMAIN_DATASETS; do
      P_FOUND="$(python - "$CELLS_ROOT" "$CELL_MODEL" "$DS" <<'PY'
import sys
from dynamic_parex.store_adapter import discover_server_cells
found = discover_server_cells(sys.argv[1], models=[sys.argv[2]], datasets=[sys.argv[3]])
if not found:
    raise SystemExit(f"Cell not found: model={sys.argv[2]} dataset={sys.argv[3]} under {sys.argv[1]}")
print(found[0][0] / "plan.json")
PY
)"
      PLAN_LIST+=("$P_FOUND")
      CELL_DIRS_FOR_CAL+=("$(dirname "$P_FOUND")")
    done
    EXP_CMD=(
      python -m dynamic_parex.live.export_prompts
      --plans "${PLAN_LIST[@]}"
      --model "$MODEL"
      --out "$PROMPTS_JSONL"
      --stage-limit "$STAGE_LIMIT"
    )
    if [[ -n "$MAX_BUDGET" ]]; then
      EXP_CMD+=(--max-budget "$MAX_BUDGET")
    fi
    "${EXP_CMD[@]}"
  else
    if [[ -z "$PLAN_PATH" ]]; then
      PLAN_PATH="$(python - "$CELLS_ROOT" "$CELL_MODEL" "$CELL_DATASET" <<'PY'
import sys
from dynamic_parex.store_adapter import discover_server_cells
found = discover_server_cells(sys.argv[1], models=[sys.argv[2]], datasets=[sys.argv[3]])
if not found:
    raise SystemExit(f"Cell not found: model={sys.argv[2]} dataset={sys.argv[3]} under {sys.argv[1]}")
print(found[0][0] / "plan.json")
PY
)"
    fi
    CELL_DIRS_FOR_CAL+=("$(dirname "$PLAN_PATH")")
    EXP_CMD=(
      python -m dynamic_parex.live.export_prompts
      --plan "$PLAN_PATH"
      --model "$MODEL"
      --out "$PROMPTS_JSONL"
      --limit "$LIMIT"
    )
    if [[ -n "$MAX_BUDGET" ]]; then
      EXP_CMD+=(--max-budget "$MAX_BUDGET")
    fi
    "${EXP_CMD[@]}"
  fi
else
  META_JSON="${PROMPTS_JSONL%.jsonl}_meta.json"
  if [[ -f "$META_JSON" ]]; then
    while IFS= read -r cdir; do
      [[ -n "$cdir" ]] && CELL_DIRS_FOR_CAL+=("$cdir")
    done < <(python - "$META_JSON" <<'PY'
import json, pathlib, sys
m = json.loads(open(sys.argv[1]).read())
for sp in m.get("source_plans", []):
    print(pathlib.Path(sp).parent)
PY
)
  fi
fi

# Ensure MAX_MODEL_LEN covers the longest exported prompt + budget + answer guard
META_JSON="${PROMPTS_JSONL%.jsonl}_meta.json"
if [[ -f "$META_JSON" ]]; then
  REQ_LEN="$(python - "$META_JSON" <<'PY'
import json, sys
print(int(json.loads(open(sys.argv[1]).read()).get("max_required_model_len", 0)))
PY
)"
  if [[ "$REQ_LEN" -gt "$MAX_MODEL_LEN" ]]; then
    NEW_LEN=$(( ((REQ_LEN + 511) / 512) * 512 ))
    echo "NOTE: Bumping MAX_MODEL_LEN from $MAX_MODEL_LEN to $NEW_LEN to fit max_required_model_len=$REQ_LEN"
    MAX_MODEL_LEN="$NEW_LEN"
  fi
fi

# 2. Start local vLLM server with Automatic Prefix Caching & guaranteed shutdown trap
VLLM_PID=""
cleanup() {
  if [[ -n "$VLLM_PID" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "Stopping vLLM server (pid=$VLLM_PID)..."
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

VLLM_LOG="$OUT/vllm_server.log"
VLLM_CMD=(
  vllm serve "$MODEL"
  --dtype bfloat16
  --enable-prefix-caching
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --max-model-len "$MAX_MODEL_LEN"
  --host 127.0.0.1
  --port "$PORT"
)
if [[ -n "$VLLM_EXTRA_ARGS" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=($VLLM_EXTRA_ARGS)
  VLLM_CMD+=("${EXTRA_ARR[@]}")
fi

echo "=== Starting vLLM server on 127.0.0.1:${PORT} ==="
"${VLLM_CMD[@]}" >"$VLLM_LOG" 2>&1 &
VLLM_PID=$!

BASE_URL="http://127.0.0.1:${PORT}"
READY=0
MAX_POLLS=$(( (HEALTH_TIMEOUT_S + 1) / 2 ))
for i in $(seq 1 "$MAX_POLLS"); do
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "ERROR: vLLM exited prematurely! Last 80 lines of $VLLM_LOG:" >&2
    tail -n 80 "$VLLM_LOG" >&2 || true
    exit 1
  fi
  if curl -fsS "${BASE_URL}/health" >/dev/null 2>&1; then
    READY=1
    echo "vLLM server is healthy after $((i * 2))s."
    break
  fi
  if (( i % 15 == 0 )); then
    echo "  waiting for vLLM startup ($((i * 2))s / ${HEALTH_TIMEOUT_S}s)..."
  fi
  sleep 2
done
if [[ "$READY" -ne 1 ]]; then
  echo "ERROR: vLLM health check timed out after ${HEALTH_TIMEOUT_S}s! Tail of $VLLM_LOG:" >&2
  tail -n 80 "$VLLM_LOG" >&2 || true
  exit 1
fi

# 3. C7a GPU Calibration (measures real TPOT, batch_alpha, kv_alpha, APC speedup & optional cap_rps)
if [[ "$RUN_CALIBRATE" == "1" ]]; then
  if [[ "$SKIP_EXISTING" == "1" && -f "$OUT/calibrated_hw.json" && -f "$OUT/calibration_report.json" ]]; then
    echo "=== [SKIP] C7a calibration already present in $OUT ==="
  else
    echo "=== C7a: Live RTX 4090 Continuous-Batching & APC Calibration ==="
    CAL_CMD=(
      python -m dynamic_parex.live.calibrate_gpu
      --base-url "$BASE_URL"
      --model "$MODEL"
      --base-hw "$BASE_HW"
      --out "$OUT/calibrated_hw.json"
      --report "$OUT/calibration_report.json"
      --load-scale "$LOAD_SCALE"
    )
    if [[ "${#CELL_DIRS_FOR_CAL[@]}" -gt 0 ]]; then
      CAL_CMD+=(--cell-dir "${CELL_DIRS_FOR_CAL[@]}")
    fi
    "${CAL_CMD[@]}"
  fi
fi

# Resolve auto ARRIVAL_RPS / SLO_S from calibration report if requested
if [[ "$ARRIVAL_RPS" == "auto" ]]; then
  if [[ -f "$OUT/calibration_report.json" ]]; then
    ARRIVAL_RPS="$(python - "$OUT/calibration_report.json" <<'PY'
import json, sys
d = json.loads(open(sys.argv[1]).read())
print(f"{float(d.get('recommended_arrival_rps', 0.16)):.5f}")
PY
)"
  else
    ARRIVAL_RPS="0.16"
  fi
fi
if [[ "$SLO_S" == "auto" ]]; then
  if [[ -f "$OUT/calibration_report.json" ]]; then
    SLO_S="$(python - "$OUT/calibration_report.json" <<'PY'
import json, sys
d = json.loads(open(sys.argv[1]).read())
print(f"{float(d.get('calibrated_slo_e2e_s', 45.0)):.2f}")
PY
)"
  else
    SLO_S="45.0"
  fi
fi

# Resolve real GPU KV pool token capacity from vLLM startup log (GPU blocks * 16) or calibrated_hw.json
LIVE_KV_CAP="${LIVE_KV_CAP:-auto}"
if [[ "$LIVE_KV_CAP" == "auto" ]]; then
  LIVE_KV_CAP="$(python - "$VLLM_LOG" "$OUT/calibrated_hw.json" <<'PY'
import json, pathlib, re, sys
vllm_log = pathlib.Path(sys.argv[1])
hw_json = pathlib.Path(sys.argv[2])
if vllm_log.is_file():
    txt = vllm_log.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"#\s*GPU blocks:\s*(\d+)", txt)
    if m:
        print(int(m.group(1)) * 16)
        raise SystemExit(0)
if hw_json.is_file():
    d = json.loads(hw_json.read_text(encoding="utf-8"))
    if "kv_capacity_tokens" in d:
        print(int(d["kv_capacity_tokens"]))
        raise SystemExit(0)
print(46080)
PY
)"
fi

echo "=== Resolved Live Serving Parameters: ARRIVAL_RPS=$ARRIVAL_RPS, SLO_S=$SLO_S, WAVE=$WAVE_PROFILE, MAX_CONC=$MAX_CONCURRENCY, LIVE_KV_CAP=$LIVE_KV_CAP ==="

# 4. C7b Live Concurrent Bursty Serving
EFFECTIVE_LIMIT="$(wc -l < "$PROMPTS_JSONL" | tr -d '[:space:]')"
for POL in $POLICIES; do
  echo "=== [C7b] Running live policy: $POL (n=$EFFECTIVE_LIMIT) ==="
  RUN_CMD=(
    python -m dynamic_parex.live.vllm_runner
    --base-url "$BASE_URL"
    --model "$MODEL"
    --prompts-jsonl "$PROMPTS_JSONL"
    --policy "$POL"
    --arrival-rps "$ARRIVAL_RPS"
    --bursty
    --wave-profile "$WAVE_PROFILE"
    --arrival-seed "$ARRIVAL_SEED"
    --max-concurrency "$MAX_CONCURRENCY"
    --max-answer-tokens "$MAX_ANSWER_TOKENS"
    --kv-shed-watermark "$KV_SHED_WATERMARK"
    --kv-capacity-tokens "$LIVE_KV_CAP"
    --slo-s "$SLO_S"
    --limit "$EFFECTIVE_LIMIT"
    --wait-idle
    --warmup
    --out "$OUT"
  )
  if [[ "$SKIP_EXISTING" == "1" ]]; then
    RUN_CMD+=(--skip-existing)
  fi
  "${RUN_CMD[@]}"
done

# 5. Stop vLLM before post-processing & offline grading
cleanup
VLLM_PID=""

echo "=== Offline Paired Endpoint-Disagreement & Gold Grading ==="
GRADE_CMD=(python -m dynamic_parex.live.grade_live --dir "$OUT")
if [[ -f "$GOLD_JSON" ]]; then
  GRADE_CMD+=(--private-gold "$GOLD_JSON")
fi
"${GRADE_CMD[@]}"

# 6. Pack archive
echo "=== Packing live archive ==="
tar -czf "${OUT}_results.tgz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
echo "DONE: ${OUT}_results.tgz"
