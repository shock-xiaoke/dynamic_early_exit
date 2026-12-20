# 服务器运行手册

仓库：https://github.com/shock-xiaoke/dynamic_early_exit

GitHub 仓库名为 `dynamic_early_exit`，Python 包和命令名仍为 `dynamic_parex` / `dynamic-parex`。
先跑 Phase 0：CPU 仿真复用已有真实轨迹，不加载模型、不需要 GPU、不修改原始数据。
Phase 1 是可选 vLLM HTTP 工具，本次尚未进行真实 GPU 验证。研究主张与验证范围见 [VALIDATION.md](VALIDATION.md)。

## 1. 克隆、安装和预检

以下假设 stores 位于 `/mnt/primary/early-exit/main-experiments/cells`。若不同，修改 `CELLS_ROOT`。
创建独立 CPU 环境，避免更改旧论文环境。

```bash
export DP_ROOT=/mnt/primary/early-exit/code/dynamic_early_exit
mkdir -p "$(dirname "$DP_ROOT")"
git clone https://github.com/shock-xiaoke/dynamic_early_exit.git "$DP_ROOT"
cd "$DP_ROOT"

conda create -n dynamic-parex-cpu python=3.11 -y
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dynamic-parex-cpu
python -m pip install -e ".[dev]"

export CONDA_ENV=dynamic-parex-cpu
export CELLS_ROOT=/mnt/primary/early-exit/main-experiments/cells
export MPLBACKEND=Agg
bash scripts/preflight_server.sh
python -m pytest -q
```

后续登录时重新激活环境并设置上述环境变量。无 conda 时可用 `python3 -m venv .venv` 和 `source .venv/bin/activate`，再安装相同依赖；脚本支持没有 conda 的环境。

两项兼容测试依赖另外提供的旧代码和数据，服务器上可能显示 `SKIPPED`，不影响 Phase 0。需要运行时设置：

```bash
export APEE_V03_SRC=/absolute/path/to/apee_paper_v03_dev/src
export APEE_TRACE_STORE=/absolute/path/to/apee_paper_v03_dev/data/traces_v1
python -m pytest -q tests/test_parity_v03.py -rs
```

无数据也能运行合成检查：

```bash
python -m dynamic_parex.cli smoke --out outputs/synthetic_smoke
```

合成结果标记为 `synthetic_smoke_only`，不能作为真实模型性能结果。

## 2. 输入数据

每个 cell 需要 `plan.json` 和 `store/manifest.json`，以及 `store/public/traces_block*.jsonl.gz`；评估 gold accuracy 还需要 `store/private/gold_block*.jsonl.gz`。
程序按 plan 中的 `cell.model`、`cell.dataset` 筛选，并验证 manifest 中记录的哈希。目录名可以带后缀，例如 `mmlu_pro__long5000-v1`，筛选值以 plan 中的 `mmlu_pro` 为准。
数据、模型权重和旧论文代码不在仓库中。gold 供私密评估使用，不作为策略输入。

## 3. 单模型、单数据集 Pilot

```bash
cd "$DP_ROOT"
set -o pipefail
RUN_ID=$(date +%Y%m%d_%H%M%S)
export OUT=/mnt/primary/early-exit/main-experiments/dynamic_parex/pilot_r1_gsm8k_${RUN_ID}
mkdir -p "$(dirname "$OUT")"

MODELS="r1-distill-llama-8b" DATASETS="gsm8k" \
EXPERIMENTS="E1,E2,E6" SEEDS="0" MAX_REQUESTS="300" \
bash scripts/run_phase0_server.sh 2>&1 | tee "${OUT}.log"
```

只检查数值审计链路时，改为 `EXPERIMENTS="E6" MAX_REQUESTS="100"`。不保证固定分钟数。
`MAX_REQUESTS` 限制每条回放流的请求数，不限制 store 的载入内存，也不减少实验参数组合数。

检查输出：

```bash
python - "$OUT" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
a = json.loads((p / "theorem_audit_summary.json").read_text())
print(json.dumps(a, indent=2))
assert a["total_audited_runs"] > 0, "No runs were audited"
assert a["theorem1_all_passed"], "Numerical audit failed"
print("Figures:", len(list(p.rglob("*.png"))))
PY
ls -lh "${OUT}_results.tgz" "${OUT}.log"
```

输出包含各实验 CSV、审计 JSON、图表和 `${OUT}_results.tgz`。审计通过只说明这些运行中的数值不变量检查通过，不代替数学证明或真实 GPU 性能验证。
使用新的输出目录，避免混合不同版本的结果。长任务可在 `tmux` 中运行。

## 4. 正式 Phase 0

Pilot 检查通过后再扩大。两个模型分别运行，避免把单一模型硬件参数用于所有模型。
默认硬件 JSON 是未标定的模拟假设；可以模拟对应配置，但不能将结果表述为对应硬件实测。

```bash
cd "$DP_ROOT"
RUN_ID=$(date +%Y%m%d_%H%M%S)
HW_PROFILE="$DP_ROOT/configs/hardware_rtx4090_24gb.json" \
OUT="/mnt/primary/early-exit/main-experiments/dynamic_parex/phase0_r1_${RUN_ID}" \
MODELS="r1-distill-llama-8b" DATASETS="gsm8k math500_clean mmlu_pro" \
EXPERIMENTS="E1,E2,E3,E4,E5,E6" SEEDS="0-4" E3_STAGE_REQUESTS="500" \
bash scripts/run_phase0_server.sh
```

```bash
cd "$DP_ROOT"
RUN_ID=$(date +%Y%m%d_%H%M%S)
HW_PROFILE="$DP_ROOT/configs/hardware_rtx4090_24gb_qwen35.json" \
OUT="/mnt/primary/early-exit/main-experiments/dynamic_parex/phase0_qwen35_${RUN_ID}" \
MODELS="qwen3.5-9b" DATASETS="gsm8k math500_clean mmlu_pro" \
EXPERIMENTS="E1,E2,E3,E4,E5,E6" SEEDS="0-4" E3_STAGE_REQUESTS="500" \
bash scripts/run_phase0_server.sh
```

大显存模拟对照可将 `HW_PROFILE` 改为 `$DP_ROOT/configs/hardware_a6000_48gb.json`。

## 5. 可选 Phase 1：服务器 GPU 工具

不是 Phase 0 的前置条件。在独立 Linux GPU 环境安装适配服务器 CUDA/驱动的 vLLM：

```bash
conda create -n dynamic-parex-vllm python=3.12 -y
conda activate dynamic-parex-vllm
cd "$DP_ROOT"
python -m pip install vllm
python -m pip install -e ".[dev,live]"
```

终端一启动模型；也可将模型 ID 换为已有的本地权重路径：

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --dtype bfloat16 --enable-prefix-caching --gpu-memory-utilization 0.90 \
  --max-model-len 10240 --port 8000
```

终端二激活同一环境，重新设置 `DP_ROOT`、`CELLS_ROOT`，运行初步标定：

```bash
cd "$DP_ROOT"
STEP=calibrate MODEL="deepseek-ai/DeepSeek-R1-Distill-Llama-8B" \
OUT=/mnt/primary/early-exit/main-experiments/dynamic_parex/phase1_r1 \
bash scripts/run_phase1_live.sh
```

导出 prompt 并比较策略：

```bash
export PROMPTS_JSONL=/mnt/primary/early-exit/main-experiments/dynamic_parex/live_prompts_r1_math200.jsonl
python -m dynamic_parex.live.export_prompts \
  --plan "$CELLS_ROOT/r1-distill-llama-8b__math500_clean/plan.json" \
  --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B --out "$PROMPTS_JSONL" --limit 200

STEP=serve ARRIVAL_RPS=0.35 MAX_CONCURRENCY=12 SLO_S=45.0 LYAP_V=5.0 LIMIT=200 \
OUT=/mnt/primary/early-exit/main-experiments/dynamic_parex/phase1_r1 \
bash scripts/run_phase1_live.sh
```

输出 `live_*_requests.csv` 和 `live_*_summary.json`。当前不提供真实 disagreement/gold accuracy 或 streaming TTFT。HTTP 分段生成不保证与一次连续采样轨迹完全一致；APC 命中、KV 驻留和优雅早停效果需要实测。初步标定 JSON 也不能代替独立的模拟器保真度验证，详见 VALIDATION.md。

## 6. 更新代码

```bash
cd "$DP_ROOT"
git pull --ff-only
python -m pip install -e ".[dev]"
git rev-parse HEAD
```

记录每次运行的 commit SHA，原始 stores 保持只读，结果写到独立目录。

## 7. 针对性复核：recheck

此入口复用既有轨迹，运行静态EWMA目标扫描、简单负载规则、Lyapunov控制，以及三类控制器各自开启/关闭KV优雅早停的对照。无需GPU或重新采集轨迹。修复版改变了抢占恢复、资源记账及动态控制器默认增益，结果应写入新目录。

先按第6节更新并激活 `dynamic-parex-cpu` 环境，然后设置：

```bash
export CONDA_ENV=dynamic-parex-cpu
export CELLS_ROOT=/mnt/primary/early-exit/main-experiments/cells
cd "$DP_ROOT"
unset MAX_REQUESTS
python -m dynamic_parex.cli recheck --help
```

R1-MMLU：

```bash
RUN_ID=$(date +%Y%m%d_%H%M%S)
MODELS="r1-distill-llama-8b" DATASETS="mmlu_pro" \
HW_PROFILE="$DP_ROOT/configs/hardware_rtx4090_24gb.json" \
OUT="/mnt/primary/early-exit/main-experiments/dynamic_parex/recheck_r1_mmlu_${RUN_ID}" \
SEEDS="0-4" LOAD_SCALES="1.0" KV_CAPACITIES="16384,32768,46080" \
bash scripts/run_recheck_server.sh
```

Qwen-MATH：

```bash
RUN_ID=$(date +%Y%m%d_%H%M%S)
MODELS="qwen3.5-9b" DATASETS="math500_clean" \
HW_PROFILE="$DP_ROOT/configs/hardware_rtx4090_24gb_qwen35.json" \
OUT="/mnt/primary/early-exit/main-experiments/dynamic_parex/recheck_qwen_math_${RUN_ID}" \
SEEDS="0-4" LOAD_SCALES="1.0,2.5" KV_CAPACITIES="16384,24576,32768" \
bash scripts/run_recheck_server.sh
```

`LOAD_SCALES` 缩放整条突发到达曲线；R2的KV对照使用所给缩放值中的最大值。各方法在同一实验组合下使用相同到达流。

输出包括 `recheck_r1_pareto.csv`、`recheck_r2_kv_factorial.csv`、对应均值表及图，根目录有 `theorem_audit_summary.json`，并自动打包 `${OUT}_results.tgz`。
除了 `total_audited_runs > 0` 和 `theorem1_all_passed == true`，还应检查 `resource_conservation_passed == true`。当前资源/时间残差检查阈值为 `1e-8`。
