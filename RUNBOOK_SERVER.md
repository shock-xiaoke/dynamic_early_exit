# ConPAREX 服务器运行手册

仓库：https://github.com/shock-xiaoke/dynamic_early_exit

当前包版本为 `0.2.1`。本次审查修正见 [CONPAREX_CODE_REVIEW.md](CONPAREX_CODE_REVIEW.md)。Phase 0 的 C1—C6 使用已有真实模型轨迹进行 CPU 仿真，不加载LLM，不占用GPU。

## 0. 更新代码

如果四个Pod共用同一个代码目录，先在Pod 1执行本节，完成后再启动其他Pod；不要同时对同一个目录执行git更新。若代码目录不共享，每个Pod分别更新。

```bash
export DP_ROOT=/mnt/primary/early-exit/code/dynamic_early_exit
if [ ! -d "$DP_ROOT/.git" ]; then
  mkdir -p "$(dirname "$DP_ROOT")"
  git clone https://github.com/shock-xiaoke/dynamic_early_exit.git "$DP_ROOT"
fi
cd "$DP_ROOT"
git pull --ff-only
git rev-parse HEAD
```

原始数据仍需位于 `CELLS_ROOT` 下；每个cell有 `plan.json` 与 `store/manifest.json`、public traces、private gold。仓库不包含轨迹或模型权重。

## 1. 每个Pod的环境准备

在各Pod自己的终端或tmux会话执行。每个Pod必须能访问上述代码和原始数据目录。

```bash
set -eo pipefail
export DP_ROOT=/mnt/primary/early-exit/code/dynamic_early_exit
cd "$DP_ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda run -n dynamic-parex-cpu python --version >/dev/null 2>&1; then
  conda create -n dynamic-parex-cpu python=3.11 -y
fi
conda activate dynamic-parex-cpu
python -m pip install -e ".[dev]"

export CONDA_ENV=dynamic-parex-cpu
export CELLS_ROOT=/mnt/primary/early-exit/main-experiments/cells
export RESULT_ROOT=/mnt/primary/early-exit/main-experiments/dynamic_parex
export MPLBACKEND=Agg
export SEEDS="0-4"
export ROTATIONS="0-2"
export KV_CAPACITIES="16384,24576,32768,46080"
export C4_STAGE_REQUESTS=500
export RUN_TAG=$(date +%Y%m%d_%H%M%S)
unset MAX_REQUESTS C1_LOADS C2_SCALES
mkdir -p "$RESULT_ROOT"
bash scripts/preflight_server.sh
python -c 'import dynamic_parex; print(dynamic_parex.__version__)'
```

共享同一conda环境时，包安装可在Pod 1完成后供其他Pod复用；独立环境需各自安装。安装应在任务启动前完成。

先在一个Pod检查：

```bash
python -m pytest -v
```

本次交付的本地检查为32项通过。服务器缺少单独提供的旧版PAREX代码或开发trace store时，两项兼容测试会SKIP，不影响C1—C6。可用 `APEE_V03_SRC`、`APEE_TRACE_STORE` 指定它们。合成端到端测试已包含C1—C6及作图；如需单独保存合成检查结果：

```bash
python -m dynamic_parex.cli conparex-smoke --out outputs/conparex_smoke
```

合成结果仅用于检查流程，不用于论文性能表。

## 2. 四Pod正式运行

| Pod | 模型 | 实验 |
| --- | --- | --- |
| 1 | R1-Distill-Llama-8B | C1、C2、C4 |
| 2 | Qwen3.5-9B | C1、C2、C4 |
| 3 | R1-Distill-Llama-8B | C3、C5、C6 |
| 4 | Qwen3.5-9B | C3、C5、C6 |

每个Pod只执行自己的一段。所有正式命令取消 `MAX_REQUESTS` 限制；输出目录包含时间戳和Pod编号，不覆盖以前的四Pod实验。

### Pod 1

```bash
export MODELS="r1-distill-llama-8b"
export DATASETS="gsm8k math500_clean mmlu_pro"
export HW_PROFILE="$DP_ROOT/configs/hardware_rtx4090_24gb.json"
export OUT="$RESULT_ROOT/${RUN_TAG}_conparex_pod1_r1_C1C2C4"
EXPERIMENTS="C1,C2,C4" bash scripts/run_conparex_server.sh 2>&1 | tee "${OUT}.log"
```

### Pod 2

```bash
export MODELS="qwen3.5-9b"
export DATASETS="gsm8k math500_clean mmlu_pro"
export HW_PROFILE="$DP_ROOT/configs/hardware_rtx4090_24gb_qwen35.json"
export OUT="$RESULT_ROOT/${RUN_TAG}_conparex_pod2_qwen_C1C2C4"
EXPERIMENTS="C1,C2,C4" bash scripts/run_conparex_server.sh 2>&1 | tee "${OUT}.log"
```

### Pod 3

```bash
export MODELS="r1-distill-llama-8b"
export DATASETS="gsm8k math500_clean mmlu_pro"
export HW_PROFILE="$DP_ROOT/configs/hardware_rtx4090_24gb.json"
export OUT="$RESULT_ROOT/${RUN_TAG}_conparex_pod3_r1_C3C5C6"
EXPERIMENTS="C3,C5,C6" bash scripts/run_conparex_server.sh 2>&1 | tee "${OUT}.log"
```

### Pod 4

```bash
export MODELS="qwen3.5-9b"
export DATASETS="gsm8k math500_clean mmlu_pro"
export HW_PROFILE="$DP_ROOT/configs/hardware_rtx4090_24gb_qwen35.json"
export OUT="$RESULT_ROOT/${RUN_TAG}_conparex_pod4_qwen_C3C5C6"
EXPERIMENTS="C3,C5,C6" bash scripts/run_conparex_server.sh 2>&1 | tee "${OUT}.log"
```

默认C1负载：R1为0.5—1.6倍估算Full容量，Qwen为1.0—3.5倍；C2的Qwen突发流同时保留1.0与2.5倍。各方法在同一组合下使用相同到达流。C5并发扫描固定到达流和映射参数，仅改变物理并发上限及指定增益。三个预算轮换在C5增益扫描中使用，其他实验沿用默认轮换。

硬件JSON是模拟假设，不等同硬件实测。若单请求所需KV超过指定池大小，程序明确报错，需检查预算/显存配置；不会静默裁剪出一个无法运行的请求。

## 3. 每个Pod结束后的检查

```bash
python - "$OUT" <<'PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
a = json.loads((out / "conparex_audit_summary.json").read_text())
assert a["run_complete"], "这是部分结果，整轮尚未完成"
assert a["total_summary_rows"] > 0
assert a["total_audited_runs"] > 0
assert a["theorem1_all_passed"], "分数反馈数值检查未通过"
assert a["resource_conservation_passed"], "GPU/时间守恒检查未通过"
print("核验通过：", out)
print("运行汇总数：", a["total_summary_rows"], "控制器审计数：", a["total_audited_runs"])
print("恒等式残差：", a["max_abs_identity_residual"])
print("GPU守恒误差：", a["max_gpu_conservation_err_s"])
print("时间守恒误差：", a["max_timing_conservation_err_s"])
print("资源容差：", a["conservation_atol_s"], "+", a["conservation_rtol"], "×对应时间尺度")
PY
ls -lh "${OUT}_results.tgz" "${OUT}.log"
```

保留4份结果包和4份日志。归档包含 `run_config.json`，记录commit、是否有未提交修改、命令参数、硬件配置和输入store manifest哈希。脚本即使收到非零实验退出码，也会打包已写出的诊断结果，并保留非零退出状态；不能只看到tgz就认定成功。

C2同分歧表按种子分别在静态扫描范围内插值，超范围为NaN；它是描述性比较，不能把插值P95视作实际运行过的策略。C3另有 `c3_interactions.csv`，提供逐种子的差分交互量，正负由数据决定。C5振荡统计来自实际反馈更新前后的阈值。

## 4. 可选C7：服务器GPU上的HTTP集成工具

C7不是运行C1—C6的前置条件。本次没有真实GPU跑测；该工具按512-token分段请求，KV早停在HTTP操作之间生效，没有实现引擎内即时abort/缓存驱逐。跨策略APC缓存状态需独立控制；它不直接给出Gold准确率、完整推理分歧或streaming TTFT。

在独立环境中安装适配服务器驱动/CUDA的vLLM：

```bash
conda create -n dynamic-parex-vllm python=3.12 -y
conda activate dynamic-parex-vllm
cd "$DP_ROOT"
python -m pip install vllm
python -m pip install -e ".[dev,live]"
```

终端一：

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --dtype bfloat16 --enable-prefix-caching --gpu-memory-utilization 0.90 \
  --max-model-len 10240 --port 8000
```

终端二，激活同一环境并设置 `DP_ROOT`、`CELLS_ROOT`：

```bash
cd "$DP_ROOT"
export PROMPTS_JSONL=/mnt/primary/early-exit/main-experiments/dynamic_parex/live_prompts_r1_math200.jsonl
python -m dynamic_parex.live.export_prompts \
  --plan "$CELLS_ROOT/r1-distill-llama-8b__math500_clean/plan.json" \
  --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B --out "$PROMPTS_JSONL" --limit 200
STEP=all MODEL="deepseek-ai/DeepSeek-R1-Distill-Llama-8B" \
ARRIVAL_RPS=0.35 MAX_CONCURRENCY=12 SLO_S=45 LIMIT=200 \
OUT="/mnt/primary/early-exit/main-experiments/dynamic_parex/conparex_live_$(date +%Y%m%d_%H%M%S)" \
bash scripts/run_conparex_live.sh
```

先完成Phase 0的数据检查，再决定C7要支持哪项真实系统结论。初步HTTP标定不代替独立的模拟保真度验证。

## 5. C3单请求容量预检与中断补跑

0.2.1会在任何C3任务运行前输出每个cell的最小安全KV池和可行/不可行容量，并保存根目录 `c3_capacity_preflight.json`、各C3目录的 `c3_capacity_plan.json` 和 `c3_capacity_preflight.csv`。这里的需求包含prompt、已分配推理预算内的检查点，以及答案读出。它不是模型参数的显存。

不可行容量对所有方法一致跳过，保留全部题目和预算，也不暗中增大容量。所有容量均不可行时，在开始模拟前报错并列出最低要求。比较结果时只使用实际执行的容量点，不能把缺失点填成零。

每完成一个cell，根目录保存 `run_complete=false` 的进度审计；全部所选实验完成后才变为true。旧0.2.0结果不具备该进度标记。

若日志显示GSM8K的C3/C5/C6已完成、进入MATH的C3后失败，可保留旧包，并在新输出目录补跑剩余两个数据集：

```bash
export DATASETS="math500_clean mmlu_pro"
export OUT="$RESULT_ROOT/$(date +%Y%m%d_%H%M%S)_conparex_pod3_r1_remaining"
EXPERIMENTS="C3,C5,C6" bash scripts/run_conparex_server.sh 2>&1 | tee "${OUT}.log"
```

旧归档是部分结果，不能因已生成tgz就认定整个任务审计通过；其已完成GSM8K的CSV与图仍可保留，与补跑结果分别提交分析。
