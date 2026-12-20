# Lyapunov-PAREX (`dynamic_parex`)

GitHub repository: https://github.com/shock-xiaoke/dynamic_early_exit

**Research prototype.** The architecture and theoretical statements below are proposed extension claims, not established experimental conclusions. Passing numerical tests does not prove the tracking/stability theorems or a capacity-region improvement. Bundled hardware profiles are uncalibrated assumptions. Phase 0 replays recorded trajectories through a simulator; Phase 1 is an experimental HTTP harness and has not been validated here against a live GPU server. See [VALIDATION.md](VALIDATION.md) for the checked scope and remaining limits.

**Load- and KV-Aware Dynamic Risk-Controlled Early Exit for Edge LLM Reasoning Serving**

This repository implements the journal extension of **PAREX** (`cs-paper-v0.3`) under **Scheme A (Lyapunov-PAREX)** for single-node edge GPU continuous-batching serving (targeting IEEE TMC / IEEE/ACM ToN / IEEE TPDS / IEEE JSAC).

---

## 1. Core Contributions Beyond the Conference Version (PAREX)

1. **Two-Timescale Lyapunov-PAREX Control Architecture**
   - **Outer Loop (`lyapunov.py`)**: Formulates single-node edge LLM serving under stochastic/bursty arrivals and finite GPU KV-cache memory as a Lyapunov Drift-Plus-Penalty (DPP) problem with dimensionless latency-SLO virtual queue $Q_{\text{eff}}(\tau)$ and KV-cache occupancy virtual queue $M_{\text{eff}}(\tau)$. Minimizing the convex surrogate yields a closed-form dynamic risk target:
     $$s^*_t = \operatorname{clip}_{[s_{\min}, s_{\max}]}\!\left(\frac{Q_{\text{eff}}(\tau)\,\hat{\kappa}_L(t) + \gamma_M M_{\text{eff}}(\tau)\,\hat{\kappa}_K(t)}{V}\right)$$
     with online elasticity estimation $(\hat{\kappa}_L, \hat{\kappa}_K)$ (zero offline oracle tuning).
   - **Inner Loop (`controller.py`)**: Concurrency-safe, fixed-scale dynamic log-threshold controller:
     $$\ell_{t+1} = \min\Bigl\{\ell_{\max},\; \ell_t + \frac{\eta}{s_0}(s^*_t - q_t)\Bigr\}.$$
     **Theorem 1 (Concurrent Finite-Stream Risk Bound)**: Under arbitrary concurrency $\le C_{\max}$, arbitrary non-stationary $s^*_t \in [s_{\min}, s_{\max}]$, and risk-safe KV shedding,
     $$\frac{1}{N}\sum_{t=1}^N q_t \le \frac{1}{N}\sum_{t=1}^N s^*_t + \frac{C_{\max}(b_{\max} - s_{\min})}{N}.$$
     **Theorem 2 (Non-Stationary Tracking)**: Constant step size $\eta$ achieves $O\bigl((\eta H)^{-1} + \eta V_{\text{loc}}(1+C_{\max}) + P_H/(\eta H)\bigr)$ dynamic tracking error under drifting target/domain path variation $P_H$, strictly outperforming decreasing step sizes $\eta_n \propto n^{-\gamma}$.
     **Theorem 3 (Lyapunov Stability & $[O(1/V), O(V)]$ Tradeoff)**: Stabilizes the expanded capacity region $\Lambda_{\text{PAREX}} \supset \Lambda_{\text{Full}}$ with tunable $O(1/V)$ risk optimality vs. $O(V)$ queue/latency bound.
2. **Non-Stationary EWMA Forgetting Predictor (`predictor.py`)**
   - Replaces the hard request-200 freeze with bounded sliding-window causal quantile knots + exponentially-weighted ridge-logistic regression ($O(1)$ memory and $O(1)$ CPU refit latency), while remaining **bit-exact compatible** with `cs-paper-v0.3` in `mode="freeze"`.
3. **Risk-Safe Graceful KV Shedding (`lyapunov.py`, `simulator.py`)**
   - When GPU KV occupancy exceeds high-watermark $\rho_{\text{shed}} = 92\%$, instead of blindly evicting and recomputing running requests, Lyapunov-PAREX gracefully early-exits the lowest-risk active candidate while strictly preserving Theorem 1's invariant lower barrier.
4. **Faithful Concurrent Baselines (`baselines.py`)**
   - Implements full concurrent load-aware **LASER** (Tang et al., arXiv:2606.31580, Eqs. 5–8), **DEER@0.95**, **StaticBudget**, **Plain Full**, and **Static-PAREX** (`freeze200` and `continual`) under identical continuous-batching physics.

---

## 2. Repository Layout

```text
dynamic_parex/
├── configs/
│   ├── hardware_rtx4090_24gb.json        # RTX 4090 (24 GB) edge profile for R1-Distill-8B
│   ├── hardware_rtx4090_24gb_qwen35.json # RTX 4090 (24 GB) edge profile for Qwen3.5-9B
│   └── hardware_a6000_48gb.json          # RTX A6000 (48 GB) edge profile
├── scripts/
│   ├── preflight_server.sh               # Checks conda env, cells_root stores, GPU
│   ├── run_phase0_server.sh              # Runs Phase 0 (E1-E6) on server trace stores
│   └── run_phase1_live.sh                # Runs Phase 1 (E7a calibration + E7b live vLLM)
├── src/dynamic_parex/
│   ├── types.py                          # Dataclasses & HardwareProfile
│   ├── features.py                       # cs-paper-v0.3 raw (z,u,r) & hinge features
│   ├── predictor.py                      # freeze200 / continual / EWMA-forgetting Ridge-Logistic
│   ├── controller.py                     # DynamicLogThresholdController + Theorem 1 auditor
│   ├── lyapunov.py                       # LyapunovQueueScheduler + RiskSafeKVShedder
│   ├── baselines.py                      # Full, Static, DEER, Concurrent LASER, Static/Lyapunov-PAREX
│   ├── store_adapter.py                  # Read-only loader for server store/ cells + synthetic generator
│   ├── workloads.py                      # Poisson, Bursty Wave, MMBP, Cross-Domain Shift streams
│   ├── simulator.py                      # Discrete-event continuous-batching edge GPU simulator
│   ├── experiments.py                    # E1-E6 experiment runners + Theorem 1/2/3 audit
│   ├── plotting.py                       # Publication-ready PNG/PDF figures for E1-E6
│   ├── cli.py                            # `dynamic-parex` CLI
│   └── live/
│       ├── calibrate_gpu.py              # E7a real GPU decode/KV/APC microbenchmark
│       └── vllm_runner.py                # E7b async concurrent vLLM APC serving harness
└── tests/                                # Pytest verification suite
```

---

## 3. Quick Start

### Local Tests & Synthetic Smoke Check
```bash
pip install -e ".[dev]"
pytest -q
python -m dynamic_parex.cli smoke --out outputs/synthetic_smoke
```

### Server Execution (Phase 0 & Phase 1)
See [RUNBOOK_SERVER.md](RUNBOOK_SERVER.md) for complete copy-paste commands using the existing `/mnt/primary/early-exit/main-experiments/cells/` stores and RTX 4090 / A6000 GPUs.

### Targeted Recheck After the Initial Four-Pod Experiments

The updated simulator preserves request progress and policy sessions across preemption, keeps accumulated resource costs, and reports GPU/timing conservation residuals. The new `recheck` command compares a static EWMA target sweep, a simple load rule, and Lyapunov control, with independently enabled KV shedding. It also reports GPU time relative to paired concurrent Full runs in the R1 comparison block.

```bash
python -m dynamic_parex.cli recheck --help
bash scripts/run_recheck_server.sh
```

Set the model, dataset, hardware profile, and a fresh output directory as described in [the recheck runbook](RUNBOOK_SERVER.md#7-针对性复核recheck). Previous experiment outputs use the earlier simulator and should be kept separate from recheck results. The updated checks establish implementation invariants on their test fixtures; comparative performance still requires running the recorded workloads.
