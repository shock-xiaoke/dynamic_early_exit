# ConPAREX Technical Specification & Independent Review Guide

**Review status:** this is the original design guide. The earlier empirical percentages in sections 1 and 4 are author-provided context, not independently reproduced performance findings of this delivery. Read [CONPAREX_CODE_REVIEW.md](CONPAREX_CODE_REVIEW.md) for the corrected implementation and experiment semantics. The physical-state map keeps one smoothing state; it has no cumulative virtual queue. C5 provides numerical diagnostics, not a proof of Theorem 2.

This document is written so any human or AI code/experiment reviewer can audit **ConPAREX**
(`src/dynamic_parex/`) line-by-line for mathematical correctness, simulator fidelity,
resource conservation, baseline fairness, and statistical transparency.

---

## 1. What ConPAREX Is (and Why We Dropped Virtual-Queue Lyapunov)

Earlier development explored a two-timescale virtual-queue Lyapunov outer loop (`Lyapunov-PAREX`).
Controlled bug-fixed ablations (`recheck` across R1-MMLU, R1-MATH500, and congested Qwen-MATH500)
showed two decisive facts:
1. A **stateless monotone physical-state risk-budget map** (`ConParexScheduler`, mapping current
   waiting queue depth and KV occupancy directly to $s^*_t \in [s_{\min}, s_{\max}]$) **matched or
   strictly outperformed** the cumulative virtual-queue Lyapunov loop across tight-KV regimes and
   congested bursty traffic, without integral lag/overshoot or $V$-saturation.
2. Attaching Risk-Safe Graceful KV Reclamation (`+Shed`) to **Static-PAREX** *backfired* under tight
   KV (`+14%` to `+65%` worse P95 on R1-MMLU) due to **risk-budget cannibalization** (high-$q$ shed
   exits depress $b_t$ when $s^*$ is fixed low, choking normal exits). Coupling `+Shed` with
   ConPAREX's dynamic $s^*_t$ eliminated cannibalization and yielded a **super-additive synergy**
   (cutting P95 by 14–38% and preemptions by 45–70% while *also* reducing actual disagreement).

**ConPAREX** therefore consists of four clean, tightly coupled mechanisms:
1. **Online Non-Stationary Risk Predictor (`predictor.py`)**: `cs-paper-v0.3` raw `(z, u, r)` state,
   3 causal empirical quartile knots, weighted Newton-Raphson ridge-logistic (`reg=1.0`, EWMA
   forgetting `gamma=0.995`, sliding window `600` requests $\implies O(1)$ memory & CPU).
2. **Physical-State Monotone Risk-Budget Map (`conparex.py` / `lyapunov.py:SimpleLoadRuleScheduler`)**:
   $$u_Q = \operatorname{clip}\!\left(\frac{|\mathcal{W}| - w_{\text{lo}}}{w_{\text{hi}} - w_{\text{lo}}},\, 0,\, 1\right),\quad
     u_M = \operatorname{clip}\!\left(\frac{\rho_{\text{kv}} - \rho_{\text{lo}}}{\rho_{\text{hi}} - \rho_{\text{lo}}},\, 0,\, 1\right),\quad
     s^*_t = s_{\min} + (s_{\max} - s_{\min})\max(u_Q, u_M),$$
   with log-step smoothness bound $|\Delta \log s^*_t| \le 0.35$. Defaults: `s_min=0.01`, `s_max=0.10`,
   `w_lo=1`, `w_hi=16`, `kv_lo=0.72`, `kv_hi=0.92`.
3. **Concurrency-Safe Stabilized Log-Threshold Controller (`controller.py`)**:
   $$\ell_{t+1} = \min\Bigl\{\log b_{\max},\; \ell_t + \frac{\eta}{s_0}(s^*_t - q_t)\Bigr\},$$
   with stabilized concurrent gain $g = \eta / s_0 = 1.0$ (`eta=0.05, s_scale=0.05`), avoiding
   delayed-feedback bang-bang oscillations under concurrency $C_{\max}=16$ while preserving the exact
   distribution-free finite-stream Theorem 1 bound:
   $$\frac{1}{N}\sum_{t=1}^N q_t \le \frac{1}{N}\sum_{t=1}^N s^*_t + \frac{C_{\max}(b_{\max} - s_{\min})}{N}.$$
4. **Risk-Safe Graceful KV Reclamation (`lyapunov.py:select_risk_safe_kv_shed`)**:
   Triggered when $\rho_{\text{kv}} \ge 0.92$; selects the lowest-$p_{i,k}$ active request obeying the
   exact Theorem-1 safety line ($p \le \min(b_{\text{shed}}, b_{\max})$ if $\ell \ge \log s_{\min}$;
   $p \le \exp(\ell)$ if $\ell < \log s_{\min}$), freeing its KV pool instead of LIFO preemption.

---

## 2. Simulator Physics & Conservation Guarantees (Review Checklist)

Inspect [src/dynamic_parex/simulator.py](src/dynamic_parex/simulator.py) and
[tests/test_preemption_conservation.py](tests/test_preemption_conservation.py):

- **Preemption-with-Recompute Semantics**:
  - Evicted jobs (`_ActiveJob`) are **suspended in place** and pushed to the front of `waiting`.
  - `session`, `checker`, `last_eval_idx`, `next_ckpt_idx`, remaining segment work `rem_work_s`,
    `first_dispatch_s`, `gpu_busy_share_s`, `readout_tok_acc`, `policy_cpu_s`, and `total_active_s`
    are ALL preserved across any number of preemptions.
  - On re-admission, the job pays ONLY a batched prefill recomputation pass over
    `prompt_tokens + generated_tokens_so_far`, then resumes decoding without repeating prior
    checkpoints or creating a new session.
- **Hard Conservation Invariants (audited on every single run)**:
  1. `gpu_conservation_err_s = |sum(gpu_busy_share_s) - total_gpu_busy_wall_s| < 1e-8 s`
  2. `timing_conservation_err_s = max_i |e2e_latency_s - (queue_wait_s + service_s)| < 1e-8 s`
  3. `abs(identity_residual) < 1e-9` and `bound_satisfied == barrier_satisfied == True` (Theorem 1).
- **Strict Quantity Separation (Zero Conflation)**:
  - **Predicted feedback score (`mean_q_feedback`)** vs **Actual endpoint disagreement (`disagreement_rate`)** vs **Gold accuracy (`gold_accuracy`, `delta_gold_accuracy`, `harm_rate`, `rescue_rate`)**.
  - **Decoded tokens (`generated_token_ratio_vs_ref`)** vs **Prefill-recomputed tokens (`total_recompute_tokens`)**.
  - **Paired concurrent GPU ratio (`gpu_time_ratio_vs_concurrent_full`)** vs **Serial-ref ratio (`gpu_time_ratio_vs_serial_ref`)**.
  - **Plain `Full` and `StaticBudget`** execute ZERO intermediate trial readouts; only their final
    delivery readout is charged, while their KV cache grows incrementally across checkpoints identically
    to checkpoint-observing policies.
  - **Strict Information Isolation**: Policies never receive gold labels, hidden endpoints, or future
    checkpoints (`MatrixChecker` raises `LeakageError` on any unrevealed index).

---

## 3. Experiment Matrix (`C1-C6` CPU + `C7` Live GPU)

| ID | File / Function | What Reviewers Should Check |
|---|---|---|
| **C1** | `conparex_suite.py:run_c1_capacity_sweep` | Stationary load sweep (`R1: 0.5-1.6x`, `Qwen: 1.0-3.5x` Full cap). Both `load_mult_vs_full` and `arrival_rate_rps` are explicitly logged. |
| **C2** | `conparex_suite.py:run_c2_bursty_pareto` | Bursty Wave + MMBP vs **6-point Static-EWMA sweep (`1%-8%`)**. Auto-writes `c2_matched_disagreement.csv` (marking `[in_static_sweep_range]`), seed-0 traces, and real measured `policy_cpu_ms_per_req`. Qwen includes BOTH `1.0x` (light) and `2.5x` (congested). |
| **C3** | `conparex_suite.py:run_c3_kv_factorial` | Clean **2×3 factorial** (`{Static-EWMA(2%), ConPAREX, Lyapunov} × {no-shed, +Shed}`) across `kv = 16k, 24k, 32k, 46k`. Auto-writes `c3_factorial_deltas.csv`. |
| **C4** | `conparex_suite.py:run_c4_domain_shift` | 4-stage cross-domain shift (`GSM8K -> MATH-500 -> MMLU-Pro -> GSM8K`), isolating `freeze200` vs `continual` vs `ewma` + `no-shed` vs `ConPAREX`. |
| **C5** | `conparex_suite.py:run_c5_gain_and_theorems` | Gain sweep `g = eta/s0 in {0.25..10}` vs `dec-eta` (3 rotations × seeds) + concurrency sweep `C_max in {1, 4, 8, 16}` at `g=1.0` vs `g=5.0`. Records `mean_abs_dlog_b`, `frac_b_below_002`, `tracking_mae_w50`, and Theorem 1 audits. |
| **C6** | `conparex_suite.py:run_c6_smax_sensitivity` | Single-knob `s_max` sweep (`0.02..0.15`) vs Lyapunov `V` sweep (`0.5..100`). |
| **C7** | `live/calibrate_gpu.py` & `live/vllm_runner.py` | Real single-GPU vLLM APC hardware calibration + live concurrent bursty serving (`full / deer / laser / static_parex / conparex_no_shed / conparex`). |

---

## 4. Honest Limitations & Positioning to Preserve in Reporting

1. **vs. LASER**: On multiple-choice MMLU-Pro, LASER's hard step-budget cap $B_s$ remains faster than
   ConPAREX with higher disagreement and comparable accuracy. ConPAREX's advantage is avoiding
   LASER's severe accuracy cliff on heavy reasoning tasks (e.g., -3.8 to -7.8 pp on MATH-500) while
   maintaining finite-stream risk control.
2. **vs. DEER**: On Qwen3.5-9B under ultra-tight KV (`16k`) where raw confidence is already unusually
   well calibrated, DEER@0.95 remains a strong competitor; on R1-MMLU, R1-MATH500, and moderate-KV
   congested Qwen-MATH (`32k`), ConPAREX substantially improves either latency or disagreement/accuracy.
3. **Synthetic Smoke Isolation**: `conparex-smoke` writes `data_kind="synthetic_smoke_only"` and is
   strictly for CI/pipeline verification, never paper results.
