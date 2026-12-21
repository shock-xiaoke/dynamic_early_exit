"""ConPAREX: Concurrency-Safe Dynamic Risk-Budgeted Early Exit with Risk-Safe KV Reclamation.

Public first-class API for the journal extension of PAREX (`cs-paper-v0.3`).

Architecture (4 tightly coupled components):
  1. Non-Stationary Online Risk Predictor (`OnlineRiskPredictor`, EWMA forgetting + sliding window):
     Causal empirical quartile knots on z = -log10(max(1 - C, 1e-6)), progress u = n/B, uncapped
     persistence r, solved by weighted Newton-Raphson ridge logistic regression in O(1) memory/CPU.
  2. Physical-State Risk-Budget Allocator Without Cumulative Virtual Queues (`ConParexScheduler`):
     Maps instantaneous waiting queue depth |W(t)| and KV-cache occupancy rho_kv(t) smoothly to
     s*_t in [s_min, s_max] without artificial virtual-queue integral lag or elasticity noise:
         u_Q = clip((|W| - w_lo) / (w_hi - w_lo), 0, 1)
         u_M = clip((rho_kv - kv_lo) / (kv_hi - kv_lo), 0, 1)
         s*_t = s_min + (s_max - s_min) * max(u_Q, u_M)
     with log-step smoothness guard |log(s*_t / s*_{t-1})| <= max_log_step (bounding P_H).
  3. Concurrency-Safe Stabilized Log-Threshold Controller with Self-Calibrated Warm-Start
     (`DynamicLogThresholdController` + `calibrate_initial_threshold`):
     At the exact instant the predictor gate opens after m warmup trajectories, ConPAREX solves
     the provably monotone Laplace-smoothed calibration equation
         Q_cons(b) = (sum_{i=1}^m q_i(b) + b) / (m + 1) <= s_min
     to set b0 in [s_min, min(b_max, b0_cal_cap, (m+1)*s_min)] without gold labels, eliminating
     log-space cold-start ramp lag before applying:
         L_{t+1} = min(log b_max, L_t + (eta / s_scale) * (s*_t - q_t)),
     with stabilized concurrent effective gain g = eta / s_scale = 1.0 (default eta=0.05, s_scale=0.05).
     Under the fixed-step theorem assumptions it satisfies the exact finite-stream Theorem 1 bound:
         (1/N) sum q_t <= (1/N) sum s*_t + [(s0 / eta) * ln(b0 / s_min) + C_max * (b_max - s_min)] / N.
  4. Coupled Risk-Safe Graceful KV Reclamation (`select_risk_safe_kv_shed`):
     When KV occupancy >= rho_shed (default 0.92), gracefully early-exits the lowest-risk eligible
     active request while obeying the Theorem-1 safety line (p <= min(b_shed, b_max) when
     L >= log s_min; p <= exp(L) when L < log s_min). Coupling KV reclamation with dynamic s*_t
     is evaluated against the same reclamation rule attached to static PAREX.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .baselines import (
    LyapunovParexPolicy,
    ParexRuntimeConfig,
    make_lyapunov_parex,
    make_simple_load_parex,
    make_static_parex,
)
from .lyapunov import SimpleLoadRuleConfig, SimpleLoadRuleScheduler

# Clean public aliases for ConPAREX
ConParexSchedulerConfig = SimpleLoadRuleConfig
ConParexScheduler = SimpleLoadRuleScheduler


@dataclass
class ConParexConfig:
    """Canonical configuration of ConPAREX (all defaults grounded in ablations)."""
    name: str = "ConPAREX"
    # Outer physical-state monotone risk-budget map s*(Q, M)
    s_min: float = 0.01
    s_max: float = 0.10
    wait_low: float = 1.0
    wait_high: float = 16.0
    kv_low: float = 0.72
    kv_high: float = 0.92
    max_log_step: Optional[float] = 0.35
    # Inner concurrency-safe stabilized controller (effective gain g = eta / s_scale = 1.0)
    controller_kind: str = "active"      # 'active' | 'decreasing' | 'fixed'
    eta: float = 0.05
    s_scale: float = 0.05
    b_max: float = 0.50
    self_calibrate_b0: bool = True
    b0_cal_cap: float = 0.25
    # Coupled Risk-Safe Graceful KV Reclamation
    enable_kv_shedding: bool = True
    rho_shed: float = 0.92
    b_shed: float = 0.25
    shed_criterion: str = "min_risk"
    shed_on_projected_oom: bool = False
    # Live controller threshold + Pollaczek-Khinchine footprint-weighted risk allocation
    live_threshold: bool = False
    tail_alpha_pk: float = 0.0
    tail_alpha_cong: float = 0.0
    # Online non-stationary risk predictor
    predictor_mode: str = "ewma"         # 'ewma' | 'continual' | 'freeze'
    forget_gamma: float = 0.995


def make_conparex(
    *,
    name: Optional[str] = None,
    s_min: float = 0.01,
    s_max: float = 0.10,
    wait_low: float = 1.0,
    wait_high: float = 16.0,
    kv_low: float = 0.72,
    kv_high: float = 0.92,
    max_log_step: Optional[float] = 0.35,
    controller_kind: str = "active",
    eta: float = 0.05,
    s_scale: float = 0.05,
    b_max: float = 0.50,
    self_calibrate_b0: bool = True,
    b0_cal_cap: float = 0.25,
    enable_kv_shedding: bool = True,
    rho_shed: float = 0.92,
    b_shed: float = 0.25,
    shed_criterion: str = "min_risk",
    shed_on_projected_oom: bool = False,
    live_threshold: bool = False,
    tail_alpha_pk: float = 0.0,
    tail_alpha_cong: float = 0.0,
    predictor_mode: str = "ewma",
    forget_gamma: float = 0.995,
) -> LyapunovParexPolicy:
    """Construct a ConPAREX serving policy (or one of its cleanly controlled ablations)."""
    if not (0.0 < s_min <= s_max <= b_max <= 1.0):
        raise ValueError("require 0 < s_min <= s_max <= b_max <= 1")
    if eta <= 0.0 or s_scale <= 0.0:
        raise ValueError("eta and s_scale must be positive")
    if not (0.0 <= wait_low < wait_high and 0.0 <= kv_low < kv_high <= 1.0):
        raise ValueError("invalid queue/KV pressure mapping endpoints")
    if not (0.0 < rho_shed <= 1.0 and 0.0 <= b_shed <= 1.0 and 0.0 < forget_gamma <= 1.0):
        raise ValueError("invalid reclamation or forgetting parameters")
    if not (s_min <= b0_cal_cap <= 1.0):
        raise ValueError("require s_min <= b0_cal_cap <= 1.0")
    if max_log_step is not None and max_log_step < 0.0:
        raise ValueError("max_log_step must be nonnegative or None")
    if tail_alpha_pk < 0.0 or tail_alpha_cong < 0.0:
        raise ValueError("tail footprint multipliers must be nonnegative")
    if shed_criterion not in ("min_risk", "risk_density"):
        raise ValueError(f"unknown shed_criterion: {shed_criterion}")
    if name is None:
        tags = []
        if not enable_kv_shedding:
            tags.append("no-shed")
        if not self_calibrate_b0:
            tags.append("cold-b0")
        if predictor_mode != "ewma":
            tags.append(predictor_mode)
        if controller_kind != "active":
            tags.append(controller_kind)
        if abs(s_max - 0.10) > 1e-9:
            tags.append(f"smax={s_max:g}")
        gain = eta / s_scale
        if abs(gain - 1.0) > 1e-6:
            tags.append(f"g={gain:g}")
        if live_threshold:
            tags.append("live")
        if tail_alpha_pk > 0.0:
            tags.append(f"pk={tail_alpha_pk:g}")
        if tail_alpha_cong > 0.0:
            tags.append(f"cong={tail_alpha_cong:g}")
        if shed_criterion != "min_risk":
            tags.append(shed_criterion)
        name = "ConPAREX" if not tags else f"ConPAREX({','.join(tags)})"

    pol = make_simple_load_parex(
        s_min=s_min,
        s_max=s_max,
        wait_low=wait_low,
        wait_high=wait_high,
        kv_low=kv_low,
        kv_high=kv_high,
        eta=eta,
        s_scale=s_scale,
        enable_kv_shedding=enable_kv_shedding,
        rho_shed=rho_shed,
        b_shed=b_shed,
        shed_criterion=shed_criterion,
        shed_on_projected_oom=shed_on_projected_oom,
        live_threshold=live_threshold,
        tail_alpha_pk=tail_alpha_pk,
        tail_alpha_cong=tail_alpha_cong,
        predictor_mode=predictor_mode,
        forget_gamma=forget_gamma,
        controller_kind=controller_kind,
        b_max=b_max,
        self_calibrate_b0=self_calibrate_b0,
        b0_cal_cap=b0_cal_cap,
        name=name,
    )
    if pol.scheduler is not None:
        pol.scheduler.cfg.max_log_step = max_log_step
    return pol


__all__ = [
    "ConParexConfig",
    "ConParexScheduler",
    "ConParexSchedulerConfig",
    "make_conparex",
    "make_static_parex",
    "make_lyapunov_parex",
]
