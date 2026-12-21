"""ConPAREX: Congestion-Elastic, Footprint-Weighted Risk Allocation for Edge Reasoning Serving.

Unified two-level architecture deriving all runtime decisions from a single dual risk-density principle:
  1. Non-Stationary Online Risk Predictor (`OnlineRiskPredictor`, EWMA forgetting + sliding window):
     Causal empirical quartile knots on z = -log10(max(1 - C, 1e-6)), progress u = n/B, uncapped
     persistence r, solved by weighted Newton-Raphson ridge logistic regression in O(1) memory/CPU.
  2. Level 1 — Macro Allocation Across Time (`ConParexScheduler` + `DynamicLogThresholdController`):
     Maps instantaneous waiting queue depth |W(t)| and KV-cache occupancy rho_kv(t) monotonically to
     bounded risk target s*_t in [s_min, s_max], tracked by a fixed-scale dual log-threshold L_t = log b_t:
         L_{t+1} = min(log b_max, L_t + (eta / s_scale) * (s*_t - q_t)),   g = eta / s_scale = 1.0,
     initialized at gate opening to its finite-sample empirical equilibrium b0 via Laplace-smoothed
     warm-up calibration Q_cons(b0) <= s_min (Lemma 1).
  3. Level 2 — Micro Allocation Across Concurrent Requests (Proactive & Reactive Risk-Density Control):
     Minimizing second-moment queueing delay and KV memory-time integral (Pollaczek-Khinchine) under
     dual price b_t yields the unified risk-per-KV-cost ratio for both proactive checkpoints and
     reactive KV reclamation, smoothly enclosed by Theorem 1's dual conservation envelope:
       * Proactive checkpoint exit: p_{i,k} <= min(b_max, b_t * w_safe(phi_KV, u(t), L_t)),
         where phi_KV = (|x_i| + n_{i,k}) / (M_KV / C_max) is the request's fair-slot KV ratio.
       * Reactive KV reclamation: at projected KV exhaustion (rho_proj >= rho_shed), gracefully exits
         argmin_{j: p_j <= p_cap(L_t)} p_j / max(512, m_j).
     Exact finite-stream score conservation (Theorem 1) holds to machine precision across all exits.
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
    # Level 2: Unified Risk-Density Allocation (proactive footprint weighting + reactive KV reclamation)
    enable_kv_shedding: bool = True
    rho_shed: float = 0.92
    b_shed: float = 0.25
    shed_criterion: str = "risk_density"
    shed_on_projected_oom: bool = True
    live_threshold: bool = True
    tail_alpha_pk: float = 3.0
    tail_alpha_cong: float = 5.0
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
    shed_criterion: str = "risk_density",
    shed_on_projected_oom: bool = True,
    live_threshold: bool = True,
    tail_alpha_pk: float = 3.0,
    tail_alpha_cong: float = 5.0,
    predictor_mode: str = "ewma",
    forget_gamma: float = 0.995,
) -> LyapunovParexPolicy:
    """Construct a canonical ConPAREX serving policy (or one of its cleanly controlled ablations)."""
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
        if (not live_threshold) and tail_alpha_pk == 0.0 and tail_alpha_cong == 0.0:
            tags.append("uniform")
        else:
            if not live_threshold:
                tags.append("snap-b")
            if abs(tail_alpha_pk - 3.0) > 1e-9:
                tags.append(f"pk={tail_alpha_pk:g}")
            if abs(tail_alpha_cong - 5.0) > 1e-9:
                tags.append(f"cong={tail_alpha_cong:g}")
        if shed_criterion != "risk_density":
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
