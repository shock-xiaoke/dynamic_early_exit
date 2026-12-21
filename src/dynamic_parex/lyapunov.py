"""Outer-loop Lyapunov Drift-Plus-Penalty scheduler & risk-safe KV graceful shedding (Theorem 3).

System queues (dimensionless, scale-invariant across benchmarks):
  1. Latency SLO virtual queue Z_lat updated on each request completion:
         Z_lat <- max(0, z_decay * Z_lat + (W_i - W_SLO) / W_SLO)
     combined with instantaneous physical backlog pressure:
         Q_phys(tau) = max(0, W_backlog_est(tau) / W_SLO - backlog_margin)
         Q_eff(tau)  = Z_lat + beta_phys * Q_phys(tau)

  2. KV-cache utilization virtual queue Z_kv updated on each request completion / tick:
         Z_kv <- max(0, z_decay * Z_kv + (rho_kv - rho_target))
     combined with instantaneous KV utilization surge:
         M_phys(tau) = max(0, rho_kv(tau) - rho_target) + 3 * max(0, rho_kv(tau) - rho_high)
         M_eff(tau)  = Z_kv + beta_kv * M_phys(tau)

Drift-Plus-Penalty minimization (closed-form global minimizer of strictly convex surrogate):
    min_{s* in [s_min, s_max]}  V * (s* - s_min)
                                - (Q_eff * kappa_L + gamma_M * M_eff * kappa_K) * log(s* / s_min)

    ==> s*_raw = (Q_eff * kappa_L + gamma_M * M_eff * kappa_K) / V
    ==> s*_t   = clip(s*_raw, s_min, s_max)  (with optional log-rate smoothing |d log s*| <= max_log_delta).

Online sensitivity estimation (kappa_L, kappa_K):
  Estimates the local empirical responsiveness of normalized service time and KV token-seconds
  to log(s*) using a lightweight online EWMA linear regression over observed completions (regularized
  toward a positive prior kappa_prior and clipped to [kappa_min, kappa_max]). Zero offline tuning.

Risk-Safe Graceful KV Shedding:
  When KV occupancy exceeds `rho_shed` (e.g. 92%) and an allocation would otherwise trigger a costly
  KV-cache preemption/eviction, we inspect active requests that have a valid latest checkpoint.
  To strictly preserve Theorem 1's finite-stream bound:
    * If the controller is ABOVE the safety line (L >= log(s_min)), we may gracefully exit the
      lowest-risk active request with score p_i <= min(b_shed, b_max), feeding q = p_i back to
      the controller (which still keeps q <= b_max, preserving the invariant barrier!).
    * If the controller is BELOW the safety line (L < log(s_min)), we ONLY gracefully exit if
      p_i <= exp(L) (the active safety-preserving threshold); otherwise we fall back to standard
      KV preemption.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple


@dataclass
class LyapunovConfig:
    V: float = 5.0                      # Lyapunov penalty weight (higher V -> stricter risk, larger queue)
    s_min: float = 0.01                 # floor risk target during low load
    s_max: float = 0.10                 # ceiling risk target during heavy surges
    slo_e2e_s: float = 45.0             # end-to-end latency SLO W_SLO (seconds)
    rho_target: float = 0.72            # target KV occupancy ceiling
    rho_high: float = 0.88              # steep KV pressure knee
    gamma_M: float = 2.5                # relative weight of KV queue vs latency queue (0.0 disables KV queue)
    beta_phys: float = 1.5              # instantaneous physical backlog reactivity
    beta_kv: float = 2.0                # instantaneous KV occupancy reactivity
    z_decay: float = 1.0                # 1.0 = exact Neely virtual queue; <1.0 = leaky virtual queue
    z_cap: float = 50.0                 # numerical guard (never binds in stable region)
    backlog_margin: float = 0.35        # start reacting once backlog exceeds 35% of SLO
    kappa_L_init: float = 0.18          # prior latency elasticity wrt log(s*)
    kappa_K_init: float = 0.18          # prior KV elasticity wrt log(s*)
    kappa_min: float = 0.05
    kappa_max: float = 0.60
    online_elasticity: bool = True      # adapt kappa_L, kappa_K online from observed completions
    elasticity_ewma: float = 0.03
    max_log_step: Optional[float] = 0.35  # optional smoothness bound on |log(s*_t / s*_{t-1})| (bounds P_H)
    # Graceful KV shedding parameters
    enable_kv_shedding: bool = True
    rho_shed: float = 0.92              # trigger graceful exit when KV utilization >= rho_shed
    b_shed: float = 0.25                # maximum risk score eligible for graceful KV exit (<= b_max)


@dataclass(frozen=True)
class LyapunovStateSnapshot:
    s_star: float
    Q_eff: float
    M_eff: float
    Z_lat: float
    Z_kv: float
    Q_phys: float
    M_phys: float
    kappa_L: float
    kappa_K: float


class LyapunovQueueScheduler:
    """Outer-loop Lyapunov DPP scheduler outputting dynamic risk target s*_t in [s_min, s_max]."""

    def __init__(self, cfg: Optional[LyapunovConfig] = None):
        self.cfg = cfg or LyapunovConfig()
        if self.cfg.V <= 0.0:
            raise ValueError("Lyapunov V must be positive")
        if not (0.0 < self.cfg.s_min <= self.cfg.s_max <= 0.5):
            raise ValueError("require 0 < s_min <= s_max <= 0.5")

        self.Z_lat: float = 0.0
        self.Z_kv: float = 0.0
        self.current_s_star: float = self.cfg.s_min
        self.kappa_L: float = self.cfg.kappa_L_init
        self.kappa_K: float = self.cfg.kappa_K_init

        # Online EWMA statistics for (x = log(s*), y_L = service_s / slo, y_K = kv_tok_s / (kv_cap * slo))
        self._ewma_n: int = 0
        self._mx: float = math.log(self.cfg.s_min)
        self._mL: float = 0.3
        self._mK: float = 0.1
        self._vxx: float = 0.0
        self._c_xL: float = 0.0
        self._c_xK: float = 0.0
        self.ewma_service_s: float = max(1.0, 0.25 * self.cfg.slo_e2e_s)

        # Path variation tracking for Theorem 2 diagnostics
        self.path_variation_log_s: float = 0.0
        self.n_dispatches: int = 0
        self.n_completions: int = 0

    def compute_s_star(
        self,
        waiting_count: int,
        active_count: int,
        max_batch_size: int,
        kv_utilization: float,
        estimated_backlog_s: Optional[float] = None,
        commit: bool = True,
    ) -> LyapunovStateSnapshot:
        """Compute s*_t from live physical backlog + virtual queues via closed-form DPP."""
        cfg = self.cfg
        if estimated_backlog_s is None:
            eff_par = max(1.0, min(float(max_batch_size), float(active_count + waiting_count)) * 0.65)
            estimated_backlog_s = (waiting_count + 0.5 * active_count) * self.ewma_service_s / eff_par

        norm_backlog = max(0.0, float(estimated_backlog_s) / max(1e-6, cfg.slo_e2e_s))
        Q_phys = max(0.0, norm_backlog - cfg.backlog_margin)
        Q_eff = self.Z_lat + cfg.beta_phys * Q_phys

        rho = max(0.0, float(kv_utilization))
        M_phys = max(0.0, rho - cfg.rho_target) + 3.0 * max(0.0, rho - cfg.rho_high)
        M_eff = self.Z_kv + cfg.beta_kv * M_phys

        pressure = Q_eff * self.kappa_L + cfg.gamma_M * M_eff * self.kappa_K
        raw_s = pressure / cfg.V
        target_s = min(cfg.s_max, max(cfg.s_min, raw_s))

        if cfg.max_log_step is not None and self.n_dispatches > 0:
            prev_log = math.log(self.current_s_star)
            cand_log = math.log(target_s)
            delta = max(-cfg.max_log_step, min(cfg.max_log_step, cand_log - prev_log))
            target_s = min(cfg.s_max, max(cfg.s_min, math.exp(prev_log + delta)))

        if commit:
            if self.n_dispatches > 0:
                self.path_variation_log_s += abs(math.log(target_s) - math.log(self.current_s_star))
            self.current_s_star = target_s
            self.n_dispatches += 1

        return LyapunovStateSnapshot(
            s_star=target_s,
            Q_eff=Q_eff,
            M_eff=M_eff,
            Z_lat=self.Z_lat,
            Z_kv=self.Z_kv,
            Q_phys=Q_phys,
            M_phys=M_phys,
            kappa_L=self.kappa_L,
            kappa_K=self.kappa_K,
        )

    def observe_completion(
        self,
        e2e_latency_s: float,
        service_s: float,
        kv_utilization: float,
        s_star_used: float,
        kv_token_share: float = 0.0,
    ) -> None:
        """Update virtual queues Z_lat, Z_kv and online elasticity estimates on request completion."""
        cfg = self.cfg
        slo = max(1e-6, cfg.slo_e2e_s)
        lat_excess = (float(e2e_latency_s) - slo) / slo
        self.Z_lat = min(cfg.z_cap, max(0.0, cfg.z_decay * self.Z_lat + lat_excess))

        kv_excess = float(kv_utilization) - cfg.rho_target
        self.Z_kv = min(cfg.z_cap, max(0.0, cfg.z_decay * self.Z_kv + kv_excess))

        # Update EWMA service time for backlog estimation
        a_s = 0.05 if self.n_completions > 10 else 0.2
        self.ewma_service_s = (1.0 - a_s) * self.ewma_service_s + a_s * max(0.05, float(service_s))

        # Online elasticity update (slope of normalized cost wrt -log(s*))
        if cfg.online_elasticity:
            x = math.log(max(cfg.s_min, float(s_star_used)))
            yL = float(service_s) / slo
            yK = float(kv_token_share)
            a = cfg.elasticity_ewma
            if self._ewma_n == 0:
                self._mx, self._mL, self._mK = x, yL, yK
            else:
                dx = x - self._mx
                dL = yL - self._mL
                dK = yK - self._mK
                self._mx += a * dx
                self._mL += a * dL
                self._mK += a * dK
                self._vxx = (1.0 - a) * self._vxx + a * dx * (x - self._mx)
                self._c_xL = (1.0 - a) * self._c_xL + a * dx * (yL - self._mL)
                self._c_xK = (1.0 - a) * self._c_xK + a * dx * (yK - self._mK)
                # Regularized ridge-shrunk slope estimate toward prior
                prior_var = 0.25
                if self._ewma_n >= 20:
                    est_L = (-self._c_xL + prior_var * cfg.kappa_L_init) / (self._vxx + prior_var)
                    est_K = (-self._c_xK + prior_var * cfg.kappa_K_init) / (self._vxx + prior_var)
                    self.kappa_L = float(min(cfg.kappa_max, max(cfg.kappa_min, est_L)))
                    self.kappa_K = float(min(cfg.kappa_max, max(cfg.kappa_min, est_K)))
            self._ewma_n += 1

        self.n_completions += 1


@dataclass
class SimpleLoadRuleConfig:
    """Stateless queue + KV pressure comparator (no virtual queues, no Lyapunov V, no elasticity fit)."""
    s_min: float = 0.01
    s_max: float = 0.10
    wait_low: float = 1.0              # start ramping once waiting >= wait_low
    wait_high: float = 16.0            # hit s_max once waiting >= wait_high
    kv_low: float = 0.72               # start ramping once KV util >= kv_low
    kv_high: float = 0.92              # hit s_max once KV util >= kv_high
    max_log_step: Optional[float] = 0.35


class SimpleLoadRuleScheduler:
    """Simple instantaneous queue/KV linear pressure rule (key ablation against full Lyapunov outer loop)."""

    def __init__(self, cfg: Optional[SimpleLoadRuleConfig] = None):
        self.cfg = cfg or SimpleLoadRuleConfig()
        if not (0.0 < self.cfg.s_min <= self.cfg.s_max <= 0.5):
            raise ValueError("require 0 < s_min <= s_max <= 0.5")
        self.current_s_star: float = self.cfg.s_min
        self.path_variation_log_s: float = 0.0
        self.n_dispatches: int = 0
        self.n_completions: int = 0

    def compute_s_star(
        self,
        waiting_count: int,
        active_count: int,
        max_batch_size: int,
        kv_utilization: float,
        estimated_backlog_s: Optional[float] = None,
        commit: bool = True,
    ) -> LyapunovStateSnapshot:
        cfg = self.cfg
        u_q = min(1.0, max(0.0, (float(waiting_count) - cfg.wait_low) / max(1e-6, cfg.wait_high - cfg.wait_low)))
        u_kv = min(1.0, max(0.0, (float(kv_utilization) - cfg.kv_low) / max(1e-6, cfg.kv_high - cfg.kv_low)))
        pressure = max(u_q, u_kv)
        target_s = cfg.s_min + (cfg.s_max - cfg.s_min) * pressure

        if cfg.max_log_step is not None and self.n_dispatches > 0:
            prev_log = math.log(self.current_s_star)
            cand_log = math.log(target_s)
            delta = max(-cfg.max_log_step, min(cfg.max_log_step, cand_log - prev_log))
            target_s = min(cfg.s_max, max(cfg.s_min, math.exp(prev_log + delta)))

        if commit:
            if self.n_dispatches > 0:
                self.path_variation_log_s += abs(math.log(target_s) - math.log(self.current_s_star))
            self.current_s_star = target_s
            self.n_dispatches += 1

        return LyapunovStateSnapshot(
            s_star=target_s,
            Q_eff=u_q,
            M_eff=u_kv,
            Z_lat=0.0,
            Z_kv=0.0,
            Q_phys=u_q,
            M_phys=u_kv,
            kappa_L=0.0,
            kappa_K=0.0,
        )

    def observe_completion(
        self,
        e2e_latency_s: float,
        service_s: float,
        kv_utilization: float,
        s_star_used: float,
        kv_token_share: float = 0.0,
    ) -> None:
        self.n_completions += 1


@dataclass(frozen=True)
class ShedCandidate:
    request_id: int
    latest_valid_score: float
    kv_tokens_held: int
    checkpoint_index: int


def select_risk_safe_kv_shed(
    candidates: Iterable[ShedCandidate],
    controller_b: float,
    controller_above_safety: bool,
    b_shed: float,
    b_max: float,
    criterion: str = "min_risk",
) -> Optional[ShedCandidate]:
    """Select the optimal active request eligible for Theorem-1-preserving graceful KV exit.

    If `controller_above_safety` is True (L >= log s_min), any candidate with
    score <= min(b_shed, b_max) is safe to shed while preserving the Theorem 1 invariant barrier.
    If `controller_above_safety` is False (L < log s_min), ONLY candidates with
    score <= controller_b may be shed (preventing any downward push on L below the barrier).

    Selection criteria:
      * ``"min_risk"`` (legacy v1): smallest disagreement score, tie-breaking by largest KV freed.
      * ``"risk_density"`` (v2): minimum risk per freed KV token ``p / max(512, kv_tokens_held)``,
        tie-breaking by lowest disagreement score then largest KV footprint freed.
    """
    cap = min(float(b_shed), float(b_max)) if controller_above_safety else float(controller_b)
    eligible = [c for c in candidates if math.isfinite(c.latest_valid_score) and c.latest_valid_score <= cap]
    if not eligible:
        return None
    if criterion == "risk_density":
        eligible.sort(
            key=lambda c: (
                c.latest_valid_score / max(512.0, float(c.kv_tokens_held)),
                c.latest_valid_score,
                -c.kv_tokens_held,
            )
        )
    elif criterion == "min_risk":
        eligible.sort(key=lambda c: (round(c.latest_valid_score, 4), -c.kv_tokens_held))
    else:
        raise ValueError(f"unknown KV shed selection criterion: {criterion}")
    return eligible[0]
