"""Dynamic-target, concurrency-safe log-threshold controllers (Theorems 1 & 2).

Key theoretical update (Scheme A, Theorem 1):
    L_{t+1} = min(L_max, L_t + (eta / s0) * (s*_t - q_t))

where:
  * s*_t in [s_min, s_max] is the time-varying risk target from the outer Lyapunov scheduler;
  * s0 > 0 is a FIXED normalization scale (default s0 = s_ref = 0.02, or s_min);
  * q_t = score at the delivered early exit, or 0 if delivered at the endpoint;
  * L_1 = log(s_min) (when s*_t is dynamic) or log(s*) (when static).

Exact clipped telescoping identity (holds to machine precision for ANY sequence {s*_t, q_t}):
    sum_{t=1}^N q_t = sum_{t=1}^N s*_t - (s0 / eta) * (L_{N+1} - L_1) - (s0 / eta) * clip_loss.

Exact distribution-free finite-stream bound under concurrency <= C_max (Theorem 1):
    Provided every request dispatched while L < log(s_min) enforces q_i <= exp(L_dispatch)
    (which holds automatically for normal exits and for risk-safe KV shedding),
    at most C_max concurrently in-flight requests can decrease L below log(s_min) during
    any excursion, yielding the invariant barrier:
        L_t >= log(s_min) - C_max * (eta / s0) * (b_max - s_min)
    and therefore, with L_1 = log(s_min):
        (1/N) sum_{t=1}^N q_t <= (1/N) sum_{t=1}^N s*_t + C_max * (b_max - s_min) / N.

Notice that when s*_t == s* == s0 == s_min and C_max == 1, this reduces identically to the
paper-v0.3 controller in `apee/controller.py`!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


def calibrate_initial_threshold(
    trajectory_scores: Sequence[Sequence[float]],
    s_target: float,
    s_min: float,
    b_max: float,
    b_cap: float = 0.25,
) -> float:
    """Laplace-smoothed self-calibrated initial threshold b0 at predictor gate opening.

    Solves for the unique root of the strictly increasing finite-sample upper bound:
        Q_cons(b) = (sum_{i=1}^m q_i(b) + b) / (m + 1) <= s_target,
    where q_i(b) is the first-hit score <= b along warmup trajectory i (or 0 if no
    checkpoint falls below b).

    Key mathematical properties (Lemma 1):
      * q_i(b) is provably monotone non-decreasing in b for every trajectory i;
      * Q_cons(b) is strictly increasing with Q_cons(s_min) <= s_min, guaranteeing
        s_min <= b0_cal <= min(b_max, b_cap, (m + 1) * s_target);
      * Uses strictly observable warmup features (zero gold labels) and preserves
        Theorem 1's exact telescoping identity and O(1/T) finite-stream bound.
    """
    if not (0.0 < s_min <= b_max <= 1.0) or s_target <= 0.0:
        raise ValueError(f"invalid calibration bounds: s_target={s_target}, s_min={s_min}, b_max={b_max}")
    m = len(trajectory_scores)
    if m == 0:
        return float(s_min)
    upper = min(float(b_max), float(b_cap), float(m + 1) * float(s_target))
    if upper <= s_min:
        return float(s_min)

    score_arrays = [np.asarray(seq, dtype=float) for seq in trajectory_scores]

    def q_cons(b: float) -> float:
        tot = float(b)
        for arr in score_arrays:
            if arr.size == 0:
                continue
            hits = np.flatnonzero(arr <= b)
            if hits.size > 0:
                tot += float(arr[hits[0]])
        return tot / float(m + 1)

    lo, hi = float(s_min), upper
    if q_cons(hi) <= s_target:
        return hi
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        if q_cons(mid) <= s_target:
            lo = mid
        else:
            hi = mid
    return max(float(s_min), min(upper, lo))


@dataclass(frozen=True)
class Theorem1Audit:
    n_updates: int
    mean_q: float
    mean_s_star: float
    empirical_overshoot: float
    theoretical_slack: float
    bound_satisfied: bool
    identity_residual: float
    min_L: float
    theoretical_L_lower_barrier: float
    barrier_satisfied: bool
    max_observed_concurrency: int
    cap_hits: int


class DynamicLogThresholdController:
    """Fixed-scale log-threshold controller supporting time-varying s*_t and concurrent completions."""

    def __init__(
        self,
        s_min: float = 0.01,
        s_max: float = 0.10,
        s_scale: Optional[float] = None,
        eta: float = 0.05,
        b_max: float = 0.5,
        b0: Optional[float] = None,
    ):
        if not (0.0 < s_min <= s_max <= b_max <= 1.0):
            raise ValueError(f"invalid bounds: s_min={s_min}, s_max={s_max}, b_max={b_max}")
        if eta <= 0.0:
            raise ValueError("eta must be positive")
        self.s_min = float(s_min)
        self.s_max = float(s_max)
        self.s_scale = float(s_min if s_scale is None else s_scale)
        if self.s_scale <= 0.0:
            raise ValueError("s_scale must be positive")
        self.eta = float(eta)
        self.b_max = float(b_max)
        init_b = self.s_min if b0 is None else float(b0)
        self.L = math.log(init_b)
        self.L_max = math.log(self.b_max)
        self.L_safe = math.log(self.s_min)

        self.n_updates: int = 0
        self.cap_hits: int = 0
        self.clip_loss: float = 0.0
        self.sum_q: float = 0.0
        self.sum_s_star: float = 0.0
        self.L_first: Optional[float] = None
        self.min_L: float = self.L
        self.max_concurrency_seen: int = 1

    @property
    def b(self) -> float:
        return math.exp(self.L)

    def above_safety_line(self) -> bool:
        """True iff L >= log(s_min); risk-safe KV shedding may exceed b only when True."""
        return self.L >= self.L_safe - 1e-15

    def set_initial_threshold(self, b0_cal: float) -> None:
        """Set calibrated initial threshold prior to the first gated controller update."""
        if self.n_updates != 0:
            raise RuntimeError("cannot re-initialize threshold after gated updates have started")
        b_clamped = min(max(float(b0_cal), self.s_min), self.b_max)
        self.L = math.log(b_clamped)
        self.min_L = self.L

    def update(self, q: float, s_star_t: float, active_concurrency: int = 1) -> bool:
        """Apply one completion feedback update with target s*_t and realized score q."""
        s_t = min(max(float(s_star_t), self.s_min), self.s_max)
        q_val = float(q)
        if self.L_first is None:
            self.L_first = self.L
        if active_concurrency > self.max_concurrency_seen:
            self.max_concurrency_seen = int(active_concurrency)

        step = (self.eta / self.s_scale) * (s_t - q_val)
        new_L = self.L + step
        cap = new_L >= self.L_max
        if cap:
            self.cap_hits += 1
            self.clip_loss += new_L - self.L_max
        self.L = min(new_L, self.L_max)
        if self.L < self.min_L:
            self.min_L = self.L
        self.n_updates += 1
        self.sum_q += q_val
        self.sum_s_star += s_t
        return cap

    def identity_residual(self) -> float:
        """Exact telescoping residual: sum(q) - [sum(s*) - (s0/eta)(L_{N+1} - L_1) - (s0/eta)*clip_loss]."""
        if self.n_updates == 0 or self.L_first is None:
            return 0.0
        rhs = (
            self.sum_s_star
            - (self.s_scale / self.eta) * (self.L - self.L_first)
            - (self.s_scale / self.eta) * self.clip_loss
        )
        return self.sum_q - rhs

    def audit_theorem1(self, c_max: Optional[int] = None) -> Theorem1Audit:
        """Verify Theorem 1 finite-stream risk bound and invariant lower barrier."""
        c_cap = self.max_concurrency_seen if c_max is None else int(c_max)
        if self.n_updates == 0 or self.L_first is None:
            return Theorem1Audit(
                n_updates=0,
                mean_q=0.0,
                mean_s_star=0.0,
                empirical_overshoot=0.0,
                theoretical_slack=0.0,
                bound_satisfied=True,
                identity_residual=0.0,
                min_L=self.L,
                theoretical_L_lower_barrier=self.L_safe,
                barrier_satisfied=True,
                max_observed_concurrency=c_cap,
                cap_hits=0,
            )
        mean_q = self.sum_q / self.n_updates
        mean_s = self.sum_s_star / self.n_updates
        overshoot = mean_q - mean_s
        # General bound accounting for arbitrary initial L_first >= L_safe:
        # L_t >= L_safe - c_cap * (eta / s0) * (b_max - s_min)
        L_barrier = self.L_safe - c_cap * (self.eta / self.s_scale) * (self.b_max - self.s_min)
        slack = ((self.s_scale / self.eta) * (self.L_first - L_barrier)) / self.n_updates
        return Theorem1Audit(
            n_updates=self.n_updates,
            mean_q=mean_q,
            mean_s_star=mean_s,
            empirical_overshoot=overshoot,
            theoretical_slack=slack,
            bound_satisfied=bool(overshoot <= slack + 1e-12),
            identity_residual=self.identity_residual(),
            min_L=self.min_L,
            theoretical_L_lower_barrier=L_barrier,
            barrier_satisfied=bool(self.min_L >= L_barrier - 1e-12),
            max_observed_concurrency=c_cap,
            cap_hits=self.cap_hits,
        )

    def state(self) -> dict:
        return dict(
            kind="dynamic_active",
            s_min=self.s_min,
            s_max=self.s_max,
            s_scale=self.s_scale,
            eta=self.eta,
            b_max=self.b_max,
            L=self.L,
            n_updates=self.n_updates,
            cap_hits=self.cap_hits,
            clip_loss=self.clip_loss,
            sum_q=self.sum_q,
            sum_s_star=self.sum_s_star,
            L_first=self.L_first,
            min_L=self.min_L,
            max_concurrency_seen=self.max_concurrency_seen,
        )


class DecreasingStepDynamicController(DynamicLogThresholdController):
    """Ablation comparator for Theorem 2: decreasing step size eta_n = eta * (1 + n/n0)^(-gamma).

    Under non-stationary s*_t or drifting task distributions, decaying eta_n stalls adaptation
    and exhibits poor dynamic tracking compared to constant eta.
    """

    def __init__(
        self,
        s_min: float = 0.01,
        s_max: float = 0.10,
        s_scale: Optional[float] = None,
        eta: float = 0.05,
        b_max: float = 0.5,
        b0: Optional[float] = None,
        gamma: float = 0.75,
        n0: float = 100.0,
    ):
        if not (0.5 < gamma <= 1.0):
            raise ValueError("gamma must lie in (0.5, 1.0]")
        super().__init__(s_min=s_min, s_max=s_max, s_scale=s_scale, eta=eta, b_max=b_max, b0=b0)
        self.gamma = float(gamma)
        self.n0 = float(n0)
        self.sum_eta_q: float = 0.0
        self.sum_eta_s: float = 0.0

    def step_size(self) -> float:
        return self.eta * (1.0 + self.n_updates / self.n0) ** (-self.gamma)

    def update(self, q: float, s_star_t: float, active_concurrency: int = 1) -> bool:
        s_t = min(max(float(s_star_t), self.s_min), self.s_max)
        q_val = float(q)
        if self.L_first is None:
            self.L_first = self.L
        if active_concurrency > self.max_concurrency_seen:
            self.max_concurrency_seen = int(active_concurrency)
        e = self.step_size()
        new_L = self.L + (e / self.s_scale) * (s_t - q_val)
        cap = new_L >= self.L_max
        if cap:
            self.cap_hits += 1
            self.clip_loss += new_L - self.L_max
        self.L = min(new_L, self.L_max)
        if self.L < self.min_L:
            self.min_L = self.L
        self.n_updates += 1
        self.sum_q += q_val
        self.sum_s_star += s_t
        self.sum_eta_q += e * q_val
        self.sum_eta_s += e * s_t
        return cap

    def identity_residual(self) -> float:
        if self.n_updates == 0 or self.L_first is None:
            return 0.0
        rhs = (
            self.sum_eta_s
            - self.s_scale * (self.L - self.L_first)
            - self.s_scale * self.clip_loss
        )
        return self.sum_eta_q - rhs


class FixedThresholdController:
    """Constant-threshold comparator (b fixed)."""

    def __init__(self, b: float):
        self._b = float(b)
        self.n_updates = 0
        self.cap_hits = 0
        self.sum_q = 0.0
        self.sum_s_star = 0.0

    @property
    def b(self) -> float:
        return self._b

    def above_safety_line(self) -> bool:
        return True

    def update(self, q: float, s_star_t: float, active_concurrency: int = 1) -> bool:
        self.n_updates += 1
        self.sum_q += float(q)
        self.sum_s_star += float(s_star_t)
        return False

    def identity_residual(self) -> float:
        return 0.0
