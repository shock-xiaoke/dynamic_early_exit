"""Concurrent serving policies: Full, StaticBudget, DEER, Concurrent LASER, Static-PAREX, and Lyapunov-PAREX.

Every policy implements the exact same observable-only concurrent interface (`ServingPolicy` / `PolicySession`):
  * No policy ever receives gold labels, future checkpoints, or hidden terminal references.
  * Multiple requests may be in flight concurrently; each request captures its dispatch-time snapshot.
  * Policies declare `observes_intermediate_checkpoints` so plain Full and StaticBudget are not charged
    for unexecuted intermediate readouts (matching `apee/evaluator.py` accounting exactly).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .controller import (
    DecreasingStepDynamicController,
    DynamicLogThresholdController,
    FixedThresholdController,
    Theorem1Audit,
    calibrate_initial_threshold,
)
from .features import AnswerChecker, RequestHistory
from .lyapunov import (
    LyapunovConfig,
    LyapunovQueueScheduler,
    LyapunovStateSnapshot,
    ShedCandidate,
    SimpleLoadRuleConfig,
    SimpleLoadRuleScheduler,
    select_risk_safe_kv_shed,
)
from .predictor import OnlineRiskPredictor, PredictorConfig, PredictorSnapshot
from .types import Checkpoint, Decision, RequestInfo


@dataclass(frozen=True)
class SystemState:
    """Observable live edge-server telemetry passed to policies at dispatch/checkpoint/completion."""
    now_s: float
    waiting_count: int
    active_count: int
    max_batch_size: int
    kv_used_tokens: int
    kv_capacity_tokens: int
    estimated_backlog_s: Optional[float] = None

    @property
    def kv_utilization(self) -> float:
        return float(self.kv_used_tokens) / max(1.0, float(self.kv_capacity_tokens))

    @property
    def total_load(self) -> int:
        return int(self.waiting_count + self.active_count)


class PolicySession:
    """Per-request active state held while a request is decoding on the edge GPU."""

    def __init__(self, request_id: int, info: RequestInfo, checker: AnswerChecker):
        self.request_id = int(request_id)
        self.info = info
        self.checker = checker
        self.hist = RequestHistory(checker)
        self.done: bool = False
        self.exit_reason: str = ""
        self.shed_exit: bool = False
        self.s_star_dispatch: float = float("nan")
        self.b_dispatch: float = float("nan")
        self.Q_eff_dispatch: float = 0.0
        self.M_eff_dispatch: float = 0.0
        self.gate_open_dispatch: bool = False
        self.phase: int = 0
        self.last_valid_score: float = float("nan")
        self.last_valid_index: int = -1
        self.exit_score: Optional[float] = None
        self.scores: List[float] = []

    def observe(self, cp: Checkpoint, sys_state: SystemState) -> Decision:
        raise NotImplementedError


class ServingPolicy:
    """Base class for all concurrent serving policies."""

    name: str = "base"
    observes_intermediate_checkpoints: bool = True
    supports_kv_shedding: bool = False
    is_risk_controlled: bool = False

    def start_request(
        self,
        request_id: int,
        info: RequestInfo,
        checker: AnswerChecker,
        sys_state: SystemState,
    ) -> PolicySession:
        raise NotImplementedError

    def target_budget_tokens(self, assigned_budget: int) -> Optional[int]:
        """For non-observing policies (StaticBudget), return hard stop token count; None for Full/dynamic."""
        return None

    def try_kv_shed(
        self,
        active_sessions: Iterable[Tuple[PolicySession, int]],
        sys_state: SystemState,
        required_kv_tokens: int = 0,
    ) -> Optional[Tuple[int, int, float]]:
        """Optionally pick (request_id, checkpoint_index, score) to gracefully exit under KV saturation."""
        return None

    def complete_request(
        self,
        session: PolicySession,
        delivered_index: int,
        e2e_latency_s: float,
        service_s: float,
        kv_token_share: float,
        sys_state: SystemState,
    ) -> dict:
        """Called at request completion; returns telemetry dict for logging."""
        return dict(
            s_star_complete=session.s_star_dispatch,
            q_feedback=0.0,
            q_valid_gate=False,
            cap_hit=False,
            fit_done=False,
            fit_converged=True,
        )

    def current_telemetry(self) -> dict:
        return dict(s_star=float("nan"), b=float("nan"), Q_eff=0.0, M_eff=0.0)

    def audit_theorem1(self, c_max: Optional[int] = None) -> Optional[Theorem1Audit]:
        return None


# ==============================================================================
# 1. Plain Full Reasoning (no intermediate readouts)
# ==============================================================================
class _FullSession(PolicySession):
    def observe(self, cp: Checkpoint, sys_state: SystemState) -> Decision:
        self.hist.add(cp)
        if cp.is_endpoint:
            self.done = True
            self.exit_reason = cp.endpoint_reason or "endpoint"
            return Decision(True, None, None, self.exit_reason)
        return Decision(False, None, None, "continue")


class FullPolicy(ServingPolicy):
    name = "Full"
    observes_intermediate_checkpoints = False

    def start_request(self, request_id, info, checker, sys_state) -> PolicySession:
        return _FullSession(request_id, info, checker)


# ==============================================================================
# 2. Static Budget Cutoff (no intermediate readouts)
# ==============================================================================
class StaticBudgetPolicy(ServingPolicy):
    observes_intermediate_checkpoints = False

    def __init__(self, frac: Optional[float] = 0.5, tokens: Optional[int] = None, grid_every: int = 512):
        self.frac = frac
        self.tokens = tokens
        self.grid_every = int(grid_every)
        self.name = f"Static@{tokens}tok" if tokens is not None else f"Static@{frac:g}B"

    def target_budget_tokens(self, assigned_budget: int) -> Optional[int]:
        if self.tokens is not None:
            return min(int(self.tokens), int(assigned_budget))
        t = int(round(float(self.frac) * assigned_budget / float(self.grid_every))) * self.grid_every
        return min(max(self.grid_every, t), int(assigned_budget))

    def start_request(self, request_id, info, checker, sys_state) -> PolicySession:
        return _FullSession(request_id, info, checker)


# ==============================================================================
# 3. DEER (shared-grid confidence rule, Yang et al. 2025)
# ==============================================================================
class _DeerSession(PolicySession):
    def __init__(self, request_id: int, info: RequestInfo, checker: AnswerChecker, lam: float):
        super().__init__(request_id, info, checker)
        self.lam = float(lam)
        self.b_dispatch = float(lam)

    def observe(self, cp: Checkpoint, sys_state: SystemState) -> Decision:
        self.hist.add(cp)
        if cp.is_endpoint:
            self.done = True
            self.exit_reason = cp.endpoint_reason or "endpoint"
            return Decision(True, cp.confidence, self.lam, self.exit_reason)
        if cp.valid and cp.confidence is not None and cp.confidence > self.lam:
            self.done = True
            self.exit_reason = "deer_conf"
            return Decision(True, float(cp.confidence), self.lam, "deer_conf")
        return Decision(False, cp.confidence, self.lam, "continue")


class DeerPolicy(ServingPolicy):
    observes_intermediate_checkpoints = True

    def __init__(self, lam: float = 0.95):
        self.lam = float(lam)
        self.name = f"DEER@{lam:g}"

    def start_request(self, request_id, info, checker, sys_state) -> PolicySession:
        return _DeerSession(request_id, info, checker, self.lam)

    def current_telemetry(self) -> dict:
        return dict(s_star=float("nan"), b=self.lam, Q_eff=0.0, M_eff=0.0)


# ==============================================================================
# 4. Concurrent Load-Aware LASER (Tang et al., arXiv:2606.31580v1, Alg. 1, Eqs. 5-8)
# ==============================================================================
@dataclass
class LaserConfig:
    lambda_base: float = 0.95
    beta: float = 0.04
    gamma: float = 1.0
    alpha: float = 0.3
    L_target: float = 10.0
    lambda_min: float = 0.88
    lambda_max: float = 0.97
    B_base: int = 10
    B_min: int = 2
    f_min: float = 0.6
    f_max: float = 1.5
    p_min: float = 50.0
    p_max: float = 275.0
    # 'total' = active + waiting (true edge system load), 'active' = active batch only, 'fixed_1' = serial L=1
    load_mode: str = "total"


class _LaserSession(PolicySession):
    def __init__(
        self,
        request_id: int,
        info: RequestInfo,
        checker: AnswerChecker,
        cfg: LaserConfig,
        init_load: float,
    ):
        super().__init__(request_id, info, checker)
        self.cfg = cfg
        self.ema: float = 0.0
        self.k: int = 0
        f_diff = min(
            max(
                cfg.f_min + (info.prompt_tokens - cfg.p_min) / max(1.0, cfg.p_max - cfg.p_min) * (cfg.f_max - cfg.f_min),
                cfg.f_min,
            ),
            cfg.f_max,
        )
        f_load = min(1.0, cfg.L_target / max(1.0, float(init_load)))
        self.Bs: int = max(cfg.B_min, int(math.floor(cfg.B_base * f_diff * f_load)))
        self.last_lam: float = cfg.lambda_base
        self.b_dispatch = cfg.lambda_base

    def _instant_load(self, sys_state: SystemState) -> float:
        if self.cfg.load_mode == "fixed_1":
            return 1.0
        if self.cfg.load_mode == "active":
            return float(max(1, sys_state.active_count))
        return float(max(1, sys_state.total_load))

    def observe(self, cp: Checkpoint, sys_state: SystemState) -> Decision:
        self.hist.add(cp)
        if cp.is_endpoint:
            self.done = True
            self.exit_reason = cp.endpoint_reason or "endpoint"
            return Decision(True, cp.confidence, self.last_lam, self.exit_reason)
        cfg = self.cfg
        self.k += 1
        load = self._instant_load(sys_state)
        self.ema = cfg.alpha * load + (1.0 - cfg.alpha) * self.ema
        lam = min(
            max(
                cfg.lambda_base - cfg.beta * math.tanh(cfg.gamma * (self.ema - cfg.L_target) / cfg.L_target),
                cfg.lambda_min,
            ),
            cfg.lambda_max,
        )
        self.last_lam = lam
        self.b_dispatch = lam
        # Also update dynamic step budget under surging load (Eq. 7)
        f_diff = min(
            max(
                cfg.f_min + (self.info.prompt_tokens - cfg.p_min) / max(1.0, cfg.p_max - cfg.p_min) * (cfg.f_max - cfg.f_min),
                cfg.f_min,
            ),
            cfg.f_max,
        )
        f_load = min(1.0, cfg.L_target / max(1.0, load))
        cur_Bs = max(cfg.B_min, int(math.floor(cfg.B_base * f_diff * f_load)))
        if cp.valid and cp.confidence is not None and cp.confidence > lam:
            self.done = True
            self.exit_reason = "laser_conf"
            return Decision(True, float(cp.confidence), lam, "laser_conf")
        if self.k >= min(self.Bs, cur_Bs):
            self.done = True
            self.exit_reason = "laser_step_budget"
            return Decision(True, cp.confidence, lam, "laser_step_budget")
        return Decision(False, cp.confidence, lam, "continue")


class ConcurrentLaserPolicy(ServingPolicy):
    """Full concurrent Load-Aware LASER baseline (Tang et al., arXiv:2606.31580v1)."""

    observes_intermediate_checkpoints = True

    def __init__(self, cfg: Optional[LaserConfig] = None, name: Optional[str] = None):
        self.cfg = cfg or LaserConfig()
        self.name = name or ("LASER(L=1)" if self.cfg.load_mode == "fixed_1" else "LASER")
        self._last_lam: float = self.cfg.lambda_base

    def start_request(self, request_id, info, checker, sys_state) -> PolicySession:
        if self.cfg.load_mode == "fixed_1":
            init_load = 1.0
        elif self.cfg.load_mode == "active":
            init_load = float(max(1, sys_state.active_count + 1))
        else:
            init_load = float(max(1, sys_state.total_load))
        return _LaserSession(request_id, info, checker, self.cfg, init_load)

    def complete_request(self, session, delivered_index, e2e_latency_s, service_s, kv_token_share, sys_state):
        if isinstance(session, _LaserSession):
            self._last_lam = session.last_lam
        return super().complete_request(session, delivered_index, e2e_latency_s, service_s, kv_token_share, sys_state)

    def current_telemetry(self) -> dict:
        return dict(s_star=float("nan"), b=self._last_lam, Q_eff=0.0, M_eff=0.0)


# ==============================================================================
# 5. PAREX Family: Static-PAREX (ACL cs-paper-v0.3) & Lyapunov-PAREX (Scheme A)
# ==============================================================================
class _ParexSession(PolicySession):
    def __init__(
        self,
        request_id: int,
        info: RequestInfo,
        checker: AnswerChecker,
        pred_snap: PredictorSnapshot,
        b_dispatch: float,
        s_star_dispatch: float,
        Q_eff: float,
        M_eff: float,
        *,
        ctrl: Optional[object] = None,
        scheduler: Optional[object] = None,
        s_min: float = 0.01,
        b_max: float = 0.5,
        live_threshold: bool = False,
        tail_alpha_pk: float = 0.0,
        tail_alpha_cong: float = 0.0,
    ):
        super().__init__(request_id, info, checker)
        self.pred_snap = pred_snap
        self.gate_open_dispatch = pred_snap.gate_open
        self.phase = pred_snap.phase
        self.b_dispatch = float(b_dispatch)
        self.s_star_dispatch = float(s_star_dispatch)
        self.Q_eff_dispatch = float(Q_eff)
        self.M_eff_dispatch = float(M_eff)
        self._ctrl = ctrl
        self._scheduler = scheduler
        self._s_min = float(s_min)
        self._b_max = float(b_max)
        self._live_threshold = bool(live_threshold)
        self._tail_alpha_pk = float(tail_alpha_pk)
        self._tail_alpha_cong = float(tail_alpha_cong)

    def _effective_threshold(self, cp: Checkpoint, sys_state: SystemState) -> float:
        if not self._live_threshold or self._ctrl is None:
            return self.b_dispatch
        b_ctrl = float(self._ctrl.b)
        if not self._ctrl.above_safety_line():
            # Strictly below safety line (L < log s_min): no multiplier permitted so q <= e^L < s_min <= s*_t,
            # preserving Theorem 1's exact invariant lower barrier with zero extra slack.
            return b_ctrl
        if self._tail_alpha_pk <= 0.0 and self._tail_alpha_cong <= 0.0:
            return min(self._b_max, b_ctrl)

        # Smooth safety-line ramp over [s_min, 1.5 * s_min] eliminates any discontinuity at L = log(s_min)
        L_ctrl = math.log(max(1e-12, b_ctrl))
        L_safe = math.log(max(1e-12, self._s_min))
        lam_safe = min(1.0, max(0.0, (L_ctrl - L_safe) / math.log(1.5)))

        # Dimensionless KV footprint ratio relative to fair per-slot KV share M_KV / C_max
        m_slot = max(512.0, float(sys_state.kv_capacity_tokens) / max(1.0, float(sys_state.max_batch_size)))
        phi_kv = float(self.info.prompt_tokens + cp.tokens) / m_slot

        # Live physical congestion pressure u(t) in [0, 1]
        u_sys = 0.0
        if self._tail_alpha_cong > 0.0 and isinstance(self._scheduler, SimpleLoadRuleScheduler):
            sc = self._scheduler.cfg
            u_q = min(1.0, max(0.0, (float(sys_state.waiting_count) - sc.wait_low) / max(1e-6, sc.wait_high - sc.wait_low)))
            u_m = min(1.0, max(0.0, (float(sys_state.kv_utilization) - sc.kv_low) / max(1e-6, sc.kv_high - sc.kv_low)))
            u_sys = max(u_q, u_m)
        elif self._tail_alpha_cong > 0.0:
            u_q = min(1.0, max(0.0, (float(sys_state.waiting_count) - 1.0) / 15.0))
            u_m = min(1.0, max(0.0, (float(sys_state.kv_utilization) - 0.72) / 0.20))
            u_sys = max(u_q, u_m)

        w_raw = 1.0 + self._tail_alpha_pk * max(0.0, phi_kv - 1.0) + self._tail_alpha_cong * u_sys * phi_kv
        w_safe = 1.0 + lam_safe * (w_raw - 1.0)
        return min(self._b_max, b_ctrl * w_safe)

    def observe(self, cp: Checkpoint, sys_state: SystemState) -> Decision:
        if self.done:
            raise RuntimeError("request already delivered")
        if cp.budget != self.info.budget:
            raise RuntimeError("checkpoint budget differs from request budget")
        row = self.hist.add(cp)
        if cp.is_endpoint:
            self.done = True
            self.exit_reason = cp.endpoint_reason or "endpoint"
            return Decision(True, None, self.b_dispatch, self.exit_reason)
        if not (self.gate_open_dispatch and cp.valid):
            return Decision(False, None, self.b_dispatch, "gate_closed" if not self.gate_open_dispatch else "invalid")
        p = OnlineRiskPredictor.score_row(self.pred_snap, row)
        self.scores.append(p)
        self.last_valid_score = p
        self.last_valid_index = cp.index
        b_eff = self._effective_threshold(cp, sys_state)
        if p <= b_eff:
            self.done = True
            self.exit_score = p
            self.exit_reason = "parex_exit"
            return Decision(True, p, b_eff, "parex_exit")
        return Decision(False, p, b_eff, "continue")


@dataclass
class ParexRuntimeConfig:
    name: str = "Lyapunov-PAREX"
    dynamic_s_star: bool = True
    # Outer scheduler kind: 'static' | 'simple_load' | 'lyapunov'
    # When dynamic_s_star=False, automatically treated as 'static' for backward compatibility.
    scheduler_kind: str = "lyapunov"
    # Static target (used when scheduler_kind == 'static' or dynamic_s_star=False)
    static_s_star: float = 0.02
    # Controller parameters
    controller_kind: str = "active"      # 'active' | 'decreasing' | 'fixed'
    eta: float = 0.05
    b_max: float = 0.5
    s_scale: Optional[float] = None      # default: 0.05 for dynamic (gain eta/s0=1.0), static_s_star for static
    b0: Optional[float] = None
    self_calibrate_b0: bool = False
    b0_cal_cap: float = 0.25
    dec_gamma: float = 0.75
    dec_n0: float = 100.0
    # Decoupled Risk-Safe Graceful KV Shedding (works independently on static, simple_load, and lyapunov!)
    enable_kv_shedding: Optional[bool] = None   # None -> inherit lyapunov.enable_kv_shedding when lyapunov, else False
    rho_shed: float = 0.92
    b_shed: float = 0.25
    shed_criterion: str = "min_risk"            # 'min_risk' (v1) | 'risk_density' (v2)
    shed_on_projected_oom: bool = False         # True: trigger shedding when current + required KV >= rho_shed
    # ConPAREX v2: Live controller threshold + Pollaczek-Khinchine footprint-weighted risk allocation
    live_threshold: bool = False
    tail_alpha_pk: float = 0.0
    tail_alpha_cong: float = 0.0
    # Sub-configs
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    lyapunov: LyapunovConfig = field(default_factory=LyapunovConfig)
    simple_load: SimpleLoadRuleConfig = field(default_factory=SimpleLoadRuleConfig)


class LyapunovParexPolicy(ServingPolicy):
    """Unified PAREX family supporting Static-PAREX, SimpleLoadRule-PAREX, and Lyapunov-PAREX,
    with independently decoupled Risk-Safe Graceful KV Shedding.

    When `dynamic_s_star=False`, `predictor.mode='freeze'`, `predictor.freeze_after=200`,
    `controller_kind='active'`, and `enable_kv_shedding=False`, this reproduces ACL
    `cs-paper-v0.3` (Static-PAREX) bit-for-bit in serial serving.
    """

    observes_intermediate_checkpoints = True
    is_risk_controlled = True

    def __init__(self, cfg: Optional[ParexRuntimeConfig] = None):
        self.cfg = cfg or ParexRuntimeConfig()
        self.name = self.cfg.name
        self.predictor = OnlineRiskPredictor(self.cfg.predictor)

        if not self.cfg.dynamic_s_star or self.cfg.scheduler_kind == "static":
            self.scheduler_kind = "static"
            self.dynamic = False
            self.scheduler = None
            s_min = self.cfg.static_s_star
            s_max = self.cfg.static_s_star
            s_scale = self.cfg.s_scale if self.cfg.s_scale is not None else self.cfg.static_s_star
            b0 = self.cfg.b0 if self.cfg.b0 is not None else self.cfg.static_s_star
        elif self.cfg.scheduler_kind == "simple_load":
            self.scheduler_kind = "simple_load"
            self.dynamic = True
            self.scheduler = SimpleLoadRuleScheduler(self.cfg.simple_load)
            s_min = self.cfg.simple_load.s_min
            s_max = self.cfg.simple_load.s_max
            s_scale = self.cfg.s_scale if self.cfg.s_scale is not None else 0.05
            b0 = self.cfg.b0 if self.cfg.b0 is not None else s_min
        elif self.cfg.scheduler_kind == "lyapunov":
            self.scheduler_kind = "lyapunov"
            self.dynamic = True
            self.scheduler = LyapunovQueueScheduler(self.cfg.lyapunov)
            s_min = self.cfg.lyapunov.s_min
            s_max = self.cfg.lyapunov.s_max
            # Default s_scale=0.05 keeps effective gain eta/s0 = 1.0 under concurrency C_max=16,
            # avoiding delayed-feedback bang-bang oscillation while keeping exact Theorem 1 slack unchanged.
            s_scale = self.cfg.s_scale if self.cfg.s_scale is not None else 0.05
            b0 = self.cfg.b0 if self.cfg.b0 is not None else s_min
        else:
            raise ValueError(f"unknown scheduler_kind: {self.cfg.scheduler_kind}")

        if self.cfg.enable_kv_shedding is not None:
            self.supports_kv_shedding = bool(self.cfg.enable_kv_shedding)
        else:
            self.supports_kv_shedding = bool(self.cfg.lyapunov.enable_kv_shedding) if self.scheduler_kind == "lyapunov" else False

        self._rho_shed = float(self.cfg.rho_shed if self.cfg.enable_kv_shedding is not None else self.cfg.lyapunov.rho_shed)
        self._b_shed = float(self.cfg.b_shed if self.cfg.enable_kv_shedding is not None else self.cfg.lyapunov.b_shed)

        if self.cfg.controller_kind == "active":
            self.ctrl = DynamicLogThresholdController(
                s_min=s_min,
                s_max=s_max,
                s_scale=s_scale,
                eta=self.cfg.eta,
                b_max=self.cfg.b_max,
                b0=b0,
            )
        elif self.cfg.controller_kind == "decreasing":
            self.ctrl = DecreasingStepDynamicController(
                s_min=s_min,
                s_max=s_max,
                s_scale=s_scale,
                eta=self.cfg.eta,
                b_max=self.cfg.b_max,
                b0=b0,
                gamma=self.cfg.dec_gamma,
                n0=self.cfg.dec_n0,
            )
        elif self.cfg.controller_kind == "fixed":
            self.ctrl = FixedThresholdController(b0)
        else:
            raise ValueError(f"unknown controller_kind: {self.cfg.controller_kind}")

        self._last_snap: Optional[LyapunovStateSnapshot] = None
        self.kv_shed_count: int = 0
        self._b0_calibrated_done: bool = False
        self.b0_calibrated: Optional[float] = None

    def start_request(
        self,
        request_id: int,
        info: RequestInfo,
        checker: AnswerChecker,
        sys_state: SystemState,
    ) -> PolicySession:
        pred_snap = self.predictor.snapshot()
        if self.dynamic and self.scheduler is not None:
            lyap_snap = self.scheduler.compute_s_star(
                waiting_count=sys_state.waiting_count,
                active_count=sys_state.active_count,
                max_batch_size=sys_state.max_batch_size,
                kv_utilization=sys_state.kv_utilization,
                estimated_backlog_s=sys_state.estimated_backlog_s,
                commit=True,
            )
            self._last_snap = lyap_snap
            s_t, q_eff, m_eff = lyap_snap.s_star, lyap_snap.Q_eff, lyap_snap.M_eff
        else:
            s_t, q_eff, m_eff = self.cfg.static_s_star, 0.0, 0.0
        return _ParexSession(
            request_id=request_id,
            info=info,
            checker=checker,
            pred_snap=pred_snap,
            b_dispatch=self.ctrl.b,
            s_star_dispatch=s_t,
            Q_eff=q_eff,
            M_eff=m_eff,
            ctrl=self.ctrl,
            scheduler=self.scheduler,
            s_min=getattr(self.ctrl, "s_min", self.cfg.static_s_star),
            b_max=self.cfg.b_max,
            live_threshold=self.cfg.live_threshold,
            tail_alpha_pk=self.cfg.tail_alpha_pk,
            tail_alpha_cong=self.cfg.tail_alpha_cong,
        )

    def try_kv_shed(
        self,
        active_sessions: Iterable[Tuple[PolicySession, int]],
        sys_state: SystemState,
        required_kv_tokens: int = 0,
    ) -> Optional[Tuple[int, int, float]]:
        if not self.supports_kv_shedding:
            return None
        if self.cfg.shed_on_projected_oom and required_kv_tokens > 0:
            eff_util = float(sys_state.kv_used_tokens + int(required_kv_tokens)) / max(1.0, float(sys_state.kv_capacity_tokens))
        else:
            eff_util = sys_state.kv_utilization
        if eff_util < self._rho_shed:
            return None
        candidates: List[ShedCandidate] = []
        for sess, kv_held in active_sessions:
            if not isinstance(sess, _ParexSession):
                continue
            if sess.done or not sess.gate_open_dispatch or sess.last_valid_index < 0:
                continue
            if not math.isfinite(sess.last_valid_score):
                continue
            candidates.append(
                ShedCandidate(
                    request_id=sess.request_id,
                    latest_valid_score=sess.last_valid_score,
                    kv_tokens_held=int(kv_held),
                    checkpoint_index=sess.last_valid_index,
                )
            )
        chosen = select_risk_safe_kv_shed(
            candidates=candidates,
            controller_b=self.ctrl.b,
            controller_above_safety=self.ctrl.above_safety_line(),
            b_shed=self._b_shed,
            b_max=self.cfg.b_max,
            criterion=self.cfg.shed_criterion,
        )
        if chosen is None:
            return None
        self.kv_shed_count += 1
        return chosen.request_id, chosen.checkpoint_index, chosen.latest_valid_score

    def complete_request(
        self,
        session: PolicySession,
        delivered_index: int,
        e2e_latency_s: float,
        service_s: float,
        kv_token_share: float,
        sys_state: SystemState,
    ) -> dict:
        assert isinstance(session, _ParexSession)
        cpj = session.hist.cps[delivered_index]
        early = not cpj.is_endpoint
        q_val = float(session.exit_score) if (early and session.exit_score is not None) else 0.0

        # 1. Update online risk predictor (labels & visited states)
        was_gate_open = self.predictor.gate_open()
        fit_done, diag = self.predictor.observe_completion(session.hist, delivered_index)

        # Native ConPAREX self-calibrated threshold warm-start at exact gate opening
        # (strictly causal, zero gold labels, runs before any gated update so Theorem 1 stays exact)
        if (
            self.cfg.self_calibrate_b0
            and (not self._b0_calibrated_done)
            and (not was_gate_open)
            and self.predictor.gate_open()
            and isinstance(self.ctrl, DynamicLogThresholdController)
            and self.ctrl.n_updates == 0
        ):
            snap_init = self.predictor.snapshot()
            traj_scores = [
                [OnlineRiskPredictor.score_row(snap_init, row) for row in raw_X]
                for raw_X in self.predictor.store.obs
            ]
            b0_cal = calibrate_initial_threshold(
                trajectory_scores=traj_scores,
                s_target=self.ctrl.s_min,
                s_min=self.ctrl.s_min,
                b_max=self.ctrl.b_max,
                b_cap=self.cfg.b0_cal_cap,
            )
            self.ctrl.set_initial_threshold(b0_cal)
            self.b0_calibrated = b0_cal
            self._b0_calibrated_done = True

        # 2. Update outer Lyapunov virtual queues & online elasticity
        if self.dynamic and self.scheduler is not None:
            self.scheduler.observe_completion(
                e2e_latency_s=e2e_latency_s,
                service_s=service_s,
                kv_utilization=sys_state.kv_utilization,
                s_star_used=session.s_star_dispatch,
                kv_token_share=kv_token_share,
            )
            lyap_now = self.scheduler.compute_s_star(
                waiting_count=sys_state.waiting_count,
                active_count=sys_state.active_count,
                max_batch_size=sys_state.max_batch_size,
                kv_utilization=sys_state.kv_utilization,
                estimated_backlog_s=sys_state.estimated_backlog_s,
                commit=False,
            )
            self._last_snap = lyap_now
            s_star_update = lyap_now.s_star if self.cfg.live_threshold else session.s_star_dispatch
        else:
            s_star_update = self.cfg.static_s_star

        # 3. Update inner dynamic log-threshold controller (only if gate was open at dispatch)
        cap_hit = False
        b_update_before = self.ctrl.b
        if session.gate_open_dispatch:
            cap_hit = self.ctrl.update(
                q=q_val,
                s_star_t=s_star_update,
                active_concurrency=max(1, sys_state.active_count + 1),
            )

        return dict(
            s_star_complete=s_star_update,
            b_update_before=b_update_before,
            b_update_after=self.ctrl.b,
            q_feedback=q_val,
            q_valid_gate=session.gate_open_dispatch,
            cap_hit=cap_hit,
            fit_done=fit_done,
            fit_converged=bool(diag.converged) if diag is not None else True,
        )

    def current_telemetry(self) -> dict:
        if self.dynamic and self._last_snap is not None:
            return dict(
                s_star=self._last_snap.s_star,
                b=self.ctrl.b,
                Q_eff=self._last_snap.Q_eff,
                M_eff=self._last_snap.M_eff,
            )
        return dict(
            s_star=self.cfg.static_s_star if not self.dynamic else self.cfg.lyapunov.s_min,
            b=self.ctrl.b,
            Q_eff=0.0,
            M_eff=0.0,
        )

    def audit_theorem1(self, c_max: Optional[int] = None) -> Optional[Theorem1Audit]:
        if isinstance(self.ctrl, DynamicLogThresholdController):
            return self.ctrl.audit_theorem1(c_max=c_max)
        return None


# Convenience constructors for clean experiment definitions
def make_static_parex(
    s_star: float = 0.02,
    mode: str = "freeze",
    freeze_after: Optional[int] = 200,
    forget_gamma: float = 0.995,
    eta: float = 0.05,
    s_scale: Optional[float] = None,
    b_max: float = 0.5,
    enable_kv_shedding: bool = False,
    rho_shed: float = 0.92,
    b_shed: float = 0.25,
    shed_criterion: str = "min_risk",
    shed_on_projected_oom: bool = False,
    name: Optional[str] = None,
) -> LyapunovParexPolicy:
    shed_tag = "+Shed" if enable_kv_shedding else ""
    label = name or f"Static-PAREX({mode},s*={s_star:g}){shed_tag}"
    return LyapunovParexPolicy(
        ParexRuntimeConfig(
            name=label,
            dynamic_s_star=False,
            scheduler_kind="static",
            static_s_star=s_star,
            eta=eta,
            s_scale=s_scale,
            b_max=b_max,
            enable_kv_shedding=enable_kv_shedding,
            rho_shed=rho_shed,
            b_shed=b_shed,
            shed_criterion=shed_criterion,
            shed_on_projected_oom=shed_on_projected_oom,
            predictor=PredictorConfig(
                mode=mode,
                freeze_after=freeze_after if mode == "freeze" else None,
                forget_gamma=forget_gamma,
            ),
            lyapunov=LyapunovConfig(enable_kv_shedding=enable_kv_shedding, rho_shed=rho_shed, b_shed=b_shed),
        )
    )


def make_simple_load_parex(
    s_min: float = 0.01,
    s_max: float = 0.10,
    wait_low: float = 1.0,
    wait_high: float = 16.0,
    kv_low: float = 0.72,
    kv_high: float = 0.92,
    eta: float = 0.05,
    s_scale: float = 0.05,
    enable_kv_shedding: bool = False,
    rho_shed: float = 0.92,
    b_shed: float = 0.25,
    predictor_mode: str = "ewma",
    forget_gamma: float = 0.995,
    controller_kind: str = "active",
    name: Optional[str] = None,
    b_max: float = 0.5,
    self_calibrate_b0: bool = False,
    b0_cal_cap: float = 0.25,
    live_threshold: bool = False,
    tail_alpha_pk: float = 0.0,
    tail_alpha_cong: float = 0.0,
    shed_criterion: str = "min_risk",
    shed_on_projected_oom: bool = False,
) -> LyapunovParexPolicy:
    shed_tag = "+Shed" if enable_kv_shedding else ""
    label = name or f"SimpleLoad-PAREX{shed_tag}"
    return LyapunovParexPolicy(
        ParexRuntimeConfig(
            name=label,
            dynamic_s_star=True,
            scheduler_kind="simple_load",
            controller_kind=controller_kind,
            eta=eta,
            s_scale=s_scale,
            b_max=b_max,
            self_calibrate_b0=self_calibrate_b0,
            b0_cal_cap=b0_cal_cap,
            enable_kv_shedding=enable_kv_shedding,
            rho_shed=rho_shed,
            b_shed=b_shed,
            shed_criterion=shed_criterion,
            shed_on_projected_oom=shed_on_projected_oom,
            live_threshold=live_threshold,
            tail_alpha_pk=tail_alpha_pk,
            tail_alpha_cong=tail_alpha_cong,
            predictor=PredictorConfig(
                mode=predictor_mode,
                freeze_after=200 if predictor_mode == "freeze" else None,
                forget_gamma=forget_gamma,
            ),
            simple_load=SimpleLoadRuleConfig(
                s_min=s_min,
                s_max=s_max,
                wait_low=wait_low,
                wait_high=wait_high,
                kv_low=kv_low,
                kv_high=kv_high,
            ),
        )
    )


def make_lyapunov_parex(
    V: float = 5.0,
    slo_e2e_s: float = 45.0,
    s_min: float = 0.01,
    s_max: float = 0.10,
    eta: float = 0.05,
    s_scale: float = 0.05,
    gamma_M: float = 2.5,
    enable_kv_shedding: bool = True,
    rho_shed: float = 0.92,
    b_shed: float = 0.25,
    shed_criterion: str = "min_risk",
    shed_on_projected_oom: bool = False,
    predictor_mode: str = "ewma",
    forget_gamma: float = 0.995,
    controller_kind: str = "active",
    name: Optional[str] = None,
) -> LyapunovParexPolicy:
    label = name or f"Lyapunov-PAREX(V={V:g})"
    return LyapunovParexPolicy(
        ParexRuntimeConfig(
            name=label,
            dynamic_s_star=True,
            scheduler_kind="lyapunov",
            controller_kind=controller_kind,
            eta=eta,
            b_max=0.5,
            s_scale=s_scale,
            enable_kv_shedding=enable_kv_shedding,
            rho_shed=rho_shed,
            b_shed=b_shed,
            shed_criterion=shed_criterion,
            shed_on_projected_oom=shed_on_projected_oom,
            predictor=PredictorConfig(
                mode=predictor_mode,
                freeze_after=200 if predictor_mode == "freeze" else None,
                forget_gamma=forget_gamma,
            ),
            lyapunov=LyapunovConfig(
                V=V,
                s_min=s_min,
                s_max=s_max,
                slo_e2e_s=slo_e2e_s,
                gamma_M=gamma_M,
                enable_kv_shedding=enable_kv_shedding,
                rho_shed=rho_shed,
                b_shed=b_shed,
            ),
        )
    )
