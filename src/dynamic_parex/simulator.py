"""Discrete-event continuous-batching edge GPU simulator (with exact preemption resume & resource conservation).

Faithfully models:
  1. Concurrent continuous batching up to `hw.max_batch_size`, with batch- and KV-dependent decode
     step latency matching recorded single-request GPU timings at batch size m = 1.
  2. Finite edge GPU KV-cache pool (`hw.kv_capacity_tokens`, block-aligned):
     * Admission control keeps 5% KV headroom when other jobs are active;
     * Growing active requests that hit KV capacity either trigger the policy's risk-safe graceful
       KV shedding or standard vLLM-style LIFO preemption with KV recomputation.
     * Preemption-with-recompute preserves the suspended job's full progress (session, checkpoint
       history, last evaluated index, remaining segment decode work, and all accumulated GPU time,
       readout tokens, and policy CPU time). On re-admission, the job pays ONLY a fast batched
       prefill recomputation pass over prompt + already-generated tokens and resumes decoding
       without repeating previously decoded checkpoints or creating a second session.
  3. Exact resource & timing conservation (audited on every run):
     * sum_i gpu_busy_share_s == total_gpu_busy_wall_s  (to float64 precision)
     * e2e_latency_s == queue_wait_s + service_s        (for every request)
  4. Exact readout accounting: plain `Full` and `StaticBudget` never execute intermediate readouts;
     checkpoint-observing policies pay every executed readout's wall time and tokens.
  5. Strictly private evaluation: gold correctness and true endpoint disagreement are read ONLY
     after delivery, never exposed to any policy.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .baselines import PolicySession, ServingPolicy, SystemState
from .features import MatrixChecker
from .types import Checkpoint, HardwareProfile, RequestInfo, RequestOutcome, Trajectory, WorkloadEvent

CHECKER_S = 6.96e-4  # measured answer-checker CPU seconds per comparison (cs-paper-v0.3)


@dataclass
class SimulationTracePoint:
    time_s: float
    completed: int
    waiting: int
    active: int
    kv_util: float
    s_star: float
    b: float
    Q_eff: float
    M_eff: float
    regime: str
    arrival_rate: float


@dataclass
class SimulationResult:
    policy_name: str
    hardware_name: str
    outcomes: List[RequestOutcome]
    trace: List[SimulationTracePoint]
    summary: Dict[str, float]
    theorem1_audit: Optional[dict] = None
    wall_sim_s: float = 0.0


@dataclass
class _ActiveJob:
    event: WorkloadEvent
    traj: Trajectory
    endpoint_idx: int
    target_stop_idx: int           # for non-observing policies (Full / StaticBudget)
    checker: MatrixChecker
    session: PolicySession
    first_dispatch_s: float
    in_flight_at_dispatch: int
    kv_util_at_dispatch: float
    next_ckpt_idx: int             # next checkpoint to be reached & evaluated
    last_eval_idx: int             # last evaluated checkpoint (-1 before ckpt 0)
    rem_work_s: float              # remaining base single-request work to reach next_ckpt_idx
    seg_total_work_s: float        # total base work of current segment (for exact partial-token estimation)
    kv_tokens_held: int
    total_queue_wait_s: float = 0.0
    total_active_s: float = 0.0
    waiting_since_s: float = 0.0
    pending_resume_recomp_s: float = 0.0
    pending_resume_recomp_tokens: int = 0
    rem_recompute_s: float = 0.0
    resume_recompute_total_s: float = 0.0
    resume_recompute_total_tokens: int = 0
    resume_recompute_counted_tokens: int = 0
    segment_has_readout: bool = True
    readout_s_acc: float = 0.0
    readout_tok_acc: int = 0
    gpu_busy_share_s: float = 0.0
    policy_cpu_s: float = 0.0
    preemptions: int = 0
    recompute_tokens: int = 0
    recompute_s: float = 0.0
    kv_token_seconds: float = 0.0


class EdgeGPUSimulator:
    """Event-driven continuous-batching simulator over recorded (or synthetic) trajectories."""

    def __init__(
        self,
        trajectories: Dict[str, Trajectory],
        hw: HardwareProfile,
        measure_policy_cpu: bool = False,
        trace_stride: int = 1,
    ):
        self.trajectories = trajectories
        self.hw = hw
        self.measure_policy_cpu = bool(measure_policy_cpu)
        self.trace_stride = max(1, int(trace_stride))

    def _seg_work_s(self, traj: Trajectory, prev_idx: int, next_idx: int, include_readout: bool) -> float:
        """Base single-request GPU decode seconds from prev_idx to next_idx."""
        if prev_idx < 0:
            reason_dt = float(traj.reasoning_s[next_idx])
        else:
            reason_dt = max(0.0, float(traj.reasoning_s[next_idx] - traj.reasoning_s[prev_idx]))
        if reason_dt == 0.0 and next_idx > max(0, prev_idx):
            dn = int(traj.n[next_idx] - (traj.n[prev_idx] if prev_idx >= 0 else 0))
            reason_dt = max(0.0, float(dn) * self.hw.default_tpot_s)
        rd = float(traj.greedy_s[next_idx]) if include_readout else 0.0
        return reason_dt + rd

    def _kv_needed_for_ckpt(self, traj: Trajectory, ckpt_idx: int, include_readout: bool) -> int:
        base = int(traj.prompt_tokens) + int(traj.n[ckpt_idx])
        needed = base
        if include_readout:
            rd_tok = int(traj.greedy_tok[ckpt_idx])
            if self.hw.prefix_sharing_readout:
                needed = base + rd_tok
            else:
                needed = 2 * base + rd_tok
        needed = self.hw.kv_tokens_rounded(needed)
        if needed > self.hw.kv_capacity_tokens:
            raise ValueError(
                f"{traj.qid}: checkpoint {ckpt_idx} requires {needed} KV tokens, "
                f"exceeding pool {self.hw.kv_capacity_tokens}; increase KV capacity "
                "or reduce the request budget instead of clipping memory usage"
            )
        return needed

    def _generated_tokens_so_far(self, job: _ActiveJob) -> int:
        """Monotonic estimate of reasoning tokens already generated by `job` at preemption instant."""
        tr = job.traj
        if job.last_eval_idx < 0:
            return 0
        n_prev = int(tr.n[job.last_eval_idx])
        n_next = int(tr.n[job.next_ckpt_idx]) if job.next_ckpt_idx < len(tr.n) else n_prev
        if n_next <= n_prev or job.seg_total_work_s <= 1e-12:
            return n_prev
        readout_work = float(tr.greedy_s[job.next_ckpt_idx]) if job.segment_has_readout else 0.0
        reason_work = max(0.0, job.seg_total_work_s - readout_work)
        if reason_work <= 1e-12:
            return n_next
        completed_work = max(0.0, job.seg_total_work_s - job.rem_work_s)
        frac = min(1.0, completed_work / reason_work)
        return n_prev + int(round(frac * (n_next - n_prev)))

    @staticmethod
    def _partial_readout_tokens(job: _ActiveJob) -> int:
        if not job.segment_has_readout or job.next_ckpt_idx == job.last_eval_idx:
            return 0
        rd_work = float(job.traj.greedy_s[job.next_ckpt_idx])
        if rd_work <= 1e-12:
            return 0
        done = max(0.0, job.seg_total_work_s - job.rem_work_s)
        rd_done = max(0.0, done - (job.seg_total_work_s - rd_work))
        frac = min(1.0, rd_done / rd_work)
        return int(round(frac * int(job.traj.greedy_tok[job.next_ckpt_idx])))

    def _make_checkpoint(self, traj: Trajectory, idx: int, budget: int, endpoint_idx: int) -> Checkpoint:
        is_end = idx == endpoint_idx
        end_reason = None
        if is_end:
            end_reason = "natural_end" if not bool(traj.thinking[idx]) else "cap"
        valid = bool(traj.valid[idx])
        conf = None
        if valid and np.isfinite(traj.C[idx]):
            conf = float(traj.C[idx])
        return Checkpoint(
            index=idx,
            tokens=int(traj.n[idx]),
            budget=int(budget),
            is_endpoint=is_end,
            endpoint_reason=end_reason,
            valid=valid,
            answer=traj.answers[idx] if valid else None,
            confidence=conf,
        )

    def _build_sys_state(
        self,
        now_s: float,
        waiting: Deque[Union[WorkloadEvent, _ActiveJob]],
        active: List[_ActiveJob],
        avg_service_s: float,
    ) -> SystemState:
        kv_used = sum(j.kv_tokens_held for j in active)
        eff_par = max(1.0, min(float(self.hw.max_batch_size), float(len(active) + len(waiting))) * 0.65)
        est_backlog = (len(waiting) + 0.5 * len(active)) * avg_service_s / eff_par
        return SystemState(
            now_s=now_s,
            waiting_count=len(waiting),
            active_count=len(active),
            max_batch_size=self.hw.max_batch_size,
            kv_used_tokens=kv_used,
            kv_capacity_tokens=self.hw.kv_capacity_tokens,
            estimated_backlog_s=est_backlog,
        )

    def run(self, policy: ServingPolicy, workload: Sequence[WorkloadEvent]) -> SimulationResult:
        t_wall0 = time.perf_counter()
        hw = self.hw
        n_total = len(workload)
        if n_total == 0:
            return SimulationResult(policy.name, hw.name, [], [], {}, None, 0.0)

        # Waiting queue holds either fresh WorkloadEvents or suspended _ActiveJobs (preserving all progress & stats)
        waiting: Deque[Union[WorkloadEvent, _ActiveJob]] = deque()
        active: List[_ActiveJob] = []
        outcomes: List[RequestOutcome] = []
        trace: List[SimulationTracePoint] = []

        next_arr_ptr = 0
        now_s = float(workload[0].arrival_s)
        completion_counter = 0
        ewma_service_s = max(1.0, 0.25 * hw.slo_e2e_s)
        last_regime = workload[0].regime
        last_rate = workload[0].instantaneous_rate
        total_gpu_busy_wall_s = 0.0

        def total_kv() -> int:
            return sum(j.kv_tokens_held for j in active)

        def finish_job(job: _ActiveJob, delivered_idx: int, shed: bool = False) -> None:
            nonlocal completion_counter, ewma_service_s
            tr = job.traj
            e = job.endpoint_idx
            finish_s = now_s
            queue_wait_s = max(0.0, job.total_queue_wait_s)
            service_s = max(0.0, job.total_active_s)
            e2e_s = max(0.0, finish_s - job.event.arrival_s)
            ewma_service_s = 0.95 * ewma_service_s + 0.05 * max(1e-6, service_s)

            if job in active:
                active.remove(job)

            sys_state = self._build_sys_state(now_s, waiting, active, ewma_service_s)
            kv_share = job.kv_token_seconds / max(1.0, float(hw.kv_capacity_tokens) * hw.slo_e2e_s)
            c0 = time.thread_time() if self.measure_policy_cpu else 0.0
            meta = policy.complete_request(
                session=job.session,
                delivered_index=delivered_idx,
                e2e_latency_s=e2e_s,
                service_s=max(1e-6, service_s),
                kv_token_share=kv_share,
                sys_state=sys_state,
            )
            if self.measure_policy_cpu:
                job.policy_cpu_s += time.thread_time() - c0

            # Private evaluation (strictly post-delivery)
            dis = 0 if delivered_idx == e else int(not bool(tr.E[delivered_idx, e]))
            y = int(tr.gold_correct[delivered_idx]) if tr.gold_correct is not None else 0
            ref_y = int(tr.gold_correct[e]) if tr.gold_correct is not None else 0
            ref_serial_s = float(tr.prefill_s + tr.reasoning_s[e] + tr.greedy_s[e])
            if ref_serial_s <= 0.0:
                ref_serial_s = float(tr.n[e] + tr.greedy_tok[e]) * hw.default_tpot_s + float(tr.prefill_s)
            reason_tok = max(int(tr.n[delivered_idx]), self._generated_tokens_so_far(job))
            rd_tok = job.readout_tok_acc + self._partial_readout_tokens(job)
            if not policy.observes_intermediate_checkpoints:
                rd_tok = int(tr.greedy_tok[delivered_idx])
            ref_tok = int(tr.n[e]) + int(tr.greedy_tok[e])

            outcomes.append(
                RequestOutcome(
                    arrival_idx=job.event.arrival_idx,
                    completion_idx=completion_counter,
                    qid=job.event.qid,
                    domain=job.event.domain or tr.domain,
                    regime=job.event.regime,
                    budget=job.event.budget,
                    arrival_s=job.event.arrival_s,
                    dispatch_s=job.first_dispatch_s,
                    finish_s=finish_s,
                    queue_wait_s=queue_wait_s,
                    service_s=service_s,
                    e2e_latency_s=e2e_s,
                    slo_met=bool(e2e_s <= hw.slo_e2e_s),
                    exit_index=delivered_idx,
                    endpoint_index=e,
                    early=bool(delivered_idx < e),
                    exit_reason="kv_shed" if shed else (job.session.exit_reason or "endpoint"),
                    shed_exit=bool(shed),
                    preemptions=job.preemptions,
                    recompute_tokens=job.recompute_tokens,
                    recompute_s=job.recompute_s,
                    reasoning_tokens=reason_tok,
                    readout_tokens=rd_tok,
                    generated_tokens=reason_tok + rd_tok,
                    total_tokens=reason_tok + rd_tok + job.recompute_tokens,
                    ref_tokens=ref_tok,
                    ref_serial_s=ref_serial_s,
                    gpu_busy_share_s=job.gpu_busy_share_s,
                    policy_cpu_s=job.policy_cpu_s,
                    s_star_dispatch=job.session.s_star_dispatch,
                    s_star_complete=float(meta["s_star_complete"]),
                    b_dispatch=job.session.b_dispatch,
                    q_feedback=float(meta["q_feedback"]),
                    q_valid_gate=bool(meta["q_valid_gate"]),
                    cap_hit=bool(meta["cap_hit"]),
                    in_flight_at_dispatch=job.in_flight_at_dispatch,
                    in_flight_at_complete=len(active) + 1,
                    completion_lag=max(0, completion_counter - job.event.arrival_idx),
                    kv_util_at_dispatch=job.kv_util_at_dispatch,
                    kv_util_at_complete=sys_state.kv_utilization,
                    Q_eff_dispatch=job.session.Q_eff_dispatch,
                    M_eff_dispatch=job.session.M_eff_dispatch,
                    disagreement=dis,
                    gold_correct=y,
                    ref_correct=ref_y,
                    harm=int(ref_y == 1 and y == 0),
                    rescue=int(ref_y == 0 and y == 1),
                    phase=job.session.phase,
                    fit_done=bool(meta["fit_done"]),
                    fit_converged=bool(meta["fit_converged"]),
                    checker_calls=job.session.hist.checker_calls,
                    last_score=job.session.last_valid_score,
                    b_update_before=float(meta.get("b_update_before", float("nan"))),
                    b_update_after=float(meta.get("b_update_after", float("nan"))),
                )
            )
            completion_counter += 1
            if completion_counter % self.trace_stride == 0 or completion_counter == n_total:
                tel = policy.current_telemetry()
                trace.append(
                    SimulationTracePoint(
                        time_s=now_s,
                        completed=completion_counter,
                        waiting=len(waiting),
                        active=len(active),
                        kv_util=sys_state.kv_utilization,
                        s_star=float(tel["s_star"]),
                        b=float(tel["b"]),
                        Q_eff=float(tel["Q_eff"]),
                        M_eff=float(tel["M_eff"]),
                        regime=last_regime,
                        arrival_rate=last_rate,
                    )
                )

        def free_kv_if_needed(required_extra: int, protect_job: Optional[_ActiveJob] = None) -> bool:
            """Ensure `total_kv() + required_extra <= hw.kv_capacity_tokens`.

            First attempts risk-safe graceful KV shedding (if policy supports it); otherwise
            suspends the newest active job back to the front of `waiting` preserving ALL progress
            and accumulated resource accounting (recompute-and-resume semantics).
            """
            while total_kv() + required_extra > hw.kv_capacity_tokens and len(active) > 1:
                sys_state = self._build_sys_state(now_s, waiting, active, ewma_service_s)
                if policy.supports_kv_shedding:
                    shed_choice = policy.try_kv_shed(
                        [(j.session, j.kv_tokens_held) for j in active if j is not protect_job],
                        sys_state,
                        required_kv_tokens=required_extra,
                    )
                    if shed_choice is not None:
                        rid, ckpt_idx, score = shed_choice
                        victim = next((j for j in active if j.event.arrival_idx == rid), None)
                        if victim is not None:
                            victim.session.done = True
                            victim.session.exit_score = score
                            victim.session.shed_exit = True
                            victim.session.exit_reason = "kv_shed"
                            finish_job(victim, ckpt_idx, shed=True)
                            continue
                # Standard vLLM-style LIFO preemption: suspend newest other active job & preserve state
                victims = [j for j in active if j is not protect_job]
                if not victims:
                    break
                victim = max(victims, key=lambda j: (j.first_dispatch_s, j.event.arrival_idx))
                active.remove(victim)
                gen_tok = self._generated_tokens_so_far(victim)
                lost_tok = int(victim.traj.prompt_tokens) + gen_tok + self._partial_readout_tokens(victim)
                recomp_s = (
                    (float(lost_tok) / max(1.0, hw.prefill_tok_per_s)) * hw.preemption_recompute_factor
                    + hw.preemption_overhead_s
                )
                victim.preemptions += 1
                # An interrupted rebuild loses its unfinished work. Schedule one
                # new rebuild; charge only work actually processed on resumption.
                victim.pending_resume_recomp_s = recomp_s
                victim.pending_resume_recomp_tokens = lost_tok
                victim.rem_recompute_s = 0.0
                victim.kv_tokens_held = 0
                victim.waiting_since_s = now_s
                waiting.appendleft(victim)
            return (total_kv() + required_extra) <= hw.kv_capacity_tokens or len(active) <= 1

        def admit_waiting() -> None:
            while waiting and len(active) < hw.max_batch_size:
                head = waiting[0]

                if isinstance(head, _ActiveJob):
                    # Resuming a previously preempted job: preserve session, progress, and resource totals
                    job = head
                    tr = job.traj
                    resume_readout = policy.observes_intermediate_checkpoints or (
                        job.next_ckpt_idx >= job.target_stop_idx
                    )
                    need_kv = min(
                        self._kv_needed_for_ckpt(
                            tr,
                            job.next_ckpt_idx,
                            include_readout=resume_readout,
                        ),
                        hw.kv_capacity_tokens,
                    )
                    if active and (total_kv() + need_kv) > int(0.95 * hw.kv_capacity_tokens):
                        if policy.supports_kv_shedding:
                            sys_state = self._build_sys_state(now_s, waiting, active, ewma_service_s)
                            shed_choice = policy.try_kv_shed(
                                [(j.session, j.kv_tokens_held) for j in active],
                                sys_state,
                                required_kv_tokens=need_kv,
                            )
                            if shed_choice is not None:
                                rid, ckpt_idx, score = shed_choice
                                victim = next((j for j in active if j.event.arrival_idx == rid), None)
                                if victim is not None:
                                    victim.session.done = True
                                    victim.session.exit_score = score
                                    victim.session.shed_exit = True
                                    victim.session.exit_reason = "kv_shed"
                                    finish_job(victim, ckpt_idx, shed=True)
                                    continue
                        break

                    waiting.popleft()
                    job.total_queue_wait_s += max(0.0, now_s - job.waiting_since_s)
                    job.kv_tokens_held = need_kv
                    # Pay ONLY fast batched prefill recomputation to restore KV, then resume remaining decode
                    if job.pending_resume_recomp_s > 0.0:
                        job.rem_recompute_s = job.pending_resume_recomp_s
                        job.resume_recompute_total_s = job.pending_resume_recomp_s
                        job.resume_recompute_total_tokens = job.pending_resume_recomp_tokens
                        job.resume_recompute_counted_tokens = 0
                        job.pending_resume_recomp_s = 0.0
                        job.pending_resume_recomp_tokens = 0
                    active.append(job)
                    continue

                # Fresh WorkloadEvent admission
                ev = head
                tr = self.trajectories[ev.qid]
                e = tr.view_len(ev.budget) - 1
                if policy.observes_intermediate_checkpoints:
                    target_stop = e
                else:
                    tgt_tok = policy.target_budget_tokens(ev.budget)
                    if tgt_tok is None:
                        target_stop = e
                    else:
                        target_stop = e
                        for i in range(e + 1):
                            if int(tr.n[i]) >= tgt_tok:
                                target_stop = i
                                break
                first_idx = 0
                first_readout = policy.observes_intermediate_checkpoints or (first_idx == target_stop)
                init_kv = self._kv_needed_for_ckpt(
                    tr,
                    min(1, target_stop),
                    include_readout=policy.observes_intermediate_checkpoints,
                )
                if active and (total_kv() + init_kv) > int(0.95 * hw.kv_capacity_tokens):
                    if policy.supports_kv_shedding:
                        sys_state = self._build_sys_state(now_s, waiting, active, ewma_service_s)
                        shed_choice = policy.try_kv_shed(
                            [(j.session, j.kv_tokens_held) for j in active],
                            sys_state,
                            required_kv_tokens=init_kv,
                        )
                        if shed_choice is not None:
                            rid, ckpt_idx, score = shed_choice
                            victim = next((j for j in active if j.event.arrival_idx == rid), None)
                            if victim is not None:
                                victim.session.done = True
                                victim.session.exit_score = score
                                victim.session.shed_exit = True
                                victim.session.exit_reason = "kv_shed"
                                finish_job(victim, ckpt_idx, shed=True)
                                continue
                    break

                waiting.popleft()
                sys_state = self._build_sys_state(now_s, waiting, active, ewma_service_s)
                checker = MatrixChecker(tr.E)
                info = RequestInfo(
                    position=ev.arrival_idx,
                    question_id=ev.qid,
                    budget=ev.budget,
                    prompt_tokens=tr.prompt_tokens,
                    arrival_s=ev.arrival_s,
                    domain=ev.domain or tr.domain,
                )
                c0 = time.thread_time() if self.measure_policy_cpu else 0.0
                sess = policy.start_request(ev.arrival_idx, info, checker, sys_state)
                cpu_dt = (time.thread_time() - c0) if self.measure_policy_cpu else 0.0

                prefill_s = float(tr.prefill_s) if tr.prefill_s > 0.0 else (tr.prompt_tokens / hw.prefill_tok_per_s)
                first_work = prefill_s + self._seg_work_s(tr, -1, first_idx, include_readout=first_readout)
                init_held = self._kv_needed_for_ckpt(tr, first_idx, include_readout=first_readout)
                job = _ActiveJob(
                    event=ev,
                    traj=tr,
                    endpoint_idx=e,
                    target_stop_idx=target_stop,
                    checker=checker,
                    session=sess,
                    first_dispatch_s=now_s,
                    in_flight_at_dispatch=len(active) + 1,
                    kv_util_at_dispatch=sys_state.kv_utilization,
                    next_ckpt_idx=first_idx,
                    last_eval_idx=-1,
                    rem_work_s=first_work,
                    seg_total_work_s=first_work,
                    kv_tokens_held=min(init_held, hw.kv_capacity_tokens),
                    segment_has_readout=first_readout,
                    total_queue_wait_s=max(0.0, now_s - ev.arrival_s),
                    waiting_since_s=ev.arrival_s,
                    policy_cpu_s=cpu_dt,
                )
                active.append(job)

        # Main discrete-event loop
        while next_arr_ptr < n_total or waiting or active:
            while next_arr_ptr < n_total and workload[next_arr_ptr].arrival_s <= now_s + 1e-12:
                ev = workload[next_arr_ptr]
                waiting.append(ev)
                last_regime = ev.regime
                last_rate = ev.instantaneous_rate
                next_arr_ptr += 1

            admit_waiting()

            if not active:
                if next_arr_ptr < n_total:
                    now_s = float(workload[next_arr_ptr].arrival_s)
                    continue
                break

            kv_now = total_kv()
            mult = hw.step_multiplier(len(active), kv_now)
            min_rem_work = min(j.rem_work_s + j.rem_recompute_s for j in active)
            dt_ckpt = max(0.0, min_rem_work * mult)
            t_ckpt = now_s + dt_ckpt
            t_arr = float(workload[next_arr_ptr].arrival_s) if next_arr_ptr < n_total else math.inf

            # Exact dt / work_done on checkpoint events to prevent float64 cancellation at large now_s
            if t_ckpt <= t_arr:
                dt = dt_ckpt
                work_done = min_rem_work
                now_s = t_ckpt
                ckpt_event = True
            else:
                dt = max(0.0, t_arr - now_s)
                work_done = dt / mult
                now_s = t_arr
                ckpt_event = False

            if dt > 0.0 or ckpt_event:
                total_gpu_busy_wall_s += dt
                share = dt / float(len(active))
                for j in active:
                    remaining_before = j.rem_work_s + j.rem_recompute_s
                    rebuild_done = min(work_done, j.rem_recompute_s)
                    j.rem_recompute_s = max(0.0, j.rem_recompute_s - rebuild_done)
                    j.recompute_s += rebuild_done
                    if j.resume_recompute_total_s > 0.0:
                        frac = min(1.0, max(0.0, 1.0 - j.rem_recompute_s / j.resume_recompute_total_s))
                        rebuilt_tokens = int(round(frac * j.resume_recompute_total_tokens))
                        j.recompute_tokens += max(0, rebuilt_tokens - j.resume_recompute_counted_tokens)
                        j.resume_recompute_counted_tokens = rebuilt_tokens
                    decode_done = max(0.0, work_done - rebuild_done)
                    if ckpt_event and remaining_before <= min_rem_work + 1e-12:
                        j.rem_work_s = 0.0
                        j.rem_recompute_s = 0.0
                    else:
                        j.rem_work_s = max(0.0, j.rem_work_s - decode_done)
                    j.total_active_s += dt
                    j.gpu_busy_share_s += share
                    j.kv_token_seconds += float(j.kv_tokens_held) * dt

            while next_arr_ptr < n_total and workload[next_arr_ptr].arrival_s <= now_s + 1e-12:
                ev = workload[next_arr_ptr]
                waiting.append(ev)
                last_regime = ev.regime
                last_rate = ev.instantaneous_rate
                next_arr_ptr += 1

            ready_jobs = [j for j in active if j.rem_work_s + j.rem_recompute_s <= 1e-11]
            ready_jobs.sort(key=lambda j: j.event.arrival_idx)
            for job in ready_jobs:
                if job not in active:
                    continue
                idx = job.next_ckpt_idx
                tr = job.traj
                job.last_eval_idx = idx
                did_readout = policy.observes_intermediate_checkpoints or (idx >= job.target_stop_idx)
                if did_readout:
                    job.readout_s_acc += float(tr.greedy_s[idx])
                    job.readout_tok_acc += int(tr.greedy_tok[idx])

                if not policy.observes_intermediate_checkpoints:
                    if idx >= job.target_stop_idx:
                        job.session.exit_reason = "static_budget" if idx < job.endpoint_idx else (
                            "natural_end" if not bool(tr.thinking[idx]) else "cap"
                        )
                        finish_job(job, idx, shed=False)
                    else:
                        nxt = idx + 1
                        job.next_ckpt_idx = nxt
                        nxt_readout = nxt >= job.target_stop_idx
                        seg_w = self._seg_work_s(tr, idx, nxt, include_readout=nxt_readout)
                        job.rem_work_s = seg_w
                        job.seg_total_work_s = seg_w
                        job.segment_has_readout = nxt_readout
                        new_kv = min(
                            self._kv_needed_for_ckpt(tr, nxt, include_readout=nxt_readout),
                            hw.kv_capacity_tokens,
                        )
                        extra_kv = max(0, new_kv - job.kv_tokens_held)
                        if extra_kv > 0 and (total_kv() + extra_kv) > hw.kv_capacity_tokens:
                            free_kv_if_needed(extra_kv, protect_job=job)
                        job.kv_tokens_held = new_kv
                    continue

                job.checker.reveal(idx)
                cp = self._make_checkpoint(tr, idx, job.event.budget, job.endpoint_idx)
                sys_state = self._build_sys_state(now_s, waiting, active, ewma_service_s)
                c0 = time.thread_time() if self.measure_policy_cpu else 0.0
                dec = job.session.observe(cp, sys_state)
                if self.measure_policy_cpu:
                    job.policy_cpu_s += time.thread_time() - c0

                if dec.stop or cp.is_endpoint or idx >= job.endpoint_idx:
                    finish_job(job, idx, shed=False)
                else:
                    nxt = idx + 1
                    job.next_ckpt_idx = nxt
                    seg_w = self._seg_work_s(tr, idx, nxt, include_readout=True)
                    job.rem_work_s = seg_w
                    job.seg_total_work_s = seg_w
                    job.segment_has_readout = True
                    new_kv = min(
                        self._kv_needed_for_ckpt(tr, nxt, include_readout=True),
                        hw.kv_capacity_tokens,
                    )
                    extra_kv = max(0, new_kv - job.kv_tokens_held)
                    if extra_kv > 0 and (total_kv() + extra_kv) > hw.kv_capacity_tokens:
                        free_kv_if_needed(extra_kv, protect_job=job)
                    job.kv_tokens_held = new_kv

        if len(outcomes) != n_total:
            raise RuntimeError(f"Simulation delivered {len(outcomes)} of {n_total} requests")
        wall_sim_s = time.perf_counter() - t_wall0
        summary = summarize_outcomes(outcomes, hw=hw, total_gpu_busy_wall_s=total_gpu_busy_wall_s)
        audit_obj = policy.audit_theorem1(c_max=hw.max_batch_size)
        audit_dict = None
        if audit_obj is not None:
            audit_dict = dict(
                n_updates=audit_obj.n_updates,
                mean_q=audit_obj.mean_q,
                mean_s_star=audit_obj.mean_s_star,
                empirical_overshoot=audit_obj.empirical_overshoot,
                theoretical_slack=audit_obj.theoretical_slack,
                bound_satisfied=audit_obj.bound_satisfied,
                identity_residual=audit_obj.identity_residual,
                min_L=audit_obj.min_L,
                theoretical_L_lower_barrier=audit_obj.theoretical_L_lower_barrier,
                barrier_satisfied=audit_obj.barrier_satisfied,
                max_observed_concurrency=audit_obj.max_observed_concurrency,
                cap_hits=audit_obj.cap_hits,
            )
        return SimulationResult(
            policy_name=policy.name,
            hardware_name=hw.name,
            outcomes=outcomes,
            trace=trace,
            summary=summary,
            theorem1_audit=audit_dict,
            wall_sim_s=wall_sim_s,
        )


def summarize_outcomes(
    outcomes: Sequence[RequestOutcome],
    hw: HardwareProfile,
    total_gpu_busy_wall_s: Optional[float] = None,
) -> Dict[str, float]:
    """Compute standardized edge-serving + risk + accuracy + conservation metrics."""
    if not outcomes:
        return {}
    n = len(outcomes)
    e2e = np.array([o.e2e_latency_s for o in outcomes], dtype=float)
    qwait = np.array([o.queue_wait_s for o in outcomes], dtype=float)
    srv = np.array([o.service_s for o in outcomes], dtype=float)
    dis = np.array([o.disagreement for o in outcomes], dtype=float)
    acc = np.array([o.gold_correct for o in outcomes], dtype=float)
    ref_acc = np.array([o.ref_correct for o in outcomes], dtype=float)
    tok = np.array([o.total_tokens for o in outcomes], dtype=float)
    gen_tok = np.array([o.generated_tokens if o.generated_tokens > 0 else (o.reasoning_tokens + o.readout_tokens) for o in outcomes], dtype=float)
    ref_tok = np.array([o.ref_tokens for o in outcomes], dtype=float)
    gpu_s = np.array([o.gpu_busy_share_s for o in outcomes], dtype=float)
    ref_s = np.array([o.ref_serial_s for o in outcomes], dtype=float)
    slo = np.array([1.0 if o.slo_met else 0.0 for o in outcomes], dtype=float)
    kv_u = np.array([o.kv_util_at_dispatch for o in outcomes], dtype=float)
    gated = [o for o in outcomes if o.q_valid_gate]

    # Controller threshold oscillation diagnostics (ordered by completion index for Theorem 2)
    b_std = float("nan")
    mean_abs_dlog_b = float("nan")
    p95_abs_dlog_b = float("nan")
    frac_b_below_002 = float("nan")
    if len(gated) >= 2:
        gated_sorted = sorted(gated, key=lambda o: o.completion_idx)
        b_arr = np.array([o.b_update_after for o in gated_sorted], dtype=float)
        b_before = np.array([o.b_update_before for o in gated_sorted], dtype=float)
        b_valid = b_arr[np.isfinite(b_arr) & (b_arr > 0.0)]
        if len(b_valid) >= 2:
            b_std = float(np.std(b_valid))
            ok = np.isfinite(b_arr) & np.isfinite(b_before) & (b_arr > 0.0) & (b_before > 0.0)
            dlogb = np.abs(np.log(b_arr[ok]) - np.log(b_before[ok]))
            mean_abs_dlog_b = float(np.mean(dlogb))
            p95_abs_dlog_b = float(np.quantile(dlogb, 0.95))
            frac_b_below_002 = float(np.mean(b_valid < 0.02))

    sum_gpu_s = float(np.sum(gpu_s))
    gpu_wall = sum_gpu_s if total_gpu_busy_wall_s is None else float(total_gpu_busy_wall_s)
    gpu_cons_err = abs(sum_gpu_s - gpu_wall)
    timing_cons_err = float(np.max(np.abs(e2e - (qwait + srv))))
    t_span = max(1e-6, max(o.finish_s for o in outcomes) - min(o.arrival_s for o in outcomes))
    ratio_serial = float(sum_gpu_s / max(1e-6, float(np.sum(ref_s))))

    return dict(
        n_requests=float(n),
        throughput_rps=float(n / t_span),
        goodput_rps=float(np.sum(slo) / t_span),
        slo_attainment=float(np.mean(slo)),
        e2e_mean_s=float(np.mean(e2e)),
        e2e_p50_s=float(np.quantile(e2e, 0.50)),
        e2e_p95_s=float(np.quantile(e2e, 0.95)),
        e2e_p99_s=float(np.quantile(e2e, 0.99)),
        queue_wait_mean_s=float(np.mean(qwait)),
        queue_wait_p95_s=float(np.quantile(qwait, 0.95)),
        service_mean_s=float(np.mean(srv)),
        # Risk, disagreement, and accuracy (explicitly separate quantities)
        disagreement_rate=float(np.mean(dis)),
        gold_accuracy=float(np.mean(acc)),
        ref_gold_accuracy=float(np.mean(ref_acc)),
        delta_gold_accuracy=float(np.mean(acc - ref_acc)),
        harm_rate=float(np.mean([o.harm for o in outcomes])),
        rescue_rate=float(np.mean([o.rescue for o in outcomes])),
        early_exit_rate=float(np.mean([1.0 if o.early else 0.0 for o in outcomes])),
        # Controller / dynamic target summaries (gate-open requests)
        mean_q_feedback=float(np.mean([o.q_feedback for o in gated])) if gated else float("nan"),
        mean_s_star=float(np.mean([o.s_star_complete for o in gated])) if gated else float("nan"),
        mean_b=float(np.mean([o.b_dispatch for o in gated])) if gated else float("nan"),
        b_std=b_std,
        mean_abs_dlog_b=mean_abs_dlog_b,
        p95_abs_dlog_b=p95_abs_dlog_b,
        frac_b_below_002=frac_b_below_002,
        # Resource, KV & exact conservation metrics (decoded vs recomputed tokens kept strictly separate)
        generated_token_ratio_vs_ref=float(np.sum(gen_tok) / max(1.0, float(np.sum(ref_tok)))),
        token_ratio_vs_ref=float(np.sum(tok) / max(1.0, float(np.sum(ref_tok)))),
        total_gpu_busy_s=sum_gpu_s,
        gpu_time_ratio_vs_serial_ref=ratio_serial,
        gpu_time_ratio_vs_ref=ratio_serial,  # backward-compatible alias; NOT relative to concurrent Full
        gpu_conservation_err_s=gpu_cons_err,
        timing_conservation_err_s=timing_cons_err,
        kv_util_mean=float(np.mean(kv_u)),
        kv_util_p95=float(np.quantile(kv_u, 0.95)),
        total_preemptions=float(sum(o.preemptions for o in outcomes)),
        total_kv_shed_exits=float(sum(1 for o in outcomes if o.shed_exit)),
        total_recompute_tokens=float(sum(o.recompute_tokens for o in outcomes)),
        total_recompute_s=float(sum(o.recompute_s for o in outcomes)),
        policy_cpu_ms_per_req=float(1000.0 * np.mean([o.policy_cpu_s for o in outcomes])),
        slo_target_s=float(hw.slo_e2e_s),
    )
