"""Arrival-process and non-stationary cross-domain workload generators for edge serving simulation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .store_adapter import CellDataset, deterministic_question_order, rotate_budgets
from .types import HardwareProfile, Trajectory, WorkloadEvent


def estimate_full_capacity_rps(
    trajectories: Dict[str, Trajectory],
    stream_views: Sequence[Tuple[str, int]],
    hw: HardwareProfile,
    sample_limit: int = 500,
) -> float:
    """Estimate maximum sustainable throughput (requests/s) of plain Full reasoning on `hw`.

    Accounts for BOTH compute saturation (continuous-batching throughput at optimal batch size)
    and KV-cache memory saturation (active batch capped by KV pool / mean active KV footprint).
    Used solely to normalize arrival-rate sweeps (rho_full = lambda / lambda_max_full).
    """
    subset = stream_views[: min(len(stream_views), sample_limit)]
    if not subset:
        return 0.1
    decode_s_list = []
    prefill_s_list = []
    kv_mid_list = []
    for q, B in subset:
        tr = trajectories[q]
        e = tr.view_len(B) - 1
        decode_s = float(tr.reasoning_s[e] + tr.greedy_s[e])
        if decode_s <= 0.0:
            decode_s = float(tr.n[e] + tr.greedy_tok[e]) * hw.default_tpot_s
        decode_s_list.append(decode_s)
        prefill_s_list.append(float(tr.prefill_s))
        # Average KV footprint over lifetime is prompt + ~0.55 * final_reasoning_tokens
        kv_mid = hw.kv_tokens_rounded(int(tr.prompt_tokens + 0.55 * int(tr.n[e])))
        kv_mid_list.append(kv_mid)

    mean_decode_s = float(np.mean(decode_s_list))
    mean_prefill_s = float(np.mean(prefill_s_list))
    mean_kv = max(1.0, float(np.mean(kv_mid_list)))

    # Maximum effective concurrency respecting both max_batch_size and KV pool
    kv_batch_cap = max(1, int(0.85 * hw.kv_capacity_tokens / mean_kv))
    m_eff = min(hw.max_batch_size, kv_batch_cap)
    active_kv = min(hw.kv_capacity_tokens, int(m_eff * mean_kv))
    mult = hw.step_multiplier(m_eff, active_kv)
    # Effective throughput: m_eff requests share decode steps at multiplier `mult`, plus serial prefill
    mean_effective_service_s = (mean_decode_s * mult) / float(m_eff) + mean_prefill_s
    return float(1.0 / max(1e-6, mean_effective_service_s))


def _repeat_views(
    views: Sequence[Tuple[str, int, str]],
    target_n: Optional[int],
) -> List[Tuple[str, int, str]]:
    if target_n is None or target_n <= len(views):
        return list(views[:target_n]) if target_n is not None else list(views)
    out: List[Tuple[str, int, str]] = []
    while len(out) < target_n:
        rem = target_n - len(out)
        out.extend(views[:rem])
    return out


def build_stationary_poisson_workload(
    cell: CellDataset,
    arrival_rate_rps: float,
    order_seed: int = 0,
    rotation: int = 0,
    arrival_seed: int = 100,
    max_requests: Optional[int] = None,
    regime_label: str = "stationary",
) -> List[WorkloadEvent]:
    """Stationary Poisson arrival stream over a single cell's test questions."""
    if arrival_rate_rps <= 0.0:
        raise ValueError("arrival_rate_rps must be positive")
    qids = deterministic_question_order(cell.test_qids, order_seed)
    pairs = rotate_budgets(qids, cell.budgets, rotation)
    triples = _repeat_views([(q, B, cell.dataset) for q, B in pairs], max_requests)
    rng = np.random.default_rng(arrival_seed)
    inter = rng.exponential(scale=1.0 / arrival_rate_rps, size=len(triples))
    times = np.cumsum(inter)
    times = times - times[0]
    return [
        WorkloadEvent(
            arrival_idx=i,
            arrival_s=float(times[i]),
            qid=q,
            budget=B,
            domain=dom,
            regime=regime_label,
            instantaneous_rate=float(arrival_rate_rps),
        )
        for i, (q, B, dom) in enumerate(triples)
    ]


def build_bursty_wave_workload(
    cell: CellDataset,
    base_capacity_rps: float,
    order_seed: int = 0,
    rotation: int = 0,
    arrival_seed: int = 200,
    max_requests: Optional[int] = None,
    phases: Optional[Sequence[Tuple[str, float, float]]] = None,
) -> List[WorkloadEvent]:
    """Piecewise non-stationary surge & recovery workload (E2).

    `phases` is a list of `(regime_name, fraction_of_requests, load_multiplier_of_base_capacity)`.
    Default 5-phase profile:
      1. Warmup / low load (0.45x): predictor learns cleanly, Lyapunov keeps s*_t at s_min.
      2. First burst surge (1.35x): exceeds Full capacity -> tests rapid dynamic s*_t elevation.
      3. Recovery valley (0.45x): tests clean recovery of s*_t back to s_min and queue drain.
      4. Sharp heavy spike (1.60x): stresses KV pool & graceful risk-safe shedding.
      5. Cool-down tail (0.50x): confirms stability and post-surge fidelity restoration.
    """
    if phases is None:
        phases = (
            ("low_warmup", 0.22, 0.45),
            ("surge_1", 0.22, 1.35),
            ("recovery_1", 0.18, 0.45),
            ("surge_2_heavy", 0.20, 1.60),
            ("cooldown", 0.18, 0.50),
        )
    qids = deterministic_question_order(cell.test_qids, order_seed)
    pairs = rotate_budgets(qids, cell.budgets, rotation)
    triples = _repeat_views([(q, B, cell.dataset) for q, B in pairs], max_requests)
    n_total = len(triples)

    # Normalize phase fractions to exact request counts
    fracs = np.asarray([p[1] for p in phases], dtype=float)
    fracs = fracs / fracs.sum()
    counts = np.floor(fracs * n_total).astype(int)
    counts[-1] += n_total - int(counts.sum())

    rng = np.random.default_rng(arrival_seed)
    events: List[WorkloadEvent] = []
    cur_t = 0.0
    idx = 0
    for (name, _, mult), cnt in zip(phases, counts):
        rate = max(1e-4, float(base_capacity_rps) * float(mult))
        inter = rng.exponential(scale=1.0 / rate, size=int(cnt))
        for dt in inter:
            if idx > 0:
                cur_t += float(dt)
            q, B, dom = triples[idx]
            events.append(
                WorkloadEvent(
                    arrival_idx=idx,
                    arrival_s=cur_t,
                    qid=q,
                    budget=B,
                    domain=dom,
                    regime=name,
                    instantaneous_rate=rate,
                )
            )
            idx += 1
    return events


def build_mmbp_workload(
    cell: CellDataset,
    base_capacity_rps: float,
    order_seed: int = 0,
    rotation: int = 0,
    arrival_seed: int = 300,
    max_requests: Optional[int] = None,
    low_mult: float = 0.40,
    high_mult: float = 1.65,
    p_low_to_high: float = 0.015,
    p_high_to_low: float = 0.030,
) -> List[WorkloadEvent]:
    """Two-state Markov-Modulated Burst Process (MMBP) mimicking BurstGPT-like edge traffic."""
    qids = deterministic_question_order(cell.test_qids, order_seed)
    pairs = rotate_budgets(qids, cell.budgets, rotation)
    triples = _repeat_views([(q, B, cell.dataset) for q, B in pairs], max_requests)
    rng = np.random.default_rng(arrival_seed)

    state_high = False
    cur_t = 0.0
    events: List[WorkloadEvent] = []
    for idx, (q, B, dom) in enumerate(triples):
        if idx > 0:
            if not state_high and rng.random() < p_low_to_high:
                state_high = True
            elif state_high and rng.random() < p_high_to_low:
                state_high = False
        rate = max(1e-4, base_capacity_rps * (high_mult if state_high else low_mult))
        if idx > 0:
            cur_t += float(rng.exponential(scale=1.0 / rate))
        events.append(
            WorkloadEvent(
                arrival_idx=idx,
                arrival_s=cur_t,
                qid=q,
                budget=B,
                domain=dom,
                regime="mmbp_burst" if state_high else "mmbp_idle",
                instantaneous_rate=rate,
            )
        )
    return events


def build_cross_domain_shift_workload(
    cells_in_order: Sequence[Tuple[str, CellDataset, int, float]],
    hw: HardwareProfile,
    order_seed: int = 0,
    rotation: int = 0,
    arrival_seed: int = 400,
) -> Tuple[Dict[str, Trajectory], List[WorkloadEvent]]:
    """Construct a multi-regime non-stationary domain-shift stream (E3: GSM8K -> MATH -> MMLU-Pro -> GSM8K).

    `cells_in_order` is a sequence of `(stage_name, cell_dataset, n_requests_in_stage, load_mult_of_stage_full_cap)`.
    Trajectories from all cells are merged with domain-prefixed keys so there are zero QID collisions.
    """
    merged_trajs: Dict[str, Trajectory] = {}
    rng = np.random.default_rng(arrival_seed)
    events: List[WorkloadEvent] = []
    cur_t = 0.0
    g_idx = 0

    for stage_idx, (stage_name, cell, n_req, load_mult) in enumerate(cells_in_order):
        prefix = f"s{stage_idx}_{cell.dataset}__"
        qids = deterministic_question_order(cell.test_qids, order_seed + 17 * stage_idx)
        pairs = rotate_budgets(qids, cell.budgets, rotation)
        stage_views = _repeat_views([(q, B, cell.dataset) for q, B in pairs], n_req)
        cap_rps = estimate_full_capacity_rps(cell.trajectories, [(q, B) for q, B, _ in stage_views], hw)
        rate = max(1e-4, cap_rps * float(load_mult))

        for q, B, dom in stage_views:
            mq = prefix + q
            if mq not in merged_trajs:
                orig = cell.trajectories[q]
                merged_trajs[mq] = Trajectory(
                    qid=mq,
                    block=orig.block,
                    level=orig.level,
                    prompt_tokens=orig.prompt_tokens,
                    prefill_s=orig.prefill_s,
                    n=orig.n,
                    thinking=orig.thinking,
                    valid=orig.valid,
                    C=orig.C,
                    answers=orig.answers,
                    greedy_s=orig.greedy_s,
                    greedy_tok=orig.greedy_tok,
                    keep_s=orig.keep_s,
                    reasoning_s=orig.reasoning_s,
                    E=orig.E,
                    domain=dom,
                    gold_correct=orig.gold_correct,
                )
            if g_idx > 0:
                cur_t += float(rng.exponential(scale=1.0 / rate))
            events.append(
                WorkloadEvent(
                    arrival_idx=g_idx,
                    arrival_s=cur_t,
                    qid=mq,
                    budget=B,
                    domain=dom,
                    regime=stage_name,
                    instantaneous_rate=rate,
                )
            )
            g_idx += 1

    return merged_trajs, events
