"""Core data structures for Lyapunov-PAREX simulation, policies, and live serving."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class RequestInfo:
    """Policy-visible request metadata at arrival/dispatch."""
    position: int               # 0-based arrival index
    question_id: str            # opaque task id (never used as feature)
    budget: int                 # assigned reasoning token budget B
    prompt_tokens: int = 0
    arrival_s: float = 0.0
    domain: str = ""            # optional metadata for offline analysis only (never seen by policy)


@dataclass(frozen=True)
class Checkpoint:
    """Single revealed checkpoint along a reasoning trajectory."""
    index: int
    tokens: int
    budget: int
    is_endpoint: bool
    endpoint_reason: Optional[str]   # 'natural_end' | 'cap' | None
    valid: bool
    answer: Optional[str]
    confidence: Optional[float]


@dataclass(frozen=True)
class Decision:
    """Policy decision at a checkpoint."""
    stop: bool
    score: Optional[float] = None
    threshold: Optional[float] = None
    reason: str = ""


@dataclass
class Trajectory:
    """Recorded full trajectory compatible with cs-paper-v0.3 TraceSet."""
    qid: str
    block: int
    level: int
    prompt_tokens: int
    prefill_s: float
    n: np.ndarray               # int reasoning token counts at checkpoints
    thinking: np.ndarray        # bool: True while inside <think>
    valid: np.ndarray           # bool: valid parseable trial answer
    C: np.ndarray               # float: geometric-mean confidence (nan if invalid)
    answers: List[Optional[str]]
    greedy_s: np.ndarray        # float: recorded single-request readout seconds
    greedy_tok: np.ndarray      # int: readout tokens
    keep_s: np.ndarray          # float: optional snapshot overhead
    reasoning_s: np.ndarray     # float: cumulative reasoning seconds up to checkpoint
    E: np.ndarray               # bool (L, L): pairwise equivalence matrix
    domain: str = ""            # dataset label (e.g. gsm8k, math500_clean, mmlu_pro)
    gold_correct: Optional[np.ndarray] = None  # PRIVATE evaluator-only bool/int (L,)

    def view_len(self, budget: int) -> int:
        """Number of visible checkpoints within reasoning budget B."""
        for i in range(len(self.n)):
            if int(self.n[i]) > budget:
                break
            if (not bool(self.thinking[i])) or int(self.n[i]) == budget:
                return i + 1
        # Fallback if recording ended cleanly before cap without explicit thinking=False
        valid_idx = [i for i in range(len(self.n)) if int(self.n[i]) <= budget]
        if valid_idx:
            return valid_idx[-1] + 1
        raise RuntimeError(f"{self.qid}: no terminal checkpoint within budget {budget}")


@dataclass
class HardwareProfile:
    """Single-node edge GPU compute & KV-cache model for continuous-batching simulation.

    At batch size m = 1, decode time matches the recorded single-request trace speed
    (multiplied by `base_decode_scale` = 1.0). For m > 1, continuous batching amortizes
    weight loads across the batch while incurring memory-bandwidth interference:

        step_time(m, K_tot) = base_tpot * (1 + batch_alpha * (m - 1) + kv_alpha * (K_tot / kv_capacity_tokens))

    Because all m requests advance by 1 token during step_time, aggregate throughput scales as
    m / (1 + batch_alpha * (m - 1) + kv_alpha * rho_kv), while per-request TPOT increases smoothly
    under heavy batching and KV saturation.
    """
    name: str = "rtx4090_24gb_r1_8b"
    gpu_name: str = "NVIDIA GeForce RTX 4090"
    vram_gb: float = 24.0
    model_weights_gb: float = 16.1
    runtime_overhead_gb: float = 2.0
    kv_bytes_per_token: int = 131072          # 128 KiB/token for Llama-3-8B / R1-Distill-8B (bf16, 32L, 8 KV heads, d=128)
    kv_capacity_tokens: int = 46080           # (~5.9 GiB usable KV pool on 24 GB card -> 2,880 blocks of 16 tokens)
    kv_block_size: int = 16
    max_batch_size: int = 16                  # hard concurrency cap C_max
    base_decode_scale: float = 1.0            # 1.0 = exact recorded single-request decode speed
    batch_alpha: float = 0.065                # per additional concurrent sequence decode slowdown
    kv_alpha: float = 0.20                    # slowdown at 100% KV pool occupancy (attention memory bandwidth)
    prefill_tok_per_s: float = 4500.0         # fallback prefill speed when prefill_s is unavailable
    prefix_sharing_readout: bool = True       # True = PagedAttention / APC shares KV prefix (only readout suffix uses KV)
    readout_batch_overhead: float = 0.15      # fraction of readout wall time that stalls co-batched decode steps
    preemption_recompute_factor: float = 1.0  # recompute cost multiplier when a request is evicted due to KV OOM
    preemption_overhead_s: float = 0.05       # scheduler/page-table overhead per eviction
    slo_e2e_s: float = 45.0                   # default end-to-end latency SLO target (seconds)
    default_tpot_s: float = 0.022             # fallback ~45 tok/s if trajectory has 0 reasoning_s

    def kv_tokens_rounded(self, n_tokens: int) -> int:
        b = max(1, int(self.kv_block_size))
        return ((max(0, int(n_tokens)) + b - 1) // b) * b

    def step_multiplier(self, active_batch: int, active_kv_tokens: int) -> float:
        m = max(1, int(active_batch))
        rho = min(2.0, max(0.0, float(active_kv_tokens) / max(1.0, float(self.kv_capacity_tokens))))
        return self.base_decode_scale * (1.0 + self.batch_alpha * (m - 1) + self.kv_alpha * rho)


@dataclass
class WorkloadEvent:
    """Single arriving request in a discrete-event workload."""
    arrival_idx: int
    arrival_s: float
    qid: str
    budget: int
    domain: str = ""
    regime: str = "steady"
    instantaneous_rate: float = 0.0


@dataclass
class RequestOutcome:
    """Complete per-request log combining policy decisions, queuing/KV telemetry, and private evaluation."""
    arrival_idx: int
    completion_idx: int
    qid: str
    domain: str
    regime: str
    budget: int
    arrival_s: float
    dispatch_s: float              # first time admitted to GPU (preserved across preemptions)
    finish_s: float
    queue_wait_s: float            # total time spent in waiting queue (initial + preempted re-queue waits)
    service_s: float               # total active GPU time (prefill + decode + readouts + recompute)
    e2e_latency_s: float           # exact queue_wait_s + service_s == finish_s - arrival_s
    slo_met: bool
    exit_index: int
    endpoint_index: int
    early: bool
    exit_reason: str
    shed_exit: bool
    preemptions: int
    recompute_tokens: int
    recompute_s: float
    reasoning_tokens: int
    readout_tokens: int
    total_tokens: int              # generated_tokens + recompute_tokens (kept for backward compatibility)
    ref_tokens: int
    ref_serial_s: float
    gpu_busy_share_s: float        # exact share of wall GPU busy time (sums to total_gpu_busy_wall_s across all jobs)
    policy_cpu_s: float
    # Controller & outer-loop state
    s_star_dispatch: float
    s_star_complete: float
    b_dispatch: float
    q_feedback: float
    q_valid_gate: bool
    cap_hit: bool
    in_flight_at_dispatch: int
    in_flight_at_complete: int
    completion_lag: int
    kv_util_at_dispatch: float
    kv_util_at_complete: float
    Q_eff_dispatch: float
    M_eff_dispatch: float
    # Private evaluation (strictly never fed back to any policy)
    disagreement: int
    gold_correct: int
    ref_correct: int
    harm: int
    rescue: int
    # Diagnostics
    generated_tokens: int = 0      # reasoning_tokens + readout_tokens (excludes prefill-recomputed tokens)
    phase: int = 0
    fit_done: bool = False
    fit_converged: bool = True
    checker_calls: int = 0
    last_score: float = float("nan")
    b_update_before: float = float("nan")
    b_update_after: float = float("nan")
    extra: Dict[str, float] = field(default_factory=dict)
