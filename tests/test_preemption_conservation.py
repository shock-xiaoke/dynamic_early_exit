"""Strict tests for preemption-resume semantics, GPU/timing conservation, decoupled KV shedding, and recheck CLI."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

from dynamic_parex.baselines import (
    DeerPolicy,
    FullPolicy,
    make_lyapunov_parex,
    make_simple_load_parex,
    make_static_parex,
)
from dynamic_parex.recheck import run_cell_recheck, write_recheck_audit
from dynamic_parex.simulator import EdgeGPUSimulator
from dynamic_parex.store_adapter import generate_synthetic_cell
from dynamic_parex.types import HardwareProfile, Trajectory, WorkloadEvent


class _CountingDeerPolicy(DeerPolicy):
    """Instrument start_request and observed checkpoint indices to prove preemption resumes without restarting."""

    def __init__(self, lam: float = 0.999999):
        super().__init__(lam=lam)
        self.start_counts: Dict[int, int] = {}
        self.seen_indices: Dict[int, List[int]] = {}

    def start_request(self, request_id, info, checker, sys_state):
        self.start_counts[request_id] = self.start_counts.get(request_id, 0) + 1
        self.seen_indices.setdefault(request_id, [])
        sess = super().start_request(request_id, info, checker, sys_state)
        orig_obs = sess.observe

        def _wrapped(cp, st):
            self.seen_indices[request_id].append(cp.index)
            return orig_obs(cp, st)

        sess.observe = _wrapped
        return sess


def _make_two_req_preemption_fixture():
    """Construct a deterministic 2-request fixture that GUARANTEES >=2 preemptions under tight KV capacity."""
    n_arr = np.array([0, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096], dtype=int)
    L = len(n_arr)
    thinking = np.ones(L, dtype=bool)
    thinking[-1] = False
    valid = np.ones(L, dtype=bool)
    C = np.full(L, 0.70, dtype=float)
    answers = [f"A{i}" for i in range(L)]
    E = np.eye(L, dtype=bool)
    greedy_tok = np.full(L, 20, dtype=int)
    greedy_s = np.full(L, 0.4, dtype=float)
    keep_s = np.zeros(L, dtype=float)
    reasoning_s = n_arr.astype(float) * 0.01  # 5.12s per 512-token chunk
    gold = np.ones(L, dtype=int)

    trajs = {}
    for q in ("q0", "q1"):
        trajs[q] = Trajectory(
            qid=q,
            block=1,
            level=3,
            prompt_tokens=200,
            prefill_s=0.2,
            n=n_arr.copy(),
            thinking=thinking.copy(),
            valid=valid.copy(),
            C=C.copy(),
            answers=list(answers),
            greedy_s=greedy_s.copy(),
            greedy_tok=greedy_tok.copy(),
            keep_s=keep_s.copy(),
            reasoning_s=reasoning_s.copy(),
            E=E.copy(),
            domain="diag_two_req",
            gold_correct=gold.copy(),
        )
    # KV capacity fits both initially (~1500 tok each) then overflows as both grow -> guarantees preemption!
    hw = HardwareProfile(
        name="diag_tight_kv",
        kv_capacity_tokens=3600,
        max_batch_size=4,
        batch_alpha=0.10,
        kv_alpha=0.10,
        prefill_tok_per_s=4000.0,
        slo_e2e_s=200.0,
    )
    workload = [
        WorkloadEvent(arrival_idx=0, arrival_s=0.0, qid="q0", budget=4096, domain="diag_two_req"),
        WorkloadEvent(arrival_idx=1, arrival_s=1.0, qid="q1", budget=4096, domain="diag_two_req"),
    ]
    return trajs, hw, workload


def test_preemption_resumes_in_place_and_conserves_gpu_and_readouts():
    """Exact regression test for Simulator Bugs #1 and #2:
    * Preempted request must NOT restart at checkpoint 0 or re-call start_request;
    * Total GPU busy share across requests must equal total GPU busy wall time to < 1e-11;
    * Readout tokens must match exact checkpoints visited with zero loss or double counting;
    * e2e_latency_s == queue_wait_s + service_s for every request.
    """
    trajs, hw, workload = _make_two_req_preemption_fixture()
    pol = _CountingDeerPolicy(lam=0.999999)  # never early exits -> forces growth into KV preemption
    res = EdgeGPUSimulator(trajs, hw).run(pol, workload)

    assert len(res.outcomes) == 2
    assert res.summary["total_preemptions"] >= 1, "fixture must trigger at least one preemption"

    # Bug #1 check: start_request called ONCE per request; every checkpoint visited strictly once in order 0..8
    for rid in (0, 1):
        assert pol.start_counts[rid] == 1, f"request {rid} restarted {pol.start_counts[rid]} times on preemption!"
        assert pol.seen_indices[rid] == list(range(9)), f"request {rid} repeated/skipped checkpoints: {pol.seen_indices[rid]}"

    # Bug #2 check: exact GPU busy-time conservation, timing conservation, and readout token conservation
    assert res.summary["gpu_conservation_err_s"] < 1e-11
    assert res.summary["timing_conservation_err_s"] < 1e-11
    for o in res.outcomes:
        assert o.readout_tokens == 9 * 20
        assert abs(o.e2e_latency_s - (o.queue_wait_s + o.service_s)) < 1e-11
        if o.preemptions > 0:
            assert o.recompute_tokens > 0
            assert o.recompute_s > 0.0

    # Also verify non-observing FullPolicy under the exact same preemption fixture
    res_full = EdgeGPUSimulator(trajs, hw).run(FullPolicy(), workload)
    assert res_full.summary["total_preemptions"] >= 1
    assert res_full.summary["gpu_conservation_err_s"] < 1e-11
    assert res_full.summary["timing_conservation_err_s"] < 1e-11
    for o in res_full.outcomes:
        assert o.readout_tokens == 20  # single endpoint readout only


def test_decoupled_kv_shedding_on_static_and_simple_load_preserves_theorem1():
    """Verify Risk-Safe Graceful KV Shedding works independently on Static-EWMA and SimpleLoadRule."""
    cell = generate_synthetic_cell(n_questions=150, domain="synthetic_decouple", seed=61, mean_natural_tokens=3600.0)
    hw = HardwareProfile(name="tight_decouple", kv_capacity_tokens=16384, max_batch_size=16, slo_e2e_s=45.0)
    from dynamic_parex.workloads import build_bursty_wave_workload, estimate_full_capacity_rps

    views = [(q, cell.budgets[i % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
    cap = estimate_full_capacity_rps(cell.trajectories, views, hw)
    wl = build_bursty_wave_workload(cell, base_capacity_rps=cap * 1.15, order_seed=0, max_requests=140)
    sim = EdgeGPUSimulator(cell.trajectories, hw)

    for pol in (
        make_static_parex(s_star=0.02, mode="ewma", s_scale=0.05, enable_kv_shedding=True),
        make_simple_load_parex(enable_kv_shedding=True),
        make_lyapunov_parex(V=5.0, slo_e2e_s=45.0, enable_kv_shedding=True),
    ):
        res = sim.run(pol, wl)
        assert res.summary["gpu_conservation_err_s"] < 1e-10
        assert res.summary["timing_conservation_err_s"] < 1e-10
        assert res.theorem1_audit is not None
        assert res.theorem1_audit["bound_satisfied"] is True
        assert res.theorem1_audit["barrier_satisfied"] is True
        assert abs(res.theorem1_audit["identity_residual"]) < 1e-11


def test_recheck_suite_e2e(tmp_path: Path):
    """Run full Block R1 + Block R2 recheck suite on a synthetic cell and validate all outputs & invariants."""
    cell = generate_synthetic_cell(n_questions=120, domain="synthetic_recheck", seed=77, mean_natural_tokens=3000.0)
    hw = HardwareProfile(name="recheck_hw", kv_capacity_tokens=32768, max_batch_size=12, slo_e2e_s=45.0)
    df_r1, df_r2, audits = run_cell_recheck(
        cell=cell,
        hw=hw,
        out_dir=tmp_path / "cell_out",
        order_seeds=(0,),
        load_scales=(1.0,),
        kv_capacities=(16384, 32768),
        max_requests=100,
    )
    manifest = write_recheck_audit(tmp_path, audits, [df_r1], [df_r2])
    assert manifest["theorem1_all_passed"] is True
    assert manifest["resource_conservation_passed"] is True
    assert manifest["max_gpu_conservation_err_s"] < 1e-10
    assert manifest["max_timing_conservation_err_s"] < 1e-10

    # Concurrent Full ratio must be exactly 1.0 for Full itself!
    full_r1 = df_r1[df_r1["policy"] == "Full"]["gpu_time_ratio_vs_concurrent_full"]
    assert np.allclose(full_r1.to_numpy(), 1.0, atol=1e-12)

    for rel in (
        "cell_out/recheck_r1_pareto.csv",
        "cell_out/recheck_r1_pareto_mean.csv",
        "cell_out/recheck_r2_kv_factorial.csv",
        "cell_out/recheck_r2_kv_factorial_mean.csv",
        "cell_out/figures/fig_recheck_r1_pareto.png",
        "cell_out/figures/fig_recheck_r2_kv_factorial.png",
        "theorem_audit_summary.json",
    ):
        assert (tmp_path / rel).is_file(), f"missing {rel}"
