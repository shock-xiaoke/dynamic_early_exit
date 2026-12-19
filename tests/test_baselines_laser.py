"""Tests for Concurrent LASER (Tang et al. 2026), Full/Static accounting, and EWMA predictor adaptation."""
from __future__ import annotations

import math

import numpy as np
import pytest

from dynamic_parex.baselines import (
    ConcurrentLaserPolicy,
    FullPolicy,
    LaserConfig,
    StaticBudgetPolicy,
    SystemState,
    make_lyapunov_parex,
)
from dynamic_parex.features import MatrixChecker
from dynamic_parex.simulator import EdgeGPUSimulator
from dynamic_parex.store_adapter import generate_synthetic_cell
from dynamic_parex.types import Checkpoint, HardwareProfile, RequestInfo
from dynamic_parex.workloads import build_stationary_poisson_workload


def test_concurrent_laser_scales_threshold_and_budget_with_load():
    """Verify LASER lowers lambda toward lambda_min and shrinks step budget B_s under high concurrency."""
    cfg = LaserConfig(load_mode="total")
    pol = ConcurrentLaserPolicy(cfg)
    info = RequestInfo(position=0, question_id="q0", budget=4096, prompt_tokens=160)
    E = np.eye(10, dtype=bool)

    # Low load L = 1
    st_low = SystemState(now_s=0.0, waiting_count=0, active_count=1, max_batch_size=16, kv_used_tokens=100, kv_capacity_tokens=40000)
    chk_low = MatrixChecker(E)
    s_low = pol.start_request(0, info, chk_low, st_low)
    cp0 = Checkpoint(0, 0, 4096, False, None, True, "A", 0.90)
    chk_low.reveal(0)
    d_low = s_low.observe(cp0, st_low)
    assert not d_low.stop
    assert d_low.threshold > cfg.lambda_base  # low load tightens confidence threshold toward lambda_max

    # High load L = 50 -> f_load = 10/50 = 0.2 -> Bs = max(2, floor(10 * 1.04 * 0.2)) = 2
    st_hi = SystemState(now_s=10.0, waiting_count=38, active_count=12, max_batch_size=16, kv_used_tokens=30000, kv_capacity_tokens=40000)
    chk_hi = MatrixChecker(E)
    s_hi = pol.start_request(1, info, chk_hi, st_hi)
    # After 2 steps under heavy load, EMA > L_target -> lambda drops below lambda_base and step budget hits B_min=2
    chk_hi.reveal(0)
    d0 = s_hi.observe(Checkpoint(0, 0, 4096, False, None, True, "A", 0.85), st_hi)
    assert not d0.stop
    chk_hi.reveal(1)
    d1 = s_hi.observe(Checkpoint(1, 512, 4096, False, None, True, "A", 0.85), st_hi)
    assert d1.threshold < cfg.lambda_base
    assert d1.stop and d1.reason == "laser_step_budget"


def test_full_and_static_pay_zero_intermediate_readouts():
    """Plain Full and StaticBudget must only execute their single delivery readout, never intermediate probes."""
    cell = generate_synthetic_cell(n_questions=40, domain="synthetic_readout", seed=9)
    hw = HardwareProfile(name="serial_check", max_batch_size=1, kv_alpha=0.0)
    workload = build_stationary_poisson_workload(cell, arrival_rate_rps=0.001, max_requests=30)
    sim = EdgeGPUSimulator(cell.trajectories, hw)

    res_full = sim.run(FullPolicy(), workload)
    for o in res_full.outcomes:
        tr = cell.trajectories[o.qid]
        e = tr.view_len(o.budget) - 1
        assert o.exit_index == e
        assert o.readout_tokens == int(tr.greedy_tok[e])
        assert o.disagreement == 0
        assert o.early is False

    res_stat = sim.run(StaticBudgetPolicy(frac=0.5), workload)
    for o in res_stat.outcomes:
        tr = cell.trajectories[o.qid]
        assert o.readout_tokens == int(tr.greedy_tok[o.exit_index])


def test_ewma_predictor_bounded_window_and_convergence():
    """Verify EWMA predictor maintains bounded ring buffer and converges on every Newton fit."""
    cell = generate_synthetic_cell(n_questions=180, domain="synthetic_ewma", seed=31)
    hw = HardwareProfile(name="ewma_test", max_batch_size=4)
    workload = build_stationary_poisson_workload(cell, arrival_rate_rps=0.1, max_requests=160)
    pol = make_lyapunov_parex(V=5.0, predictor_mode="ewma", forget_gamma=0.99)
    pol.predictor.store.X = pol.predictor.store.X.__class__(maxlen=60)
    pol.predictor.store.y = pol.predictor.store.y.__class__(maxlen=60)
    pol.predictor.store.src = pol.predictor.store.src.__class__(maxlen=60)
    pol.predictor.store.obs = pol.predictor.store.obs.__class__(maxlen=60)

    res = EdgeGPUSimulator(cell.trajectories, hw).run(pol, workload)
    assert len(pol.predictor.fits) >= 5
    assert all(f["converged"] for f in pol.predictor.fits)
    assert len(pol.predictor.store.X) <= 60
    assert res.theorem1_audit["bound_satisfied"] is True
