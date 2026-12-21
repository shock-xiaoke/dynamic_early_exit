"""Rigorous mathematical tests for Theorems 1, 2, and 3."""
from __future__ import annotations

import math

import numpy as np
import pytest

from dynamic_parex.controller import (
    DecreasingStepDynamicController,
    DynamicLogThresholdController,
    calibrate_initial_threshold,
)
from dynamic_parex.lyapunov import LyapunovConfig, LyapunovQueueScheduler


def test_theorem1_exact_identity_and_concurrent_bound_adversarial():
    """Verify Theorem 1 under adversarial async completions (C_max=16) and wild time-varying s*_t."""
    rng = np.random.default_rng(12345)
    c_max = 16
    s_min, s_max, b_max = 0.01, 0.12, 0.50
    ctrl = DynamicLogThresholdController(s_min=s_min, s_max=s_max, s_scale=s_min, eta=0.05, b_max=b_max)

    # Simulate an adversarial asynchronous pool of up to c_max in-flight requests,
    # including straggler requests that remain in flight across 200+ completions!
    in_flight = []  # tuples of (b_disp, s_star_disp, remaining_ticks)
    n_total = 1500
    dispatched = 0
    completed = 0

    while completed < n_total:
        while dispatched < n_total and len(in_flight) < c_max:
            # Wildly varying s*_t (oscillating between s_min and s_max)
            s_t = s_max if ((dispatched // 40) % 2 == 1) else s_min
            # Heavy-tailed service time: 10% stragglers stay in flight for 250 steps!
            ticks = int(rng.integers(150, 260)) if rng.random() < 0.10 else int(rng.integers(1, 6))
            in_flight.append([ctrl.b, s_t, ticks])
            dispatched += 1

        # Advance ticks and complete ready requests (adversarially delivering worst-case q = b_disp!)
        next_pool = []
        for item in in_flight:
            item[2] -= 1
            if item[2] <= 0:
                b_disp, s_disp, _ = item
                # Worst-case adversary: always exits right at b_disp (or 0 half the time)
                q_real = min(b_disp, b_max) if rng.random() < 0.85 else 0.0
                ctrl.update(q=q_real, s_star_t=s_disp, active_concurrency=len(in_flight))
                completed += 1
            else:
                next_pool.append(item)
        in_flight = next_pool

    audit = ctrl.audit_theorem1(c_max=c_max)
    assert audit.n_updates == n_total
    assert abs(audit.identity_residual) < 1e-11
    assert audit.barrier_satisfied, f"min_L={audit.min_L} < barrier={audit.theoretical_L_lower_barrier}"
    assert audit.bound_satisfied, f"overshoot={audit.empirical_overshoot} > slack={audit.theoretical_slack}"


def test_theorem2_constant_eta_beats_decreasing_under_step_changes():
    """Verify Theorem 2: under non-stationary s*_t shifts, constant eta tracks much better than decreasing eta."""
    rng = np.random.default_rng(99)
    n = 2000
    c_const = DynamicLogThresholdController(s_min=0.01, s_max=0.10, s_scale=0.01, eta=0.05, b_max=0.5)
    c_dec = DecreasingStepDynamicController(
        s_min=0.01, s_max=0.10, s_scale=0.01, eta=0.05, b_max=0.5, gamma=0.85, n0=30.0
    )

    err_const, err_dec = [], []
    # Smooth monotone synthetic risk-vs-threshold curve E[q | b] = 0.4 * b^1.5
    for t in range(n):
        s_t = 0.08 if ((t // 250) % 2 == 1) else 0.012
        noise = rng.uniform(0.7, 1.3)
        q_c = min(c_const.b, 0.4 * (c_const.b ** 1.4) * noise)
        q_d = min(c_dec.b, 0.4 * (c_dec.b ** 1.4) * noise)
        c_const.update(q_c, s_t)
        c_dec.update(q_d, s_t)
        if t >= 1000:  # late-stream non-stationary regimes where decreasing eta has decayed
            err_const.append(q_c - s_t)
            err_dec.append(q_d - s_t)

    # Rolling-50 tracking MAE in second half of stream
    ker = np.ones(50) / 50.0
    mae_const = float(np.mean(np.abs(np.convolve(err_const, ker, mode="valid"))))
    mae_dec = float(np.mean(np.abs(np.convolve(err_dec, ker, mode="valid"))))
    assert abs(c_const.identity_residual()) < 1e-11
    assert abs(c_dec.identity_residual()) < 1e-11
    assert mae_const < mae_dec * 0.7, f"expected constant eta ({mae_const:.4f}) to track better than dec ({mae_dec:.4f})"


def test_theorem3_lyapunov_monotonicity_in_queue_kv_and_V():
    """Verify outer Lyapunov scheduler responds monotonically to Q, M, and penalty weight V."""
    # Higher V -> lower or equal s*_t under identical pressure
    s_vals = []
    for V in (0.5, 2.0, 5.0, 20.0, 100.0):
        sched = LyapunovQueueScheduler(LyapunovConfig(V=V, s_min=0.01, s_max=0.10, max_log_step=None))
        snap = sched.compute_s_star(
            waiting_count=12, active_count=8, max_batch_size=16, kv_utilization=0.88, estimated_backlog_s=60.0
        )
        s_vals.append(snap.s_star)
    assert all(s_vals[i] >= s_vals[i + 1] - 1e-12 for i in range(len(s_vals) - 1))
    assert s_vals[0] > s_vals[-1]

    # Surge -> Recovery returns s*_t cleanly to s_min
    sched = LyapunovQueueScheduler(LyapunovConfig(V=5.0, s_min=0.01, s_max=0.10, max_log_step=None))
    low = sched.compute_s_star(0, 1, 16, 0.2, estimated_backlog_s=2.0)
    assert low.s_star == pytest.approx(0.01)
    high = sched.compute_s_star(20, 16, 16, 0.95, estimated_backlog_s=120.0)
    assert high.s_star > 0.05
    back = sched.compute_s_star(0, 1, 16, 0.15, estimated_backlog_s=1.0)
    assert back.s_star == pytest.approx(0.01)


def test_lemma1_self_calibrated_b0_monotonicity_and_bounds():
    """Verify Lemma 1: q_i(b) is monotone, Q_cons(b) yields s_min <= b0_cal <= min(b_max, b_cap, (m+1)*s_min),
    and Theorem 1 telescoping + finite-stream bound remain exact after set_initial_threshold."""
    rng = np.random.default_rng(123)
    trajs = [rng.uniform(0.005, 0.45, size=int(rng.integers(2, 10))).tolist() for _ in range(15)]

    # Verify monotonicity of q_i(b) across every trajectory
    grid = np.linspace(0.001, 0.5, 100)
    for tr in trajs:
        arr = np.asarray(tr, dtype=float)
        q_vals = [float(arr[np.flatnonzero(arr <= b)[0]]) if np.any(arr <= b) else 0.0 for b in grid]
        assert all(q_vals[k] <= q_vals[k + 1] + 1e-15 for k in range(len(q_vals) - 1))

    # Laplace-smoothed finite-sample upper bound when all scores are high (zero hits)
    high_trajs = [[0.9, 0.85, 0.8] for _ in range(10)]
    b0_hi = calibrate_initial_threshold(high_trajs, s_target=0.01, s_min=0.01, b_max=0.5, b_cap=0.25)
    assert b0_hi == pytest.approx(0.11, rel=1e-6)  # bounded strictly by (m + 1) * s_target = 11 * 0.01

    # Realistic calibration lands strictly between s_min and upper bound and satisfies Q_cons(b0) <= s_target
    b0_cal = calibrate_initial_threshold(trajs, s_target=0.01, s_min=0.01, b_max=0.5, b_cap=0.25)
    assert 0.01 <= b0_cal <= min(0.25, 16 * 0.01)
    tot = b0_cal + sum(float(np.asarray(t)[np.flatnonzero(np.asarray(t) <= b0_cal)[0]]) for t in trajs if np.any(np.asarray(t) <= b0_cal))
    assert tot / (len(trajs) + 1) <= 0.01 + 1e-9

    # Controller accepts set_initial_threshold only before updates, and preserves Theorem 1 exactly
    ctrl = DynamicLogThresholdController(s_min=0.01, s_max=0.10, s_scale=0.05, eta=0.05, b_max=0.5)
    ctrl.set_initial_threshold(b0_cal)
    assert ctrl.b == pytest.approx(b0_cal)
    for t in range(150):
        s_t = 0.01 if t % 30 < 15 else 0.08
        q_t = min(ctrl.b, float(rng.uniform(0.0, ctrl.b))) if rng.random() < 0.4 else 0.0
        ctrl.update(q=q_t, s_star_t=s_t, active_concurrency=8)
    aud = ctrl.audit_theorem1(c_max=8)
    assert aud.bound_satisfied is True
    assert aud.barrier_satisfied is True
    assert abs(aud.identity_residual) < 1e-12
    with pytest.raises(RuntimeError):
        ctrl.set_initial_threshold(0.05)
