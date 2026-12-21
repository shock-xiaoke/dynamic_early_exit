"""Unit tests for ConPAREX v2 upgrades: live threshold, Pollaczek-Khinchine footprint weighting,
risk-density KV reclamation, and projected-OOM shedding.
"""
from __future__ import annotations

import numpy as np

from dynamic_parex.conparex import make_conparex
from dynamic_parex.lyapunov import ShedCandidate, select_risk_safe_kv_shed
from dynamic_parex.simulator import EdgeGPUSimulator
from dynamic_parex.store_adapter import generate_synthetic_cell
from dynamic_parex.types import HardwareProfile
from dynamic_parex.workloads import build_bursty_wave_workload, build_mmbp_workload, estimate_full_capacity_rps


def test_risk_density_kv_shedding_prefers_large_kv_monster_and_obeys_safety_line():
    cands = [
        ShedCandidate(request_id=1, latest_valid_score=0.050, kv_tokens_held=512, checkpoint_index=1),
        ShedCandidate(request_id=2, latest_valid_score=0.055, kv_tokens_held=10240, checkpoint_index=20),
        ShedCandidate(request_id=3, latest_valid_score=0.350, kv_tokens_held=12288, checkpoint_index=24),
    ]
    # Legacy min_risk picks tiny req 1 (0.050 < 0.055)
    pick_legacy = select_risk_safe_kv_shed(
        cands, controller_b=0.02, controller_above_safety=True, b_shed=0.25, b_max=0.5, criterion="min_risk"
    )
    assert pick_legacy is not None and pick_legacy.request_id == 1

    # v2 risk_density picks 10k-token monster req 2 (0.055/10240 << 0.050/512) while rejecting req 3 (> b_shed)
    pick_rd = select_risk_safe_kv_shed(
        cands, controller_b=0.02, controller_above_safety=True, b_shed=0.25, b_max=0.5, criterion="risk_density"
    )
    assert pick_rd is not None and pick_rd.request_id == 2

    # Below safety line (L < log s_min): MUST still enforce p <= controller_b strictly!
    pick_below = select_risk_safe_kv_shed(
        cands, controller_b=0.008, controller_above_safety=False, b_shed=0.25, b_max=0.5, criterion="risk_density"
    )
    assert pick_below is None

    cands_safe = cands + [
        ShedCandidate(request_id=4, latest_valid_score=0.006, kv_tokens_held=2048, checkpoint_index=4),
        ShedCandidate(request_id=5, latest_valid_score=0.007, kv_tokens_held=8192, checkpoint_index=16),
    ]
    pick_safe = select_risk_safe_kv_shed(
        cands_safe, controller_b=0.008, controller_above_safety=False, b_shed=0.25, b_max=0.5, criterion="risk_density"
    )
    assert pick_safe is not None and pick_safe.request_id == 5


def test_conparex_v2_preserves_exact_theorem1_and_conservation():
    """Verify live threshold + Pollaczek-Khinchine footprint weighting + risk-density projected-OOM shedding
    strictly satisfy Theorem 1 (bound, barrier, identity residual) and resource conservation."""
    cell = generate_synthetic_cell(n_questions=150, domain="synthetic_v2", seed=77, mean_natural_tokens=3600.0)
    hw_tight = HardwareProfile(name="v2_tight_kv", kv_capacity_tokens=16384, max_batch_size=16, slo_e2e_s=45.0)
    views = [(q, cell.budgets[i % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
    cap = estimate_full_capacity_rps(cell.trajectories, views, hw_tight)

    wl_bursty = build_bursty_wave_workload(cell, base_capacity_rps=cap * 1.25, order_seed=0, max_requests=140)
    wl_mmbp = build_mmbp_workload(cell, base_capacity_rps=cap * 1.25, order_seed=1, max_requests=140)

    configs = [
        dict(name="v2a_live", live_threshold=True),
        dict(name="v2b_rdens", live_threshold=True, shed_criterion="risk_density", shed_on_projected_oom=True),
        dict(
            name="v2d_pk_std",
            live_threshold=True,
            tail_alpha_pk=1.5,
            tail_alpha_cong=3.0,
            shed_criterion="risk_density",
            shed_on_projected_oom=True,
        ),
        dict(
            name="v2e_pk_strong",
            live_threshold=True,
            tail_alpha_pk=3.0,
            tail_alpha_cong=5.0,
            shed_criterion="risk_density",
            shed_on_projected_oom=True,
            b_shed=0.35,
        ),
    ]

    sim = EdgeGPUSimulator(cell.trajectories, hw_tight, measure_policy_cpu=True)
    for wl in (wl_bursty, wl_mmbp):
        for kw in configs:
            pol = make_conparex(**kw)
            res = sim.run(pol, wl)
            assert res.theorem1_audit is not None
            assert res.theorem1_audit["bound_satisfied"] is True, f"Bound failed for {kw['name']}: {res.theorem1_audit}"
            assert res.theorem1_audit["barrier_satisfied"] is True, f"Barrier failed for {kw['name']}: {res.theorem1_audit}"
            assert abs(res.theorem1_audit["identity_residual"]) < 1e-11
            assert res.summary["gpu_conservation_err_s"] < 1e-9
            assert res.summary["timing_conservation_err_s"] < 1e-9
            assert np.isfinite(res.summary["e2e_p95_s"])
            assert pol.b0_calibrated is not None
