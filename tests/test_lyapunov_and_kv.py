"""Tests for Risk-Safe Graceful KV Shedding and Theorem-1 safety barrier enforcement."""
from __future__ import annotations

from dynamic_parex.baselines import make_lyapunov_parex
from dynamic_parex.lyapunov import ShedCandidate, select_risk_safe_kv_shed
from dynamic_parex.simulator import EdgeGPUSimulator
from dynamic_parex.store_adapter import generate_synthetic_cell
from dynamic_parex.types import HardwareProfile
from dynamic_parex.workloads import build_bursty_wave_workload, estimate_full_capacity_rps


def test_risk_safe_kv_shedding_respects_safety_line():
    cands = [
        ShedCandidate(request_id=1, latest_valid_score=0.04, kv_tokens_held=2048, checkpoint_index=2),
        ShedCandidate(request_id=2, latest_valid_score=0.18, kv_tokens_held=4096, checkpoint_index=4),
        ShedCandidate(request_id=3, latest_valid_score=0.35, kv_tokens_held=4096, checkpoint_index=5),
    ]
    # Above safety line (L >= log s_min): lowest score <= b_shed=0.25 is chosen (req 1)
    pick_above = select_risk_safe_kv_shed(cands, controller_b=0.02, controller_above_safety=True, b_shed=0.25, b_max=0.5)
    assert pick_above is not None and pick_above.request_id == 1

    # Below safety line (L < log s_min, b=0.008): ALL candidates > 0.008 must be rejected to preserve Theorem 1!
    pick_below = select_risk_safe_kv_shed(cands, controller_b=0.008, controller_above_safety=False, b_shed=0.25, b_max=0.5)
    assert pick_below is None

    # Below safety line with one ultra-safe candidate <= controller_b: safe to shed!
    cands_safe = cands + [ShedCandidate(request_id=4, latest_valid_score=0.005, kv_tokens_held=1024, checkpoint_index=3)]
    pick_safe = select_risk_safe_kv_shed(cands_safe, controller_b=0.008, controller_above_safety=False, b_shed=0.25, b_max=0.5)
    assert pick_safe is not None and pick_safe.request_id == 4


def test_kv_shedding_in_tight_memory_simulation_preserves_theorem1():
    """Under tight edge KV memory, risk-safe KV shedding triggers and keeps Theorem 1 bound intact."""
    cell = generate_synthetic_cell(n_questions=160, domain="synthetic_kv", seed=55, mean_natural_tokens=3800.0)
    hw_tight = HardwareProfile(
        name="tight_kv_test",
        kv_capacity_tokens=16384,
        max_batch_size=16,
        slo_e2e_s=45.0,
    )
    views = [(q, cell.budgets[i % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
    cap = estimate_full_capacity_rps(cell.trajectories, views, hw_tight)
    workload = build_bursty_wave_workload(cell, base_capacity_rps=cap * 1.1, order_seed=0, max_requests=140)

    sim = EdgeGPUSimulator(cell.trajectories, hw_tight)
    pol_no_shed = make_lyapunov_parex(V=3.0, slo_e2e_s=45.0, enable_kv_shedding=False, name="NoShed")
    pol_shed = make_lyapunov_parex(V=3.0, slo_e2e_s=45.0, enable_kv_shedding=True, name="WithShed")

    res_no = sim.run(pol_no_shed, workload)
    res_yes = sim.run(pol_shed, workload)

    assert res_yes.theorem1_audit is not None
    assert res_yes.theorem1_audit["bound_satisfied"] is True
    assert res_yes.theorem1_audit["barrier_satisfied"] is True
    assert abs(res_yes.theorem1_audit["identity_residual"]) < 1e-11
    # Graceful shedding should not increase preemptions (and typically lowers them)
    assert res_yes.summary["total_preemptions"] <= res_no.summary["total_preemptions"]
