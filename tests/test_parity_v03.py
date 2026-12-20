"""Verify bit-exact parity between Static-PAREX in dynamic_parex and cs-paper-v0.3 (apee_paper_v03_dev)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from dynamic_parex.baselines import make_static_parex
from dynamic_parex.simulator import EdgeGPUSimulator
from dynamic_parex.store_adapter import generate_synthetic_cell
from dynamic_parex.types import HardwareProfile, WorkloadEvent


def _try_import_apee():
    v03_src = Path(os.environ.get("APEE_V03_SRC", r"E:\Projects\Early_exit\apee_paper_v03_dev\src"))
    if not v03_src.is_dir():
        return None
    if str(v03_src) not in sys.path:
        sys.path.insert(0, str(v03_src))
    try:
        from apee.evaluator import Evaluator
        from apee.policy import ColdStartPolicy, PolicyConfig
        from apee.replay import ReplayAdapter, run_stream
        from apee.traces import GoldSet, TraceSet, Trajectory as ApeeTraj
        return dict(
            Evaluator=Evaluator,
            ColdStartPolicy=ColdStartPolicy,
            PolicyConfig=PolicyConfig,
            ReplayAdapter=ReplayAdapter,
            run_stream=run_stream,
            GoldSet=GoldSet,
            TraceSet=TraceSet,
            ApeeTraj=ApeeTraj,
        )
    except Exception:
        return None


def test_serial_parity_with_cs_paper_v03():
    """In serial serving (no concurrency overlap, kv_alpha=0), Static-PAREX(freeze200) must match apee v0.3."""
    apee = _try_import_apee()
    if apee is None:
        pytest.skip("apee_paper_v03_dev checkout not available on this host")

    cell = generate_synthetic_cell(n_questions=240, domain="synthetic_parity", seed=7)
    stream = [(q, cell.budgets[i % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]

    # Build apee TraceSet & GoldSet from the exact same trajectories
    apee_trajs = {}
    gold_labels = {}
    for q, tr in cell.trajectories.items():
        apee_trajs[q] = apee["ApeeTraj"](
            qid=tr.qid,
            block=tr.block,
            level=tr.level,
            prompt_tokens=tr.prompt_tokens,
            prefill_s=tr.prefill_s,
            n=tr.n.copy(),
            thinking=tr.thinking.copy(),
            valid=tr.valid.copy(),
            C=tr.C.copy(),
            answers=list(tr.answers),
            greedy_s=tr.greedy_s.copy(),
            greedy_tok=tr.greedy_tok.copy(),
            keep_s=tr.keep_s.copy(),
            reasoning_s=tr.reasoning_s.copy(),
            E=tr.E.copy(),
        )
        gmap = {}
        for ans, g in zip(tr.answers, tr.gold_correct):
            if ans is not None:
                gmap[ans] = int(g)
        gold_labels[q] = gmap

    T = apee["TraceSet"].from_trajectories(apee_trajs)
    G = apee["GoldSet"].from_labels(gold_labels)
    ev = apee["Evaluator"](T, G)
    ad = apee["ReplayAdapter"](T, measure_cpu=False)
    apee_pol = apee["ColdStartPolicy"](apee["PolicyConfig"](s_star=0.02, freeze_after=200))
    apee_rows, _ = apee["run_stream"](apee_pol, stream, ad, ev)

    # Run dynamic_parex in strictly serial mode (arrival spacing 10,000s so active batch == 1 always)
    hw_serial = HardwareProfile(
        name="serial_exact",
        max_batch_size=1,
        kv_capacity_tokens=500000,
        base_decode_scale=1.0,
        batch_alpha=0.0,
        kv_alpha=0.0,
    )
    workload = [
        WorkloadEvent(arrival_idx=i, arrival_s=float(i * 10000.0), qid=q, budget=B, domain=cell.dataset)
        for i, (q, B) in enumerate(stream)
    ]
    dp_pol = make_static_parex(s_star=0.02, mode="freeze", freeze_after=200, eta=0.05, b_max=0.5)
    sim = EdgeGPUSimulator(cell.trajectories, hw_serial)
    res = sim.run(dp_pol, workload)

    assert len(res.outcomes) == len(apee_rows)
    for r_apee, r_dp in zip(apee_rows, res.outcomes):
        assert r_dp.exit_index == int(r_apee["j"])
        assert r_dp.disagreement == int(r_apee["dis"])
        assert r_dp.gold_correct == int(r_apee["y"])
        assert r_dp.b_dispatch == pytest.approx(float(r_apee["pol_b"]), rel=1e-11, abs=1e-12)
        assert r_dp.q_feedback == pytest.approx(float(r_apee["pol_c"]), rel=1e-11, abs=1e-12)

    assert np.allclose(dp_pol.predictor.model.theta, apee_pol.model.theta, atol=1e-10)
    assert np.allclose(dp_pol.predictor.kappa, apee_pol.kappa, atol=1e-12)
    assert np.allclose(dp_pol.predictor.mu, apee_pol.mu, atol=1e-12)
    assert np.allclose(dp_pol.predictor.sd, apee_pol.sd, atol=1e-12)
    assert dp_pol.predictor.frozen == apee_pol.frozen == True
    assert dp_pol.ctrl.b == pytest.approx(apee_pol.ctrl.b, rel=1e-11, abs=1e-12)


def test_real_ondisk_traces_v1_loader_and_parity():
    """Verify read-only SHA-256 loading of real on-disk traces_v1 store and exact parity with apee v0.3."""
    apee = _try_import_apee()
    store_dir = Path(os.environ.get("APEE_TRACE_STORE", r"E:\Projects\Early_exit\apee_paper_v03_dev\data\traces_v1"))
    if apee is None or not (store_dir / "manifest.json").is_file():
        pytest.skip("local traces_v1 store or apee_paper_v03_dev not available")

    from dynamic_parex.baselines import make_lyapunov_parex
    from dynamic_parex.store_adapter import load_standalone_store
    from dynamic_parex.workloads import build_bursty_wave_workload, estimate_full_capacity_rps

    cell = load_standalone_store(store_dir, grid_every=512, blocks=(0,), verify_hashes=True, dataset="dev_traces_v1")
    assert len(cell.test_qids) >= 200
    qids = sorted(cell.test_qids)[:220]
    stream = [(q, cell.budgets[i % len(cell.budgets)]) for i, q in enumerate(qids)]

    T = apee["TraceSet"](store_dir, [0])
    G = apee["GoldSet"](store_dir, [0])
    ev = apee["Evaluator"](T, G)
    ad = apee["ReplayAdapter"](T, measure_cpu=False)
    apee_pol = apee["ColdStartPolicy"](apee["PolicyConfig"](s_star=0.02, freeze_after=200))
    apee_rows, _ = apee["run_stream"](apee_pol, stream, ad, ev)

    hw_serial = HardwareProfile(
        name="serial_real_parity",
        max_batch_size=1,
        kv_capacity_tokens=500000,
        base_decode_scale=1.0,
        batch_alpha=0.0,
        kv_alpha=0.0,
    )
    workload = [
        WorkloadEvent(arrival_idx=i, arrival_s=float(i * 10000.0), qid=q, budget=B, domain=cell.dataset)
        for i, (q, B) in enumerate(stream)
    ]
    dp_pol = make_static_parex(s_star=0.02, mode="freeze", freeze_after=200, eta=0.05, b_max=0.5)
    res = EdgeGPUSimulator(cell.trajectories, hw_serial).run(dp_pol, workload)

    for r_apee, r_dp in zip(apee_rows, res.outcomes):
        assert r_dp.exit_index == int(r_apee["j"])
        assert r_dp.disagreement == int(r_apee["dis"])
        assert r_dp.gold_correct == int(r_apee["y"])
        assert r_dp.b_dispatch == pytest.approx(float(r_apee["pol_b"]), rel=1e-11, abs=1e-12)
        assert r_dp.q_feedback == pytest.approx(float(r_apee["pol_c"]), rel=1e-11, abs=1e-12)

    assert np.allclose(dp_pol.predictor.model.theta, apee_pol.model.theta, atol=1e-10)

    # Also verify Lyapunov-PAREX concurrent bursty simulation on these real trajectories obeys Theorem 1
    hw_edge = HardwareProfile(name="rtx4090_test", kv_capacity_tokens=46080, max_batch_size=16)
    cap = estimate_full_capacity_rps(cell.trajectories, stream, hw_edge)
    burst = build_bursty_wave_workload(cell, base_capacity_rps=cap, max_requests=220)
    lyap_pol = make_lyapunov_parex(V=5.0, slo_e2e_s=45.0)
    lyap_res = EdgeGPUSimulator(cell.trajectories, hw_edge).run(lyap_pol, burst)
    assert lyap_res.theorem1_audit["bound_satisfied"] is True
    assert lyap_res.theorem1_audit["barrier_satisfied"] is True
    assert abs(lyap_res.theorem1_audit["identity_residual"]) < 1e-11
