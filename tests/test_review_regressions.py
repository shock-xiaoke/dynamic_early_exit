"""Regressions for independently reviewed configuration, accounting and comparisons."""
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from dynamic_parex.baselines import DeerPolicy, FullPolicy
from dynamic_parex.conparex import make_conparex
from dynamic_parex.conparex_suite import _interp_frontier, run_c5_gain_and_theorems, write_conparex_audit
from dynamic_parex.live.vllm_runner import LiveConcurrentHarness
from dynamic_parex.simulator import EdgeGPUSimulator, summarize_outcomes
from dynamic_parex.store_adapter import generate_synthetic_cell
from dynamic_parex.types import HardwareProfile, WorkloadEvent


def test_custom_bmax_reaches_the_actual_controller():
    policy = make_conparex(b_max=0.2)
    assert policy.cfg.b_max == policy.ctrl.b_max == 0.2
    for _ in range(100):
        policy.ctrl.update(q=0.0, s_star_t=0.1)
    assert policy.ctrl.b == pytest.approx(0.2)
    assert policy.ctrl.L_max == pytest.approx(math.log(0.2))
    with pytest.raises(ValueError):
        make_conparex(s_scale=0.0)


def test_matched_comparison_does_not_extrapolate_or_choose_a_slower_duplicate():
    sweep = pd.DataFrame({"disagreement_rate": [0.01, 0.01, 0.03], "e2e_p95_s": [30., 20., 10.], "policy": ["a", "b", "c"]})
    value, inside = _interp_frontier(sweep, "disagreement_rate", "e2e_p95_s", 0.05)
    assert not inside and math.isnan(value)
    value, inside = _interp_frontier(sweep, "disagreement_rate", "e2e_p95_s", 0.02)
    assert inside and value == pytest.approx(15.0)


def test_a_single_request_cannot_silently_exceed_the_kv_pool():
    cell = generate_synthetic_cell(n_questions=1, seed=1)
    qid = cell.test_qids[0]
    sim = EdgeGPUSimulator(cell.trajectories, HardwareProfile(kv_capacity_tokens=64))
    with pytest.raises(ValueError, match="exceeding pool"):
        sim.run(FullPolicy(), [WorkloadEvent(0, 0., qid, cell.budgets[0])])


def test_decode_progress_and_partial_readout_are_separate_from_kv_rebuild():
    tr = SimpleNamespace(n=np.array([0, 100]), greedy_s=np.array([0., 2.]), greedy_tok=np.array([0, 20]))
    job = SimpleNamespace(traj=tr, last_eval_idx=0, next_ckpt_idx=1, seg_total_work_s=12., rem_work_s=1., segment_has_readout=True, rem_recompute_s=100.)
    sim = EdgeGPUSimulator({}, HardwareProfile())
    assert sim._generated_tokens_so_far(job) == 100
    assert sim._partial_readout_tokens(job) == 10
    job.rem_recompute_s = 0.0
    assert sim._generated_tokens_so_far(job) == 100


def test_repeated_preemption_keeps_generated_progress_monotone():
    class TrackingSim(EdgeGPUSimulator):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.progress = {}

        def _generated_tokens_so_far(self, job):
            value = super()._generated_tokens_so_far(job)
            previous = self.progress.get(job.event.arrival_idx, 0)
            assert value >= previous
            self.progress[job.event.arrival_idx] = value
            return value

    cell = generate_synthetic_cell(n_questions=30, seed=31, mean_natural_tokens=6500.)
    hw = HardwareProfile(kv_capacity_tokens=12000, max_batch_size=4, prefill_tok_per_s=30.)
    workload = [WorkloadEvent(i, 0., q, 8192) for i, q in enumerate(cell.test_qids)]
    result = TrackingSim(cell.trajectories, hw).run(DeerPolicy(1.0), workload)
    assert result.summary["total_preemptions"] > 1
    assert result.summary["gpu_conservation_err_s"] < 1e-9
    assert result.summary["timing_conservation_err_s"] < 1e-9


def test_oscillation_uses_feedback_updates_not_old_dispatch_snapshots():
    cell = generate_synthetic_cell(n_questions=90, seed=43)
    hw = HardwareProfile()
    workload = [WorkloadEvent(i, float(i), q, 4096) for i, q in enumerate(cell.test_qids)]
    result = EdgeGPUSimulator(cell.trajectories, hw).run(make_conparex(), workload)
    expected = result.summary["mean_abs_dlog_b"]
    assert math.isfinite(expected)
    for i, row in enumerate(result.outcomes):
        row.b_dispatch = 0.0001 if i % 2 else 0.49
    changed = summarize_outcomes(result.outcomes, hw, result.summary["total_gpu_busy_s"])
    assert changed["mean_abs_dlog_b"] == pytest.approx(expected)


def test_metrics_http_is_not_called_under_the_policy_lock():
    def forbidden_call():
        pytest.fail("HTTP called under the policy lock")
    harness = LiveConcurrentHarness(SimpleNamespace(metrics=forbidden_call), FullPolicy())
    harness._waiting_count = 3
    harness._active_sessions = {0: None, 1: None}
    harness._metrics_cache.update(running=2, waiting=2)
    with harness._lock:
        state, _ = harness._sys_state(0.)
    assert state.kv_utilization == 0.0
    assert state.waiting_count == 3 and state.active_count == 2


def test_concurrency_sweep_holds_arrivals_and_mapping_fixed(tmp_path, monkeypatch):
    import dynamic_parex.conparex_suite as suite
    captures = {}

    class CapturingSim(EdgeGPUSimulator):
        def run(self, policy, workload):
            if self.hw.name.endswith(("_c1", "_c4")):
                captures.setdefault(self.hw.max_batch_size, []).append(tuple(e.arrival_s for e in workload))
                assert policy.scheduler.cfg.wait_high == 16.0
            return super().run(policy, workload)

    monkeypatch.setattr(suite, "EdgeGPUSimulator", CapturingSim)
    cell = generate_synthetic_cell(n_questions=60, seed=51)
    run_c5_gain_and_theorems(cell, HardwareProfile(), tmp_path, gain_grid=(1.,), concurrency_grid=(1, 4), order_seeds=(0,), rotations=(0,), max_requests=60)
    assert captures[1][0] == captures[4][0]


def test_empty_or_nonfinite_resource_audits_fail(tmp_path):
    with pytest.raises(ValueError, match="No ConPAREX"):
        write_conparex_audit(tmp_path, [], [])
    frame = pd.DataFrame({"gpu_conservation_err_s": [np.nan], "timing_conservation_err_s": [0.], "total_gpu_busy_s": [1.], "e2e_p99_s": [1.]})
    with pytest.raises(ValueError, match="non-finite"):
        write_conparex_audit(tmp_path, [], [frame])
