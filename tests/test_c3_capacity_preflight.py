"""Regression for a real 16K reasoning cap plus prompt/readout exceeding a 16K KV pool."""
import json

import numpy as np
import pytest

from dynamic_parex.conparex_suite import plan_c3_kv_capacities, run_c3_kv_factorial
from dynamic_parex.store_adapter import CellDataset
from dynamic_parex.types import HardwareProfile, Trajectory


def _cell():
    n = np.arange(0, 16385, 512)
    length = len(n)
    thinking = np.ones(length, dtype=bool)
    thinking[-1] = False
    tr = Trajectory(
        qid="math/long", block=1, level=1, prompt_tokens=80, prefill_s=0.01,
        n=n, thinking=thinking, valid=np.ones(length, dtype=bool), C=np.full(length, 0.1),
        answers=["42"] * length, greedy_s=np.full(length, 0.001), greedy_tok=np.full(length, 16),
        keep_s=np.zeros(length), reasoning_s=n * 0.0001, E=np.ones((length, length), dtype=bool),
        gold_correct=np.ones(length, dtype=int),
    )
    return CellDataset("long_math", "r1", "math500_clean", (16384,), 512, [], [tr.qid], {tr.qid: tr})


def test_c3_records_infeasible_pool_and_keeps_the_full_request(tmp_path):
    cell = _cell()
    plan = plan_c3_kv_capacities(cell, HardwareProfile(), (16384, 24576), (0,))
    assert plan["minimum_safe_kv_tokens"] == 16480
    assert plan["skipped_capacities"] == [16384]
    assert plan["feasible_capacities"] == [24576]
    frame, _, _ = run_c3_kv_factorial(cell, HardwareProfile(), tmp_path, kv_capacities=(16384, 24576), order_seeds=(0,))
    assert set(frame.kv_capacity_tokens) == {24576}
    assert set(frame.n_requests) == {1.0}
    assert len(frame) == 9
    assert cell.budgets == (16384,) and cell.trajectories["math/long"].n[-1] == 16384
    saved = json.loads((tmp_path / "c3_capacity_plan.json").read_text())
    assert saved["skipped_capacities"] == [16384]


def test_c3_no_feasible_pool_fails_before_any_simulation(tmp_path, monkeypatch):
    import dynamic_parex.conparex_suite as suite
    def forbidden(*args, **kwargs):
        pytest.fail("Simulation started before checking single-request feasibility")
    monkeypatch.setattr(suite.EdgeGPUSimulator, "run", forbidden)
    with pytest.raises(ValueError, match="minimum 16480"):
        run_c3_kv_factorial(_cell(), HardwareProfile(), tmp_path, kv_capacities=(16384,), order_seeds=(0,))
    assert (tmp_path / "c3_capacity_plan.json").is_file()


def test_preflight_uses_assigned_budget_not_unrequested_larger_cap():
    cell = _cell()
    cell.budgets = (8192,)
    plan = plan_c3_kv_capacities(cell, HardwareProfile(), (16384,), (0,))
    assert plan["minimum_safe_kv_tokens"] == 8288
    assert plan["feasible_capacities"] == [16384]
