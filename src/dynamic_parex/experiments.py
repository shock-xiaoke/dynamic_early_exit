"""Reproducible Phase-0 experiment runners (E1-E6) and automated Theorem 1/2/3 invariant auditor."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import platform
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import BASE_POLICY_VERSION, SCHEMA_VERSION, __version__
from .baselines import (
    ConcurrentLaserPolicy,
    DeerPolicy,
    FullPolicy,
    LaserConfig,
    LyapunovParexPolicy,
    ServingPolicy,
    StaticBudgetPolicy,
    make_lyapunov_parex,
    make_static_parex,
)
from .simulator import EdgeGPUSimulator, SimulationResult
from .store_adapter import CellDataset, generate_synthetic_cell
from .types import HardwareProfile, Trajectory, WorkloadEvent
from .workloads import (
    build_bursty_wave_workload,
    build_cross_domain_shift_workload,
    build_mmbp_workload,
    build_stationary_poisson_workload,
    estimate_full_capacity_rps,
)


def load_hardware_profile(path: Path | str) -> HardwareProfile:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    fields = {f.name for f in dataclasses.fields(HardwareProfile)}
    return HardwareProfile(**{k: v for k, v in raw.items() if k in fields})


def calibrate_slo_for_cell(
    cell: CellDataset,
    hw: HardwareProfile,
    slo_multiplier: float = 2.2,
    min_slo_s: float = 10.0,
) -> float:
    """Compute a physically grounded per-cell E2E latency SLO = slo_multiplier * P75(serial Full)."""
    serial_s = []
    for q in cell.test_qids[: min(len(cell.test_qids), 400)]:
        tr = cell.trajectories[q]
        for B in cell.budgets:
            e = tr.view_len(B) - 1
            s = float(tr.prefill_s + tr.reasoning_s[e] + tr.greedy_s[e])
            if s <= 0.0:
                s = float(tr.n[e] + tr.greedy_tok[e]) * hw.default_tpot_s + float(tr.prefill_s)
            serial_s.append(s)
    if not serial_s:
        return hw.slo_e2e_s
    return float(max(min_slo_s, slo_multiplier * float(np.quantile(serial_s, 0.75))))


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def _outcomes_to_df(res: SimulationResult, extra: Optional[dict] = None) -> pd.DataFrame:
    rows = [dataclasses.asdict(o) for o in res.outcomes]
    df = pd.DataFrame(rows)
    df.insert(0, "policy", res.policy_name)
    df.insert(1, "hardware", res.hardware_name)
    if extra:
        for k, v in extra.items():
            df[k] = v
    return df


def _trace_to_df(res: SimulationResult, extra: Optional[dict] = None) -> pd.DataFrame:
    rows = [dataclasses.asdict(tp) for tp in res.trace]
    df = pd.DataFrame(rows)
    df.insert(0, "policy", res.policy_name)
    df.insert(1, "hardware", res.hardware_name)
    if extra:
        for k, v in extra.items():
            df[k] = v
    return df


def _audit_entry(exp_id: str, label: str, res: SimulationResult) -> Optional[dict]:
    if res.theorem1_audit is None:
        return None
    row = dict(
        experiment=exp_id,
        label=label,
        policy=res.policy_name,
        hardware=res.hardware_name,
        gpu_conservation_err_s=float(res.summary.get("gpu_conservation_err_s", 0.0)),
        timing_conservation_err_s=float(res.summary.get("timing_conservation_err_s", 0.0)),
    )
    row.update(res.theorem1_audit)
    return row


def _default_policy_suite(slo_s: float, V: float = 5.0) -> List[Callable[[], ServingPolicy]]:
    return [
        lambda: FullPolicy(),
        lambda: StaticBudgetPolicy(frac=0.5),
        lambda: DeerPolicy(lam=0.95),
        lambda: ConcurrentLaserPolicy(LaserConfig(load_mode="total"), name="LASER"),
        lambda: make_static_parex(s_star=0.02, mode="freeze", freeze_after=200, name="Static-PAREX(s*=0.02)"),
        lambda: make_static_parex(s_star=0.08, mode="freeze", freeze_after=200, name="Static-PAREX(s*=0.08)"),
        lambda: make_lyapunov_parex(V=V, slo_e2e_s=slo_s, name=f"Lyapunov-PAREX(V={V:g})"),
    ]


# ==============================================================================
# E1: Capacity Region & Stationary Load Sweep
# ==============================================================================
def run_e1_capacity_sweep(
    cell: CellDataset,
    hw: HardwareProfile,
    out_dir: Path,
    load_multipliers: Sequence[float] = (0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5),
    order_seeds: Sequence[int] = (0, 1, 2),
    rotation: int = 0,
    max_requests: Optional[int] = None,
    slo_e2e_s: Optional[float] = None,
    V: float = 5.0,
) -> Tuple[pd.DataFrame, List[dict]]:
    """E1: Sweep arrival rate rho = lambda / lambda_max_full to measure expanded capacity region."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slo_s = float(slo_e2e_s if slo_e2e_s is not None else calibrate_slo_for_cell(cell, hw))
    hw_run = dataclasses.replace(hw, slo_e2e_s=slo_s)

    base_views = [(q, cell.budgets[(i + rotation) % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
    cap_rps = estimate_full_capacity_rps(cell.trajectories, base_views, hw_run)
    sim = EdgeGPUSimulator(cell.trajectories, hw_run, measure_policy_cpu=False, trace_stride=10)

    summary_rows: List[dict] = []
    audits: List[dict] = []
    policy_makers = _default_policy_suite(slo_s=slo_s, V=V)

    for rho in load_multipliers:
        rate_rps = cap_rps * float(rho)
        for seed in order_seeds:
            workload = build_stationary_poisson_workload(
                cell=cell,
                arrival_rate_rps=rate_rps,
                order_seed=seed,
                rotation=rotation,
                arrival_seed=1000 + seed * 31 + int(round(rho * 100)),
                max_requests=max_requests,
                regime_label=f"rho_{rho:g}",
            )
            for mk in policy_makers:
                pol = mk()
                res = sim.run(pol, workload)
                row = dict(
                    experiment="E1",
                    cell=cell.cell_name,
                    model=cell.model,
                    dataset=cell.dataset,
                    hardware=hw_run.name,
                    policy=res.policy_name,
                    load_mult=float(rho),
                    arrival_rate_rps=float(rate_rps),
                    full_cap_rps=float(cap_rps),
                    order_seed=int(seed),
                    rotation=int(rotation),
                )
                row.update(res.summary)
                summary_rows.append(row)
                aud = _audit_entry("E1", f"{cell.cell_name}_rho{rho:g}_s{seed}", res)
                if aud is not None:
                    audits.append(aud)

    df = pd.DataFrame(summary_rows)
    df.to_csv(out_dir / "e1_capacity_sweep.csv", index=False)
    _write_json(out_dir / "e1_meta.json", dict(cell=cell.cell_name, full_cap_rps=cap_rps, slo_e2e_s=slo_s, n_rows=len(df)))
    return df, audits


# ==============================================================================
# E2: Non-Stationary Bursty Wave & MMBP Surge Dynamics
# ==============================================================================
def run_e2_bursty_dynamics(
    cell: CellDataset,
    hw: HardwareProfile,
    out_dir: Path,
    order_seeds: Sequence[int] = (0, 1, 2),
    rotation: int = 0,
    max_requests: Optional[int] = None,
    slo_e2e_s: Optional[float] = None,
    V: float = 5.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[dict]]:
    """E2: Bursty surge-and-recovery wave + MMBP trace; saves full time-series traces for plotting."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slo_s = float(slo_e2e_s if slo_e2e_s is not None else calibrate_slo_for_cell(cell, hw))
    hw_run = dataclasses.replace(hw, slo_e2e_s=slo_s)

    base_views = [(q, cell.budgets[(i + rotation) % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
    cap_rps = estimate_full_capacity_rps(cell.trajectories, base_views, hw_run)
    sim = EdgeGPUSimulator(cell.trajectories, hw_run, measure_policy_cpu=True, trace_stride=1)

    policy_makers: List[Callable[[], ServingPolicy]] = [
        lambda: FullPolicy(),
        lambda: DeerPolicy(lam=0.95),
        lambda: ConcurrentLaserPolicy(LaserConfig(load_mode="total"), name="LASER"),
        lambda: make_static_parex(s_star=0.02, mode="freeze", freeze_after=200, name="Static-PAREX(s*=0.02)"),
        lambda: make_lyapunov_parex(V=V, slo_e2e_s=slo_s, name=f"Lyapunov-PAREX(V={V:g})"),
        lambda: make_lyapunov_parex(
            V=V,
            slo_e2e_s=slo_s,
            controller_kind="decreasing",
            name="Lyapunov-PAREX(decreasing-eta)",
        ),
    ]

    summary_rows: List[dict] = []
    trace_frames: List[pd.DataFrame] = []
    req_frames: List[pd.DataFrame] = []
    audits: List[dict] = []

    for profile_name, builder in (("bursty_wave", build_bursty_wave_workload), ("mmbp", build_mmbp_workload)):
        for seed in order_seeds:
            workload = builder(
                cell=cell,
                base_capacity_rps=cap_rps,
                order_seed=seed,
                rotation=rotation,
                arrival_seed=2000 + seed * 37,
                max_requests=max_requests,
            )
            for mk in policy_makers:
                pol = mk()
                res = sim.run(pol, workload)
                row = dict(
                    experiment="E2",
                    profile=profile_name,
                    cell=cell.cell_name,
                    model=cell.model,
                    dataset=cell.dataset,
                    hardware=hw_run.name,
                    policy=res.policy_name,
                    order_seed=int(seed),
                    rotation=int(rotation),
                    full_cap_rps=float(cap_rps),
                )
                row.update(res.summary)
                summary_rows.append(row)
                aud = _audit_entry("E2", f"{profile_name}_{cell.cell_name}_s{seed}", res)
                if aud is not None:
                    audits.append(aud)
                if seed == order_seeds[0]:
                    trace_frames.append(_trace_to_df(res, dict(profile=profile_name, cell=cell.cell_name)))
                    req_frames.append(_outcomes_to_df(res, dict(profile=profile_name, cell=cell.cell_name)))

    df_sum = pd.DataFrame(summary_rows)
    df_trace = pd.concat(trace_frames, ignore_index=True) if trace_frames else pd.DataFrame()
    df_req = pd.concat(req_frames, ignore_index=True) if req_frames else pd.DataFrame()
    df_sum.to_csv(out_dir / "e2_bursty_summary.csv", index=False)
    df_trace.to_csv(out_dir / "e2_bursty_traces.csv.gz", index=False)
    df_req.to_csv(out_dir / "e2_bursty_requests_seed0.csv.gz", index=False)
    return df_sum, df_trace, audits


# ==============================================================================
# E3: Non-Stationary Cross-Domain Distribution Shift
# ==============================================================================
def run_e3_domain_shift(
    cells_by_name: Dict[str, CellDataset],
    hw: HardwareProfile,
    out_dir: Path,
    stage_requests: int = 350,
    order_seeds: Sequence[int] = (0, 1, 2),
    rotation: int = 0,
    V: float = 5.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[dict]]:
    """E3: Multi-domain non-stationary shift (Easy -> Hard -> Broad -> Easy) with simultaneous load shifts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered_keys = list(cells_by_name.keys())
    if len(ordered_keys) < 2:
        raise ValueError("E3 requires at least 2 distinct domain cells")

    # Build 4-stage cycle: domain0 (moderate) -> domain1 (hard + surge) -> domain2 (or 0, moderate) -> domain0 (recovery)
    k0 = ordered_keys[0]
    k1 = ordered_keys[1]
    k2 = ordered_keys[2] if len(ordered_keys) >= 3 else ordered_keys[0]
    stage_spec = [
        (f"stage1_{k0}", cells_by_name[k0], stage_requests, 0.70),
        (f"stage2_{k1}", cells_by_name[k1], stage_requests, 1.25),
        (f"stage3_{k2}", cells_by_name[k2], stage_requests, 1.05),
        (f"stage4_{k0}_return", cells_by_name[k0], stage_requests, 0.65),
    ]

    # Calibrate unified SLO across the composite stream
    slo_s = float(np.median([calibrate_slo_for_cell(c, hw) for c in cells_by_name.values()]))
    hw_run = dataclasses.replace(hw, slo_e2e_s=slo_s)

    policy_makers: List[Callable[[], ServingPolicy]] = [
        lambda: FullPolicy(),
        lambda: DeerPolicy(lam=0.95),
        lambda: ConcurrentLaserPolicy(LaserConfig(load_mode="total"), name="LASER"),
        lambda: make_static_parex(s_star=0.02, mode="freeze", freeze_after=200, name="Static-PAREX(freeze200)"),
        lambda: make_static_parex(s_star=0.02, mode="continual", freeze_after=None, name="Static-PAREX(continual)"),
        lambda: make_lyapunov_parex(V=V, slo_e2e_s=slo_s, predictor_mode="freeze", name="Lyapunov-PAREX(freeze200)"),
        lambda: make_lyapunov_parex(V=V, slo_e2e_s=slo_s, predictor_mode="continual", name="Lyapunov-PAREX(continual)"),
        lambda: make_lyapunov_parex(
            V=V,
            slo_e2e_s=slo_s,
            predictor_mode="ewma",
            forget_gamma=0.992,
            name="Lyapunov-PAREX(EWMA)",
        ),
        lambda: make_lyapunov_parex(
            V=V,
            slo_e2e_s=slo_s,
            predictor_mode="ewma",
            forget_gamma=0.992,
            controller_kind="decreasing",
            name="Lyapunov-PAREX(EWMA,dec-eta)",
        ),
    ]

    overall_rows: List[dict] = []
    stage_rows: List[dict] = []
    audits: List[dict] = []

    for seed in order_seeds:
        merged_trajs, workload = build_cross_domain_shift_workload(
            cells_in_order=stage_spec,
            hw=hw_run,
            order_seed=seed,
            rotation=rotation,
            arrival_seed=3000 + seed * 41,
        )
        sim = EdgeGPUSimulator(merged_trajs, hw_run, measure_policy_cpu=True, trace_stride=5)
        for mk in policy_makers:
            pol = mk()
            res = sim.run(pol, workload)
            row = dict(experiment="E3", hardware=hw_run.name, policy=res.policy_name, order_seed=int(seed))
            row.update(res.summary)
            overall_rows.append(row)
            aud = _audit_entry("E3", f"domain_shift_s{seed}", res)
            if aud is not None:
                audits.append(aud)

            # Per-stage breakdown
            df_o = _outcomes_to_df(res)
            for stage_name, grp in df_o.groupby("regime", sort=False):
                stage_rows.append(
                    dict(
                        experiment="E3",
                        order_seed=int(seed),
                        policy=res.policy_name,
                        stage=stage_name,
                        n=int(len(grp)),
                        disagreement_rate=float(grp["disagreement"].mean()),
                        gold_accuracy=float(grp["gold_correct"].mean()),
                        delta_gold_accuracy=float((grp["gold_correct"] - grp["ref_correct"]).mean()),
                        e2e_mean_s=float(grp["e2e_latency_s"].mean()),
                        e2e_p95_s=float(grp["e2e_latency_s"].quantile(0.95)),
                        slo_attainment=float(grp["slo_met"].mean()),
                        mean_s_star=float(grp.loc[grp["q_valid_gate"], "s_star_complete"].mean())
                        if grp["q_valid_gate"].any()
                        else float("nan"),
                        mean_q_feedback=float(grp.loc[grp["q_valid_gate"], "q_feedback"].mean())
                        if grp["q_valid_gate"].any()
                        else float("nan"),
                        token_ratio_vs_ref=float(grp["total_tokens"].sum() / max(1.0, grp["ref_tokens"].sum())),
                    )
                )

    df_all = pd.DataFrame(overall_rows)
    df_stage = pd.DataFrame(stage_rows)
    df_all.to_csv(out_dir / "e3_domain_shift_overall.csv", index=False)
    df_stage.to_csv(out_dir / "e3_domain_shift_by_stage.csv", index=False)
    return df_all, df_stage, audits


# ==============================================================================
# E4: Lyapunov [O(1/V), O(V)] Tradeoff Sweep (Theorem 3)
# ==============================================================================
def run_e4_lyapunov_tradeoff(
    cell: CellDataset,
    hw: HardwareProfile,
    out_dir: Path,
    V_grid: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0),
    load_multipliers: Sequence[float] = (0.95, 1.25),
    order_seeds: Sequence[int] = (0, 1, 2),
    rotation: int = 0,
    max_requests: Optional[int] = None,
    slo_e2e_s: Optional[float] = None,
) -> Tuple[pd.DataFrame, List[dict]]:
    """E4: Sweep Lyapunov V to trace the [O(1/V), O(V)] risk-vs-latency Pareto frontier."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slo_s = float(slo_e2e_s if slo_e2e_s is not None else calibrate_slo_for_cell(cell, hw))
    hw_run = dataclasses.replace(hw, slo_e2e_s=slo_s)

    base_views = [(q, cell.budgets[(i + rotation) % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
    cap_rps = estimate_full_capacity_rps(cell.trajectories, base_views, hw_run)
    sim = EdgeGPUSimulator(cell.trajectories, hw_run, measure_policy_cpu=False, trace_stride=10)

    rows: List[dict] = []
    audits: List[dict] = []

    for rho in load_multipliers:
        for seed in order_seeds:
            workload = build_stationary_poisson_workload(
                cell=cell,
                arrival_rate_rps=cap_rps * float(rho),
                order_seed=seed,
                rotation=rotation,
                arrival_seed=4000 + seed * 43 + int(round(rho * 100)),
                max_requests=max_requests,
                regime_label=f"rho_{rho:g}",
            )
            # Reference baselines for frontier context
            for ref_pol in (
                FullPolicy(),
                DeerPolicy(0.95),
                ConcurrentLaserPolicy(LaserConfig(load_mode="total"), name="LASER"),
                make_static_parex(0.02, name="Static-PAREX(s*=0.02)"),
            ):
                res = sim.run(ref_pol, workload)
                row = dict(
                    experiment="E4",
                    cell=cell.cell_name,
                    hardware=hw_run.name,
                    policy=res.policy_name,
                    family="baseline",
                    V=float("nan"),
                    load_mult=float(rho),
                    order_seed=int(seed),
                )
                row.update(res.summary)
                rows.append(row)
                aud = _audit_entry("E4", f"{cell.cell_name}_rho{rho:g}_s{seed}", res)
                if aud is not None:
                    audits.append(aud)

            for V in V_grid:
                pol = make_lyapunov_parex(V=float(V), slo_e2e_s=slo_s, name=f"Lyapunov-PAREX(V={V:g})")
                res = sim.run(pol, workload)
                row = dict(
                    experiment="E4",
                    cell=cell.cell_name,
                    hardware=hw_run.name,
                    policy=res.policy_name,
                    family="lyapunov_V_sweep",
                    V=float(V),
                    load_mult=float(rho),
                    order_seed=int(seed),
                )
                row.update(res.summary)
                rows.append(row)
                aud = _audit_entry("E4", f"{cell.cell_name}_V{V:g}_rho{rho:g}_s{seed}", res)
                if aud is not None:
                    audits.append(aud)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "e4_lyapunov_tradeoff.csv", index=False)
    return df, audits


# ==============================================================================
# E5: Edge Memory Stress & Risk-Safe Graceful KV Shedding Ablation
# ==============================================================================
def run_e5_kv_shedding(
    cell: CellDataset,
    hw: HardwareProfile,
    out_dir: Path,
    kv_capacities: Sequence[int] = (16384, 24576, 32768, 46080, 65536),
    load_mult: float = 1.25,
    order_seeds: Sequence[int] = (0, 1, 2),
    rotation: int = 0,
    max_requests: Optional[int] = None,
    slo_e2e_s: Optional[float] = None,
    V: float = 5.0,
) -> Tuple[pd.DataFrame, List[dict]]:
    """E5: Sweep edge GPU KV-cache pool size to isolate KV-queue & risk-safe graceful shedding gains."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slo_s = float(slo_e2e_s if slo_e2e_s is not None else calibrate_slo_for_cell(cell, hw))
    base_views = [(q, cell.budgets[(i + rotation) % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
    ref_cap_rps = estimate_full_capacity_rps(cell.trajectories, base_views, hw)

    rows: List[dict] = []
    audits: List[dict] = []

    policy_makers: List[Callable[[], ServingPolicy]] = [
        lambda: FullPolicy(),
        lambda: DeerPolicy(0.95),
        lambda: ConcurrentLaserPolicy(LaserConfig(load_mode="total"), name="LASER"),
        lambda: make_static_parex(0.02, name="Static-PAREX(s*=0.02)"),
        lambda: make_lyapunov_parex(
            V=V, slo_e2e_s=slo_s, gamma_M=0.0, enable_kv_shedding=False, name="Lyapunov-PAREX(no-KV-queue,no-shed)"
        ),
        lambda: make_lyapunov_parex(
            V=V, slo_e2e_s=slo_s, gamma_M=2.5, enable_kv_shedding=False, name="Lyapunov-PAREX(no-KV-shed)"
        ),
        lambda: make_lyapunov_parex(
            V=V, slo_e2e_s=slo_s, gamma_M=2.5, enable_kv_shedding=True, name="Lyapunov-PAREX(full)"
        ),
    ]

    for kv_cap in kv_capacities:
        hw_kv = dataclasses.replace(
            hw,
            name=f"{hw.name}_kv{kv_cap}",
            kv_capacity_tokens=int(kv_cap),
            slo_e2e_s=slo_s,
        )
        sim = EdgeGPUSimulator(cell.trajectories, hw_kv, measure_policy_cpu=False, trace_stride=10)
        for seed in order_seeds:
            workload = build_bursty_wave_workload(
                cell=cell,
                base_capacity_rps=ref_cap_rps * (load_mult / 1.25),
                order_seed=seed,
                rotation=rotation,
                arrival_seed=5000 + seed * 47 + kv_cap % 97,
                max_requests=max_requests,
            )
            for mk in policy_makers:
                pol = mk()
                res = sim.run(pol, workload)
                row = dict(
                    experiment="E5",
                    cell=cell.cell_name,
                    kv_capacity_tokens=int(kv_cap),
                    policy=res.policy_name,
                    order_seed=int(seed),
                )
                row.update(res.summary)
                rows.append(row)
                aud = _audit_entry("E5", f"{cell.cell_name}_kv{kv_cap}_s{seed}", res)
                if aud is not None:
                    audits.append(aud)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "e5_kv_shedding.csv", index=False)
    return df, audits


# ==============================================================================
# E6: Theorems 1 & 2 Multi-Order & Step-Size Verification Audit
# ==============================================================================
def run_e6_theorem_audit(
    cell: CellDataset,
    hw: HardwareProfile,
    out_dir: Path,
    eta_grid: Sequence[float] = (0.01, 0.025, 0.05, 0.10, 0.20),
    order_seeds: Sequence[int] = tuple(range(10)),
    rotations: Sequence[int] = (0, 1, 2),
    max_requests: Optional[int] = None,
    slo_e2e_s: Optional[float] = None,
    V: float = 5.0,
) -> Tuple[pd.DataFrame, List[dict]]:
    """E6: Verify Theorem 1 across all orders/rotations & Theorem 2 tracking error vs eta & decreasing eta."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slo_s = float(slo_e2e_s if slo_e2e_s is not None else calibrate_slo_for_cell(cell, hw))
    hw_run = dataclasses.replace(hw, slo_e2e_s=slo_s)
    sim = EdgeGPUSimulator(cell.trajectories, hw_run, measure_policy_cpu=False, trace_stride=20)

    rows: List[dict] = []
    audits: List[dict] = []

    for seed in order_seeds:
        for rot in rotations:
            base_views = [(q, cell.budgets[(i + rot) % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
            cap_rps = estimate_full_capacity_rps(cell.trajectories, base_views, hw_run)
            workload = build_bursty_wave_workload(
                cell=cell,
                base_capacity_rps=cap_rps,
                order_seed=seed,
                rotation=rot,
                arrival_seed=6000 + seed * 53 + rot * 7,
                max_requests=max_requests,
            )
            configs = [(f"const_eta_{e:g}", "active", float(e)) for e in eta_grid] + [
                ("dec_eta_0.05", "decreasing", 0.05)
            ]
            for tag, kind, eta_val in configs:
                pol = make_lyapunov_parex(
                    V=V,
                    slo_e2e_s=slo_s,
                    eta=eta_val,
                    controller_kind=kind,
                    name=f"Lyapunov-PAREX({tag})",
                )
                res = sim.run(pol, workload)
                # Compute rolling-window (W=50) tracking error |mean_w(q) - mean_w(s*)| for Theorem 2
                gated = [o for o in res.outcomes if o.q_valid_gate]
                if len(gated) >= 50:
                    qs = np.array([o.q_feedback for o in gated], dtype=float)
                    ss = np.array([o.s_star_complete for o in gated], dtype=float)
                    ker = np.ones(50, dtype=float) / 50.0
                    roll_err = np.abs(np.convolve(qs - ss, ker, mode="valid"))
                    track_mae = float(np.mean(roll_err))
                    track_p95 = float(np.quantile(roll_err, 0.95))
                else:
                    track_mae, track_p95 = float("nan"), float("nan")

                path_var = float(pol.scheduler.path_variation_log_s) if pol.scheduler is not None else 0.0
                aud = _audit_entry("E6", f"{cell.cell_name}_{tag}_s{seed}_r{rot}", res)
                if aud is not None:
                    audits.append(aud)
                row = dict(
                    experiment="E6",
                    cell=cell.cell_name,
                    controller_tag=tag,
                    controller_kind=kind,
                    eta=float(eta_val),
                    order_seed=int(seed),
                    rotation=int(rot),
                    path_variation_log_s=path_var,
                    tracking_mae_w50=track_mae,
                    tracking_p95_w50=track_p95,
                    thm1_bound_ok=bool(aud["bound_satisfied"]) if aud else True,
                    thm1_barrier_ok=bool(aud["barrier_satisfied"]) if aud else True,
                    thm1_overshoot=float(aud["empirical_overshoot"]) if aud else float("nan"),
                    thm1_slack=float(aud["theoretical_slack"]) if aud else float("nan"),
                    thm1_identity_res=float(aud["identity_residual"]) if aud else float("nan"),
                )
                row.update(res.summary)
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "e6_theorem_audit.csv", index=False)
    return df, audits


def write_audit_manifest(out_dir: Path, audits: List[dict], extra_meta: Optional[dict] = None) -> dict:
    """Summarize Theorem 1 invariant checks across every executed run."""
    n = len(audits)
    bound_pass = sum(1 for a in audits if a["bound_satisfied"])
    barrier_pass = sum(1 for a in audits if a["barrier_satisfied"])
    max_id_res = max((abs(float(a["identity_residual"])) for a in audits), default=0.0)
    max_overshoot = max((float(a["empirical_overshoot"]) for a in audits), default=0.0)
    manifest = dict(
        schema=SCHEMA_VERSION,
        package_version=__version__,
        base_policy_version=BASE_POLICY_VERSION,
        python=platform.python_version(),
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        total_audited_runs=n,
        theorem1_bound_passed=bound_pass,
        theorem1_barrier_passed=barrier_pass,
        theorem1_all_passed=bool(bound_pass == n and barrier_pass == n and max_id_res < 1e-9),
        max_abs_identity_residual=max_id_res,
        max_empirical_overshoot=max_overshoot,
        **(extra_meta or {}),
    )
    _write_json(out_dir / "theorem_audit_summary.json", manifest)
    if audits:
        pd.DataFrame(audits).to_csv(out_dir / "theorem_audit_all_runs.csv", index=False)
    return manifest


def run_synthetic_smoke_suite(out_dir: Path, hw: Optional[HardwareProfile] = None) -> dict:
    """Fast local synthetic end-to-end verification of E1-E6 (explicitly labelled synthetic)."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = hw or HardwareProfile()

    c_easy = generate_synthetic_cell(
        n_questions=180, domain="synthetic_easy", seed=11, difficulty_shift=-0.5, mean_natural_tokens=2000.0
    )
    c_hard = generate_synthetic_cell(
        n_questions=180, domain="synthetic_hard", seed=22, difficulty_shift=0.7, mean_natural_tokens=4200.0
    )
    c_mid = generate_synthetic_cell(
        n_questions=180, domain="synthetic_mid", seed=33, difficulty_shift=0.1, mean_natural_tokens=3000.0
    )

    all_audits: List[dict] = []
    _, a1 = run_e1_capacity_sweep(
        c_mid, hw, out_dir / "E1", load_multipliers=(0.4, 0.8, 1.2, 1.5), order_seeds=(0,), max_requests=150
    )
    all_audits.extend(a1)
    _, _, a2 = run_e2_bursty_dynamics(c_mid, hw, out_dir / "E2", order_seeds=(0,), max_requests=180)
    all_audits.extend(a2)
    _, _, a3 = run_e3_domain_shift(
        {"easy": c_easy, "hard": c_hard, "mid": c_mid}, hw, out_dir / "E3", stage_requests=110, order_seeds=(0,)
    )
    all_audits.extend(a3)
    _, a4 = run_e4_lyapunov_tradeoff(
        c_mid, hw, out_dir / "E4", V_grid=(0.5, 2.0, 5.0, 20.0, 50.0), load_multipliers=(1.15,), order_seeds=(0,), max_requests=150
    )
    all_audits.extend(a4)
    _, a5 = run_e5_kv_shedding(
        c_hard, hw, out_dir / "E5", kv_capacities=(16384, 32768, 49152), order_seeds=(0,), max_requests=150
    )
    all_audits.extend(a5)
    _, a6 = run_e6_theorem_audit(
        c_mid, hw, out_dir / "E6", eta_grid=(0.02, 0.05, 0.10), order_seeds=(0, 1), rotations=(0,), max_requests=150
    )
    all_audits.extend(a6)

    return write_audit_manifest(out_dir, all_audits, extra_meta=dict(data_kind="synthetic_smoke_only"))
