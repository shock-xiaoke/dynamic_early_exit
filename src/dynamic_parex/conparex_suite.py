"""Complete ConPAREX Journal Experiment Suite (C1-C6) with Automated Audits & Matched-Disagreement Tables.

Experiments:
  C1 - Capacity Region & Stationary Load Sweep (Theorem 3 / expanded capacity region)
  C2 - Bursty Surge & MMBP Pareto Frontier vs Full 6-Point Static-EWMA Sweep (Temporal Risk Reallocation)
  C3 - 2x3 Decoupled KV Reclamation Factorial (Risk-Budget Cannibalization vs Super-Additive Synergy)
  C4 - Non-Stationary Cross-Domain Distribution Shift (GSM8K -> MATH-500 -> MMLU-Pro -> GSM8K)
  C5 - Concurrency & Delayed-Feedback Gain Stability Audit (Theorems 1 & 2, gain g & C_max sweeps)
  C6 - Single-Knob Risk-Ceiling Sensitivity (s_max sweep vs Lyapunov V sweep)

Every run is audited for:
  * Exact Theorem 1 finite-stream bound, lower barrier, and telescoping identity residual (< 1e-9);
  * Exact GPU busy-time conservation (sum gpu_busy_share_s == total_gpu_busy_wall_s, < 1e-8 s);
  * Exact per-request timing conservation (e2e_latency_s == queue_wait_s + service_s, < 1e-8 s);
  * Paired `gpu_time_ratio_vs_concurrent_full` against concurrent Full on identical arrival traffic;
  * Strictly separated `generated_token_ratio_vs_ref` (decoded) vs `total_recompute_tokens` (prefill).
"""
from __future__ import annotations

import dataclasses
import json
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
    ServingPolicy,
    StaticBudgetPolicy,
    make_lyapunov_parex,
    make_static_parex,
)
from .conparex import make_conparex
from .experiments import calibrate_slo_for_cell, write_audit_manifest
from .simulator import EdgeGPUSimulator, SimulationResult
from .store_adapter import CellDataset, generate_synthetic_cell, deterministic_question_order, rotate_budgets
from .types import HardwareProfile
from .workloads import (
    build_bursty_wave_workload,
    build_cross_domain_shift_workload,
    build_mmbp_workload,
    build_stationary_poisson_workload,
    estimate_full_capacity_rps,
)

STATIC_EWMA_GRID = (0.01, 0.02, 0.03, 0.04, 0.06, 0.08)
DEER_SWEEP_GRID = (0.90, 0.925, 0.95, 0.975, 0.99)
LASER_SWEEP_SPECS = (
    ("LASER(aggr:0.92,B6)", dict(lambda_base=0.92, lambda_min=0.85, lambda_max=0.95, B_base=6, load_mode="total")),
    ("LASER(default:0.95,B10)", dict(lambda_base=0.95, lambda_min=0.88, lambda_max=0.97, B_base=10, load_mode="total")),
    ("LASER(cons:0.97,B16)", dict(lambda_base=0.97, lambda_min=0.92, lambda_max=0.99, B_base=16, load_mode="total")),
    ("LASER(strict:0.985,B24)", dict(lambda_base=0.985, lambda_min=0.95, lambda_max=0.995, B_base=24, load_mode="total")),
)


def default_load_profile_for_model(model_name: str) -> dict:
    """Transparent model-specific load calibration reflecting early-exit token compression.

    On Qwen3.5-9B, early-exit methods consume ~25-40% of Full tokens, so 1.0x Full capacity is
    only ~35-45% of early-exit capacity; 2.5x Full capacity brings Qwen into genuine edge congestion.
    We report both `load_mult_vs_full` and `arrival_rate_rps` explicitly on every row and include
    1.0x as a light-load reference alongside 2.5x on Qwen C2.
    """
    m = model_name.lower()
    if "qwen" in m:
        return dict(
            c1_loads=(1.0, 1.5, 2.0, 2.5, 3.0, 3.5),
            c2_bursty_scales=(1.0, 2.5),
            c2_mmbp_scale=2.5,
            c3_load_scale=2.5,
            c4_stage_loads=(1.6, 2.6, 2.2, 1.5),
            c5_load_scale=2.5,
            c6_load_scale=2.5,
        )
    return dict(
        c1_loads=(0.5, 0.8, 1.0, 1.2, 1.4, 1.6),
        c2_bursty_scales=(1.0,),
        c2_mmbp_scale=1.0,
        c3_load_scale=1.0,
        c4_stage_loads=(0.75, 1.25, 1.05, 0.70),
        c5_load_scale=1.0,
        c6_load_scale=1.0,
    )


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def _attach_concurrent_full_ratio(df: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    if df.empty or "total_gpu_busy_s" not in df.columns:
        return df
    full_ref = (
        df[df["policy"] == "Full"][list(group_cols) + ["total_gpu_busy_s"]]
        .rename(columns={"total_gpu_busy_s": "_full_gpu_busy_s"})
        .drop_duplicates(subset=list(group_cols))
    )
    merged = df.merge(full_ref, on=list(group_cols), how="left")
    merged["gpu_time_ratio_vs_concurrent_full"] = merged["total_gpu_busy_s"] / merged["_full_gpu_busy_s"].clip(lower=1e-9)
    return merged.drop(columns=["_full_gpu_busy_s"])


def _audit_row(exp_id: str, label: str, res: SimulationResult) -> Optional[dict]:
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


def _interp_frontier(sweep_df: pd.DataFrame, x_col: str, y_col: str, x_val: float) -> Tuple[float, bool]:
    # Descriptive interpolation between observed configurations, not a claim
    # that a scheduler can realize interpolated P95 or accuracy exactly.
    s = sweep_df.dropna(subset=[x_col, y_col])
    tie_cols = [c for c in (x_col, "e2e_p95_s", "policy") if c in s.columns]
    s = s.sort_values(list(dict.fromkeys(tie_cols))).drop_duplicates(x_col, keep="first")
    xs = s[x_col].to_numpy(float)
    ys = s[y_col].to_numpy(float)
    in_range = bool(len(xs) > 0 and (xs[0] - 1e-9 <= x_val <= xs[-1] + 1e-9))
    if not in_range:
        return float("nan"), False
    if x_val <= xs[0]:
        return float(ys[0]), in_range
    if x_val >= xs[-1]:
        return float(ys[-1]), in_range
    return float(np.interp(x_val, xs, ys)), in_range


# ==============================================================================
# C1: Capacity Region & Stationary Load Sweep (Theorem 3)
# ==============================================================================
def run_c1_capacity_sweep(
    cell: CellDataset,
    hw: HardwareProfile,
    out_dir: Path,
    load_multipliers: Optional[Sequence[float]] = None,
    order_seeds: Sequence[int] = (0, 1, 2, 3, 4),
    rotation: int = 0,
    max_requests: Optional[int] = None,
) -> Tuple[pd.DataFrame, List[dict]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    loads = tuple(load_multipliers) if load_multipliers is not None else default_load_profile_for_model(cell.model)["c1_loads"]
    slo_s = calibrate_slo_for_cell(cell, hw)
    hw_run = dataclasses.replace(hw, slo_e2e_s=slo_s)

    base_views = [(q, cell.budgets[(i + rotation) % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
    cap_rps = estimate_full_capacity_rps(cell.trajectories, base_views, hw_run)
    sim = EdgeGPUSimulator(cell.trajectories, hw_run, measure_policy_cpu=False, trace_stride=15)

    makers: List[Callable[[], ServingPolicy]] = [
        lambda: FullPolicy(),
        lambda: StaticBudgetPolicy(frac=0.5),
        lambda: DeerPolicy(0.95),
        lambda: ConcurrentLaserPolicy(LaserConfig(load_mode="total"), name="LASER"),
        lambda: make_static_parex(s_star=0.02, mode="freeze", freeze_after=200, name="Static-PAREX(freeze200,s*=0.02)"),
        lambda: make_static_parex(s_star=0.02, mode="ewma", s_scale=0.05, enable_kv_shedding=False, name="Static-EWMA(s*=0.02)"),
        lambda: make_static_parex(s_star=0.04, mode="ewma", s_scale=0.05, enable_kv_shedding=False, name="Static-EWMA(s*=0.04)"),
        lambda: make_static_parex(s_star=0.08, mode="ewma", s_scale=0.05, enable_kv_shedding=False, name="Static-EWMA(s*=0.08)"),
        lambda: make_conparex(enable_kv_shedding=False, name="ConPAREX(no-shed)"),
        lambda: make_conparex(enable_kv_shedding=True, name="ConPAREX"),
        lambda: make_lyapunov_parex(V=5.0, slo_e2e_s=slo_s, s_scale=0.05, enable_kv_shedding=True, name="Lyapunov-PAREX(V=5)+Shed"),
    ]

    rows: List[dict] = []
    audits: List[dict] = []
    for rho in loads:
        rate_rps = cap_rps * float(rho)
        for seed in order_seeds:
            wl = build_stationary_poisson_workload(
                cell=cell,
                arrival_rate_rps=rate_rps,
                order_seed=seed,
                rotation=rotation,
                arrival_seed=11000 + seed * 31 + int(round(rho * 100)),
                max_requests=max_requests,
                regime_label=f"rho_{rho:g}",
            )
            for mk in makers:
                res = sim.run(mk(), wl)
                row = dict(
                    experiment="C1",
                    cell=cell.cell_name,
                    model=cell.model,
                    dataset=cell.dataset,
                    hardware=hw_run.name,
                    load_mult_vs_full=float(rho),
                    arrival_rate_rps=float(rate_rps),
                    full_cap_rps=float(cap_rps),
                    order_seed=int(seed),
                    rotation=int(rotation),
                    policy=res.policy_name,
                )
                row.update(res.summary)
                rows.append(row)
                aud = _audit_row("C1", f"{cell.cell_name}_rho{rho:g}_s{seed}", res)
                if aud is not None:
                    audits.append(aud)

    df = _attach_concurrent_full_ratio(pd.DataFrame(rows), ["cell", "load_mult_vs_full", "order_seed"])
    df.to_csv(out_dir / "c1_capacity_sweep.csv", index=False)
    df_mean = df.groupby(["cell", "load_mult_vs_full", "policy"], as_index=False).mean(numeric_only=True)
    df_mean.to_csv(out_dir / "c1_capacity_sweep_mean.csv", index=False)
    _write_json(out_dir / "c1_meta.json", dict(cell=cell.cell_name, full_cap_rps=cap_rps, slo_e2e_s=slo_s, loads=list(loads)))
    return df, audits


# ==============================================================================
# C2: Bursty Wave & MMBP Pareto Frontier vs Full 6-Point Static-EWMA Sweep
# ==============================================================================
def run_c2_bursty_pareto(
    cell: CellDataset,
    hw: HardwareProfile,
    out_dir: Path,
    bursty_scales: Optional[Sequence[float]] = None,
    mmbp_scale: Optional[float] = None,
    order_seeds: Sequence[int] = (0, 1, 2, 3, 4),
    rotation: int = 0,
    max_requests: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[dict]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    prof = default_load_profile_for_model(cell.model)
    b_scales = tuple(bursty_scales) if bursty_scales is not None else prof["c2_bursty_scales"]
    m_scale = float(mmbp_scale) if mmbp_scale is not None else float(prof["c2_mmbp_scale"])

    slo_s = calibrate_slo_for_cell(cell, hw)
    hw_run = dataclasses.replace(hw, slo_e2e_s=slo_s)
    base_views = [(q, cell.budgets[(i + rotation) % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
    cap_rps = estimate_full_capacity_rps(cell.trajectories, base_views, hw_run)

    # Measure real policy CPU overhead on C2
    sim = EdgeGPUSimulator(cell.trajectories, hw_run, measure_policy_cpu=True, trace_stride=1)

    suite: List[Tuple[str, Callable[[], ServingPolicy]]] = [
        ("baseline", lambda: FullPolicy()),
        ("baseline", lambda: DeerPolicy(0.95)),
        ("baseline", lambda: ConcurrentLaserPolicy(LaserConfig(load_mode="total"), name="LASER")),
        ("static_freeze", lambda: make_static_parex(s_star=0.02, mode="freeze", freeze_after=200, name="Static-PAREX(freeze200,s*=0.02)")),
    ]
    for sv in STATIC_EWMA_GRID:
        suite.append(
            (
                "static_ewma_sweep",
                lambda s=sv: make_static_parex(
                    s_star=s, mode="ewma", s_scale=0.05, enable_kv_shedding=False, name=f"Static-EWMA(s*={s:g})"
                ),
            )
        )
    for sv in (0.02, 0.04):
        suite.append(
            (
                "static_ewma_shed",
                lambda s=sv: make_static_parex(
                    s_star=s, mode="ewma", s_scale=0.05, enable_kv_shedding=True, name=f"Static-EWMA(s*={s:g})+Shed"
                ),
            )
        )
    suite.extend(
        [
            ("conparex_ablation", lambda: make_conparex(enable_kv_shedding=False, name="ConPAREX(no-shed)")),
            ("conparex", lambda: make_conparex(enable_kv_shedding=True, name="ConPAREX")),
            ("conparex_ablation", lambda: make_conparex(enable_kv_shedding=True, controller_kind="decreasing", name="ConPAREX(dec-eta)")),
            ("lyapunov_comp", lambda: make_lyapunov_parex(V=5.0, slo_e2e_s=slo_s, s_scale=0.05, enable_kv_shedding=True, name="Lyapunov-PAREX(V=5)+Shed")),
        ]
    )

    jobs: List[Tuple[str, float, Callable]] = [("bursty_wave", float(ls), build_bursty_wave_workload) for ls in b_scales]
    jobs.append(("mmbp", m_scale, build_mmbp_workload))

    rows: List[dict] = []
    trace_frames: List[pd.DataFrame] = []
    req_frames: List[pd.DataFrame] = []
    audits: List[dict] = []

    for profile_name, lscale, builder in jobs:
        for seed in order_seeds:
            wl = builder(
                cell=cell,
                base_capacity_rps=cap_rps * lscale,
                order_seed=seed,
                rotation=rotation,
                arrival_seed=12000 + seed * 37 + int(round(lscale * 100)) + (1 if profile_name == "mmbp" else 0),
                max_requests=max_requests,
            )
            for fam, mk in suite:
                res = sim.run(mk(), wl)
                row = dict(
                    experiment="C2",
                    profile=profile_name,
                    load_mult_vs_full=float(lscale),
                    full_cap_rps=float(cap_rps),
                    cell=cell.cell_name,
                    model=cell.model,
                    dataset=cell.dataset,
                    hardware=hw_run.name,
                    order_seed=int(seed),
                    rotation=int(rotation),
                    family=fam,
                    policy=res.policy_name,
                )
                row.update(res.summary)
                rows.append(row)
                aud = _audit_row("C2", f"{profile_name}_{lscale:g}x_{cell.cell_name}_s{seed}", res)
                if aud is not None:
                    audits.append(aud)

                # Save seed-0 traces & requests for the primary congested bursty wave for dynamics plots
                if seed == order_seeds[0] and profile_name == "bursty_wave" and lscale == max(b_scales):
                    if res.policy_name in ("Full", "DEER@0.95", "LASER", "Static-EWMA(s*=0.02)", "ConPAREX(no-shed)", "ConPAREX", "ConPAREX(dec-eta)", "Lyapunov-PAREX(V=5)+Shed"):
                        tdf = pd.DataFrame([dataclasses.asdict(tp) for tp in res.trace])
                        tdf.insert(0, "policy", res.policy_name)
                        tdf.insert(1, "load_mult_vs_full", float(lscale))
                        trace_frames.append(tdf)
                        rdf = pd.DataFrame([dataclasses.asdict(o) for o in res.outcomes])
                        rdf.insert(0, "policy", res.policy_name)
                        rdf.insert(1, "load_mult_vs_full", float(lscale))
                        req_frames.append(rdf)

    df = _attach_concurrent_full_ratio(pd.DataFrame(rows), ["cell", "profile", "load_mult_vs_full", "order_seed"])
    df.to_csv(out_dir / "c2_bursty_pareto.csv", index=False)

    df_mean = df.groupby(["cell", "profile", "load_mult_vs_full", "family", "policy"], as_index=False).mean(numeric_only=True)
    df_mean.to_csv(out_dir / "c2_bursty_pareto_mean.csv", index=False)

    # Automated Matched-Disagreement comparison vs interpolated Static-EWMA sweep frontier
    matched_rows: List[dict] = []
    for (prof_n, ls, seed), grp in df.groupby(["profile", "load_mult_vs_full", "order_seed"]):
        sw = grp[grp["family"] == "static_ewma_sweep"]
        for _, r in grp[grp["family"] != "static_ewma_sweep"].iterrows():
            if r["policy"] == "Full":
                continue
            d = float(r["disagreement_rate"])
            p95_st, in_rng = _interp_frontier(sw, "disagreement_rate", "e2e_p95_s", d)
            slo_st, _ = _interp_frontier(sw, "disagreement_rate", "slo_attainment", d)
            acc_st, _ = _interp_frontier(sw, "disagreement_rate", "gold_accuracy", d)
            matched_rows.append(
                dict(
                    cell=cell.cell_name,
                    profile=prof_n,
                    load_mult_vs_full=float(ls),
                    policy=r["policy"],
                    disagreement_rate=d,
                    order_seed=int(seed),
                    comparison_kind="within_seed_observed_point_interpolation",
                    in_static_sweep_range=in_rng,
                    e2e_p95_s=float(r["e2e_p95_s"]),
                    static_interp_p95_s=p95_st,
                    p95_delta_pct=100.0 * (float(r["e2e_p95_s"]) - p95_st) / max(1e-6, p95_st),
                    slo_attainment=float(r["slo_attainment"]),
                    static_interp_slo=slo_st,
                    slo_delta_pp=100.0 * (float(r["slo_attainment"]) - slo_st),
                    gold_accuracy=float(r["gold_accuracy"]),
                    static_interp_acc=acc_st,
                    acc_delta_pp=100.0 * (float(r["gold_accuracy"]) - acc_st),
                    total_preemptions=float(r["total_preemptions"]),
                    total_kv_shed_exits=float(r["total_kv_shed_exits"]),
                    policy_cpu_ms_per_req=float(r["policy_cpu_ms_per_req"]),
                )
            )
    df_matched = pd.DataFrame(matched_rows)
    df_matched.to_csv(out_dir / "c2_matched_disagreement.csv", index=False)
    valid_matched = df_matched[df_matched["in_static_sweep_range"]]
    if not valid_matched.empty:
        valid_matched.groupby(["cell", "profile", "load_mult_vs_full", "policy"], as_index=False).mean(numeric_only=True).to_csv(
            out_dir / "c2_matched_disagreement_mean.csv", index=False
        )

    if trace_frames:
        pd.concat(trace_frames, ignore_index=True).to_csv(out_dir / "c2_bursty_traces_seed0.csv.gz", index=False)
    if req_frames:
        pd.concat(req_frames, ignore_index=True).to_csv(out_dir / "c2_bursty_requests_seed0.csv.gz", index=False)

    return df, df_matched, audits


# ==============================================================================
# C2F: Fair Runnable Matched Controls (Full Static-EWMA+Shed & DEER/LASER Sweeps)
# ==============================================================================
def _best_runnable_match(
    sweep_df: pd.DataFrame,
    target_dis: float,
    tol: float = 1e-9,
) -> dict:
    """Find strictly runnable baseline configurations near `target_dis` without interpolation.

    Returns two distinct non-interpolated reference points:
      * conservative runnable match: fastest (lowest P95) runnable point with disagreement <= target_dis;
      * nearest runnable match: runnable point with smallest |disagreement - target_dis|.
    """
    s = sweep_df.dropna(subset=["disagreement_rate", "e2e_p95_s"])
    if s.empty:
        return dict(
            cons_policy="",
            cons_disagreement=float("nan"),
            cons_p95_s=float("nan"),
            cons_slo=float("nan"),
            cons_acc=float("nan"),
            nearest_policy="",
            nearest_disagreement=float("nan"),
            nearest_p95_s=float("nan"),
            nearest_slo=float("nan"),
            nearest_acc=float("nan"),
        )
    le = s[s["disagreement_rate"] <= target_dis + tol].sort_values(["e2e_p95_s", "disagreement_rate"])
    if not le.empty:
        c = le.iloc[0]
        c_vals = dict(
            cons_policy=str(c["policy"]),
            cons_disagreement=float(c["disagreement_rate"]),
            cons_p95_s=float(c["e2e_p95_s"]),
            cons_slo=float(c["slo_attainment"]),
            cons_acc=float(c["gold_accuracy"]),
        )
    else:
        c_vals = dict(
            cons_policy="",
            cons_disagreement=float("nan"),
            cons_p95_s=float("nan"),
            cons_slo=float("nan"),
            cons_acc=float("nan"),
        )
    idx_near = (s["disagreement_rate"] - target_dis).abs().idxmin()
    n_row = s.loc[idx_near]
    c_vals.update(
        nearest_policy=str(n_row["policy"]),
        nearest_disagreement=float(n_row["disagreement_rate"]),
        nearest_p95_s=float(n_row["e2e_p95_s"]),
        nearest_slo=float(n_row["slo_attainment"]),
        nearest_acc=float(n_row["gold_accuracy"]),
    )
    return c_vals


def run_c2f_fair_controls(
    cell: CellDataset,
    hw: HardwareProfile,
    out_dir: Path,
    bursty_scale: Optional[float] = None,
    mmbp_scale: Optional[float] = None,
    order_seeds: Sequence[int] = (0, 1, 2, 3, 4),
    rotation: int = 0,
    max_requests: Optional[int] = None,
    include_mmbp: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[dict]]:
    """Fair runnable matched-risk controls for reviewer-proof Pareto validation.

    Sweeps ALL three baseline families across their full risk-latency frontiers on the exact
    congested arrival streams of C2:
      1. Static-EWMA(1%..8%) + identical Risk-Safe KV Shedding (6 runnable points);
      2. Static-EWMA(1%..8%) without shedding (6 runnable points);
      3. DEER confidence threshold sweep (0.90, 0.925, 0.95, 0.975, 0.99);
      4. Concurrent LASER aggressiveness sweep (4 operating points);
      5. Core ConPAREX / ConPAREX(no-shed) / Lyapunov-PAREX(V=5)+Shed / Full.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    prof = default_load_profile_for_model(cell.model)
    b_scale = float(bursty_scale) if bursty_scale is not None else float(max(prof["c2_bursty_scales"]))
    m_scale = float(mmbp_scale) if mmbp_scale is not None else float(prof["c2_mmbp_scale"])

    slo_s = calibrate_slo_for_cell(cell, hw)
    hw_run = dataclasses.replace(hw, slo_e2e_s=slo_s)
    base_views = [(q, cell.budgets[(i + rotation) % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
    cap_rps = estimate_full_capacity_rps(cell.trajectories, base_views, hw_run)
    sim = EdgeGPUSimulator(cell.trajectories, hw_run, measure_policy_cpu=False, trace_stride=20)

    suite: List[Tuple[str, float, Callable[[], ServingPolicy]]] = [
        ("baseline", float("nan"), lambda: FullPolicy()),
    ]
    for sv in STATIC_EWMA_GRID:
        suite.append(
            (
                "static_ewma_sweep",
                float(sv),
                lambda s=sv: make_static_parex(
                    s_star=s, mode="ewma", s_scale=0.05, enable_kv_shedding=False, name=f"Static-EWMA(s*={s:g})"
                ),
            )
        )
    for sv in STATIC_EWMA_GRID:
        suite.append(
            (
                "static_ewma_shed_sweep",
                float(sv),
                lambda s=sv: make_static_parex(
                    s_star=s,
                    mode="ewma",
                    s_scale=0.05,
                    enable_kv_shedding=True,
                    shed_criterion="risk_density",
                    shed_on_projected_oom=True,
                    name=f"Static-EWMA(s*={s:g})+Shed",
                ),
            )
        )
    for lam in DEER_SWEEP_GRID:
        suite.append(("deer_sweep", float(lam), lambda lv=lam: DeerPolicy(lv)))
    for l_name, l_kw in LASER_SWEEP_SPECS:
        suite.append(
            (
                "laser_sweep",
                float(l_kw["lambda_base"]),
                lambda n=l_name, kw=dict(l_kw): ConcurrentLaserPolicy(LaserConfig(**kw), name=n),
            )
        )
    suite.extend(
        [
            (
                "conparex_ablation",
                float("nan"),
                lambda: make_conparex(
                    live_threshold=False,
                    tail_alpha_pk=0.0,
                    tail_alpha_cong=0.0,
                    shed_criterion="min_risk",
                    shed_on_projected_oom=False,
                    name="ConPAREX(uniform)",
                ),
            ),
            ("conparex_ablation", float("nan"), lambda: make_conparex(enable_kv_shedding=False, name="ConPAREX(no-shed)")),
            ("conparex", float("nan"), lambda: make_conparex(enable_kv_shedding=True, name="ConPAREX")),
            (
                "lyapunov_comp",
                5.0,
                lambda: make_lyapunov_parex(
                    V=5.0,
                    slo_e2e_s=slo_s,
                    s_scale=0.05,
                    enable_kv_shedding=True,
                    shed_criterion="risk_density",
                    shed_on_projected_oom=True,
                    name="Lyapunov-PAREX(V=5)+Shed",
                ),
            ),
        ]
    )

    jobs: List[Tuple[str, float, Callable]] = [("bursty_wave", b_scale, build_bursty_wave_workload)]
    if include_mmbp:
        jobs.append(("mmbp", m_scale, build_mmbp_workload))

    rows: List[dict] = []
    audits: List[dict] = []
    for profile_name, lscale, builder in jobs:
        for seed in order_seeds:
            # Reuse the exact C2 arrival seed formula so C2F streams match C2 identically!
            wl = builder(
                cell=cell,
                base_capacity_rps=cap_rps * lscale,
                order_seed=seed,
                rotation=rotation,
                arrival_seed=12000 + seed * 37 + int(round(lscale * 100)) + (1 if profile_name == "mmbp" else 0),
                max_requests=max_requests,
            )
            for fam, knob, mk in suite:
                res = sim.run(mk(), wl)
                row = dict(
                    experiment="C2F",
                    profile=profile_name,
                    load_mult_vs_full=float(lscale),
                    full_cap_rps=float(cap_rps),
                    cell=cell.cell_name,
                    model=cell.model,
                    dataset=cell.dataset,
                    hardware=hw_run.name,
                    order_seed=int(seed),
                    rotation=int(rotation),
                    family=fam,
                    knob=knob,
                    policy=res.policy_name,
                )
                row.update(res.summary)
                rows.append(row)
                aud = _audit_row("C2F", f"{profile_name}_{lscale:g}x_{cell.cell_name}_s{seed}", res)
                if aud is not None:
                    audits.append(aud)

    df = _attach_concurrent_full_ratio(pd.DataFrame(rows), ["cell", "profile", "load_mult_vs_full", "order_seed"])
    df.to_csv(out_dir / "c2f_fair_controls.csv", index=False)
    df_mean = df.groupby(["cell", "profile", "load_mult_vs_full", "family", "knob", "policy"], dropna=False, as_index=False).mean(numeric_only=True)
    df_mean.to_csv(out_dir / "c2f_fair_controls_mean.csv", index=False)

    # Matched-disagreement comparison against BOTH Static-EWMA+Shed AND Static-EWMA (no-shed),
    # reporting BOTH within-seed interpolation and strictly runnable (non-interpolated) matches.
    matched_rows: List[dict] = []
    for (prof_n, ls, seed), grp in df.groupby(["profile", "load_mult_vs_full", "order_seed"]):
        for ref_fam in ("static_ewma_shed_sweep", "static_ewma_sweep", "deer_sweep", "laser_sweep"):
            sw = grp[grp["family"] == ref_fam]
            if sw.empty:
                continue
            for _, r in grp[grp["family"].isin(("conparex", "conparex_ablation", "lyapunov_comp"))].iterrows():
                d = float(r["disagreement_rate"])
                p95_i, in_rng = _interp_frontier(sw, "disagreement_rate", "e2e_p95_s", d)
                slo_i, _ = _interp_frontier(sw, "disagreement_rate", "slo_attainment", d)
                acc_i, _ = _interp_frontier(sw, "disagreement_rate", "gold_accuracy", d)
                run_m = _best_runnable_match(sw, d)
                c_p95 = run_m["cons_p95_s"]
                n_p95 = run_m["nearest_p95_s"]
                matched_rows.append(
                    dict(
                        cell=cell.cell_name,
                        profile=prof_n,
                        load_mult_vs_full=float(ls),
                        order_seed=int(seed),
                        policy=str(r["policy"]),
                        reference_family=ref_fam,
                        disagreement_rate=d,
                        e2e_p95_s=float(r["e2e_p95_s"]),
                        slo_attainment=float(r["slo_attainment"]),
                        gold_accuracy=float(r["gold_accuracy"]),
                        in_ref_sweep_range=in_rng,
                        ref_interp_p95_s=p95_i,
                        p95_delta_vs_interp_pct=100.0 * (float(r["e2e_p95_s"]) - p95_i) / max(1e-6, p95_i) if in_rng else float("nan"),
                        slo_delta_vs_interp_pp=100.0 * (float(r["slo_attainment"]) - slo_i) if in_rng else float("nan"),
                        acc_delta_vs_interp_pp=100.0 * (float(r["gold_accuracy"]) - acc_i) if in_rng else float("nan"),
                        runnable_cons_policy=run_m["cons_policy"],
                        runnable_cons_dis=run_m["cons_disagreement"],
                        runnable_cons_p95_s=c_p95,
                        p95_delta_vs_runnable_cons_pct=100.0 * (float(r["e2e_p95_s"]) - c_p95) / max(1e-6, c_p95) if np.isfinite(c_p95) else float("nan"),
                        runnable_nearest_policy=run_m["nearest_policy"],
                        runnable_nearest_dis=run_m["nearest_disagreement"],
                        runnable_nearest_p95_s=n_p95,
                        p95_delta_vs_runnable_nearest_pct=100.0 * (float(r["e2e_p95_s"]) - n_p95) / max(1e-6, n_p95) if np.isfinite(n_p95) else float("nan"),
                    )
                )

    df_matched = pd.DataFrame(matched_rows)
    df_matched.to_csv(out_dir / "c2f_matched_fair_controls.csv", index=False)
    if not df_matched.empty:
        df_matched.groupby(["cell", "profile", "load_mult_vs_full", "policy", "reference_family"], as_index=False).mean(numeric_only=True).to_csv(
            out_dir / "c2f_matched_fair_controls_mean.csv", index=False
        )
    return df, df_matched, audits


# ==============================================================================
# C3: 2x3 Decoupled KV Reclamation Factorial (Cannibalization vs Synergy)
# ==============================================================================
def plan_c3_kv_capacities(
    cell: CellDataset,
    hw: HardwareProfile,
    kv_capacities: Sequence[int],
    order_seeds: Sequence[int],
    rotation: int = 0,
    max_requests: Optional[int] = None,
) -> dict:
    """Check the shared C3 workload before any policy runs.

    Use only resource metadata. Do not filter questions, change budgets, or
    enlarge a requested pool. The bound covers every checkpoint readout so all
    policies can be compared on the same complete request stream.
    """
    minimum = 0
    witness = {}
    for seed in order_seeds:
        qids = deterministic_question_order(cell.test_qids, int(seed))
        pairs = rotate_budgets(qids, cell.budgets, rotation)
        if max_requests is not None:
            pairs = pairs[:max_requests]
        for qid, budget in pairs:
            tr = cell.trajectories[qid]
            length = tr.view_len(budget)
            prefix = int(tr.prompt_tokens) + tr.n[:length]
            raw_needed = prefix + tr.greedy_tok[:length] if hw.prefix_sharing_readout else 2 * prefix + tr.greedy_tok[:length]
            idx = int(np.argmax(raw_needed))
            required = hw.kv_tokens_rounded(int(raw_needed[idx]))
            if required > minimum:
                minimum = required
                witness = dict(qid=qid, budget=int(budget), checkpoint=idx, order_seed=int(seed))
    if not minimum:
        raise ValueError(f"{cell.cell_name}: C3 has an empty request stream")
    requested = list(dict.fromkeys(int(k) for k in kv_capacities))
    return dict(
        cell=cell.cell_name,
        minimum_safe_kv_tokens=minimum,
        requested_capacities=requested,
        feasible_capacities=[k for k in requested if k >= minimum],
        skipped_capacities=[k for k in requested if k < minimum],
        witness=witness,
        policy="skip_infeasible_pool_for_all_policies_keep_questions_and_budgets",
    )


def run_c3_kv_factorial(
    cell: CellDataset,
    hw: HardwareProfile,
    out_dir: Path,
    kv_capacities: Sequence[int] = (16384, 24576, 32768, 46080),
    load_scale: Optional[float] = None,
    order_seeds: Sequence[int] = (0, 1, 2, 3, 4),
    rotation: int = 0,
    max_requests: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[dict]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    capacity_plan = plan_c3_kv_capacities(cell, hw, kv_capacities, order_seeds, rotation, max_requests)
    _write_json(out_dir / "c3_capacity_plan.json", capacity_plan)
    pd.DataFrame([
        dict(kv_capacity_tokens=k, feasible=k >= capacity_plan["minimum_safe_kv_tokens"], minimum_safe_kv_tokens=capacity_plan["minimum_safe_kv_tokens"])
        for k in capacity_plan["requested_capacities"]
    ]).to_csv(out_dir / "c3_capacity_preflight.csv", index=False)
    if capacity_plan["skipped_capacities"]:
        print(f"[C3 KV] {cell.cell_name}: skipping infeasible pools {capacity_plan['skipped_capacities']} for ALL policies; minimum safe pool={capacity_plan['minimum_safe_kv_tokens']}; {capacity_plan['witness']}", flush=True)
    if not capacity_plan["feasible_capacities"]:
        raise ValueError(f"{cell.cell_name}: no feasible C3 KV capacity; minimum {capacity_plan['minimum_safe_kv_tokens']}. Set KV_CAPACITIES to include a larger pool; see c3_capacity_plan.json")
    lscale = float(load_scale) if load_scale is not None else float(default_load_profile_for_model(cell.model)["c3_load_scale"])
    slo_s = calibrate_slo_for_cell(cell, hw)
    base_views = [(q, cell.budgets[(i + rotation) % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
    cap_rps = estimate_full_capacity_rps(cell.trajectories, base_views, hw)

    suite: List[Tuple[str, bool, Callable[[], ServingPolicy]]] = [
        ("Full", False, lambda: FullPolicy()),
        ("DEER", False, lambda: DeerPolicy(0.95)),
        ("LASER", False, lambda: ConcurrentLaserPolicy(LaserConfig(load_mode="total"), name="LASER")),
        ("Static-EWMA(2%)", False, lambda: make_static_parex(s_star=0.02, mode="ewma", s_scale=0.05, enable_kv_shedding=False, name="Static-EWMA(s*=0.02)")),
        ("Static-EWMA(2%)", True, lambda: make_static_parex(s_star=0.02, mode="ewma", s_scale=0.05, enable_kv_shedding=True, shed_criterion="risk_density", shed_on_projected_oom=True, name="Static-EWMA(s*=0.02)+Shed")),
        ("ConPAREX", False, lambda: make_conparex(enable_kv_shedding=False, name="ConPAREX(no-shed)")),
        ("ConPAREX", True, lambda: make_conparex(enable_kv_shedding=True, name="ConPAREX")),
        ("Lyapunov", False, lambda: make_lyapunov_parex(V=5.0, slo_e2e_s=slo_s, s_scale=0.05, enable_kv_shedding=False, name="Lyapunov-PAREX(V=5)")),
        ("Lyapunov", True, lambda: make_lyapunov_parex(V=5.0, slo_e2e_s=slo_s, s_scale=0.05, enable_kv_shedding=True, shed_criterion="risk_density", shed_on_projected_oom=True, name="Lyapunov-PAREX(V=5)+Shed")),
    ]

    rows: List[dict] = []
    audits: List[dict] = []
    for kv_cap in capacity_plan["feasible_capacities"]:
        hw_kv = dataclasses.replace(hw, name=f"{hw.name}_kv{kv_cap}", kv_capacity_tokens=int(kv_cap), slo_e2e_s=slo_s)
        sim = EdgeGPUSimulator(cell.trajectories, hw_kv, measure_policy_cpu=False, trace_stride=20)
        for seed in order_seeds:
            wl = build_bursty_wave_workload(
                cell=cell,
                base_capacity_rps=cap_rps * lscale,
                order_seed=seed,
                rotation=rotation,
                arrival_seed=13000 + seed * 43 + kv_cap % 97,
                max_requests=max_requests,
            )
            for ctrl_grp, shed_flag, mk in suite:
                res = sim.run(mk(), wl)
                row = dict(
                    experiment="C3",
                    cell=cell.cell_name,
                    model=cell.model,
                    dataset=cell.dataset,
                    load_mult_vs_full=lscale,
                    kv_capacity_tokens=int(kv_cap),
                    order_seed=int(seed),
                    controller_group=ctrl_grp,
                    shed_enabled=bool(shed_flag),
                    policy=res.policy_name,
                )
                row.update(res.summary)
                rows.append(row)
                aud = _audit_row("C3", f"{cell.cell_name}_kv{kv_cap}_s{seed}", res)
                if aud is not None:
                    audits.append(aud)

    df = _attach_concurrent_full_ratio(pd.DataFrame(rows), ["cell", "kv_capacity_tokens", "order_seed"])
    df.to_csv(out_dir / "c3_kv_factorial.csv", index=False)
    df_mean = df.groupby(["cell", "load_mult_vs_full", "kv_capacity_tokens", "controller_group", "shed_enabled", "policy"], as_index=False).mean(numeric_only=True)
    df_mean.to_csv(out_dir / "c3_kv_factorial_mean.csv", index=False)

    # Automated factorial (+Shed minus no-Shed) delta table
    deltas: List[dict] = []
    for kv_cap, gk in df_mean.groupby("kv_capacity_tokens"):
        for grp_name in ("Static-EWMA(2%)", "ConPAREX", "Lyapunov"):
            r0 = gk[(gk["controller_group"] == grp_name) & (~gk["shed_enabled"])]
            r1 = gk[(gk["controller_group"] == grp_name) & (gk["shed_enabled"])]
            if r0.empty or r1.empty:
                continue
            b, s = r0.iloc[0], r1.iloc[0]
            deltas.append(
                dict(
                    cell=cell.cell_name,
                    kv_capacity_tokens=int(kv_cap),
                    controller_group=grp_name,
                    p95_no_shed_s=float(b["e2e_p95_s"]),
                    p95_shed_s=float(s["e2e_p95_s"]),
                    p95_delta_pct=100.0 * (float(s["e2e_p95_s"]) - float(b["e2e_p95_s"])) / max(1e-6, float(b["e2e_p95_s"])),
                    p99_delta_pct=100.0 * (float(s["e2e_p99_s"]) - float(b["e2e_p99_s"])) / max(1e-6, float(b["e2e_p99_s"])),
                    slo_delta_pp=100.0 * (float(s["slo_attainment"]) - float(b["slo_attainment"])),
                    preemptions_no_shed=float(b["total_preemptions"]),
                    preemptions_shed=float(s["total_preemptions"]),
                    preemptions_delta_pct=100.0 * (float(s["total_preemptions"]) - float(b["total_preemptions"])) / max(1e-6, float(b["total_preemptions"])) if b["total_preemptions"] > 0 else 0.0,
                    shed_exits=float(s["total_kv_shed_exits"]),
                    dis_delta_pp=100.0 * (float(s["disagreement_rate"]) - float(b["disagreement_rate"])),
                    acc_delta_pp=100.0 * (float(s["gold_accuracy"]) - float(b["gold_accuracy"])),
                )
            )
    df_deltas = pd.DataFrame(deltas)
    df_deltas.to_csv(out_dir / "c3_factorial_deltas.csv", index=False)
    # Paired difference-in-differences on the recorded metric scale. These are
    # descriptive interaction estimates, not a preset claim of positive synergy.
    interactions = []
    metrics = ("e2e_p95_s", "slo_attainment", "gold_accuracy", "disagreement_rate")
    for (kv_cap, seed), group in df.groupby(["kv_capacity_tokens", "order_seed"]):
        for controller in ("ConPAREX", "Lyapunov"):
            values = {}
            for ctrl in ("Static-EWMA(2%)", controller):
                for enabled in (False, True):
                    selected = group[(group.controller_group == ctrl) & (group.shed_enabled == enabled)]
                    if not selected.empty:
                        values[(ctrl, enabled)] = selected.iloc[0]
            if len(values) != 4:
                continue
            contrast = dict(cell=cell.cell_name, kv_capacity_tokens=int(kv_cap), order_seed=int(seed), controller_group=controller)
            for metric in metrics:
                static_effect = values[("Static-EWMA(2%)", True)][metric] - values[("Static-EWMA(2%)", False)][metric]
                dynamic_effect = values[(controller, True)][metric] - values[(controller, False)][metric]
                contrast[f"interaction_{metric}"] = float(dynamic_effect - static_effect)
            interactions.append(contrast)
    pd.DataFrame(interactions).to_csv(out_dir / "c3_interactions.csv", index=False)
    return df, df_deltas, audits


# ==============================================================================
# C4: Non-Stationary Cross-Domain Distribution Shift
# ==============================================================================
def run_c4_domain_shift(
    cells_by_name: Dict[str, CellDataset],
    hw: HardwareProfile,
    out_dir: Path,
    stage_requests: int = 500,
    order_seeds: Sequence[int] = (0, 1, 2, 3, 4),
    rotation: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[dict]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = list(cells_by_name.keys())
    if len(keys) < 2:
        raise ValueError("C4 requires at least 2 distinct domain cells")

    sample_model = next(iter(cells_by_name.values())).model
    stage_loads = default_load_profile_for_model(sample_model)["c4_stage_loads"]
    k0 = keys[0]
    k1 = keys[1]
    k2 = keys[2] if len(keys) >= 3 else keys[0]
    stage_spec = [
        (f"stage1_{k0}", cells_by_name[k0], stage_requests, stage_loads[0]),
        (f"stage2_{k1}", cells_by_name[k1], stage_requests, stage_loads[1]),
        (f"stage3_{k2}", cells_by_name[k2], stage_requests, stage_loads[2]),
        (f"stage4_{k0}_return", cells_by_name[k0], stage_requests, stage_loads[3]),
    ]

    slo_s = float(np.median([calibrate_slo_for_cell(c, hw) for c in cells_by_name.values()]))
    hw_run = dataclasses.replace(hw, slo_e2e_s=slo_s)

    makers: List[Callable[[], ServingPolicy]] = [
        lambda: FullPolicy(),
        lambda: DeerPolicy(0.95),
        lambda: ConcurrentLaserPolicy(LaserConfig(load_mode="total"), name="LASER"),
        lambda: make_static_parex(s_star=0.02, mode="freeze", freeze_after=200, name="Static-PAREX(freeze200)"),
        lambda: make_static_parex(s_star=0.02, mode="continual", freeze_after=None, name="Static-PAREX(continual)"),
        lambda: make_static_parex(s_star=0.02, mode="ewma", s_scale=0.05, enable_kv_shedding=False, name="Static-EWMA(s*=0.02)"),
        lambda: make_conparex(predictor_mode="freeze", enable_kv_shedding=True, name="ConPAREX(freeze200)"),
        lambda: make_conparex(predictor_mode="continual", enable_kv_shedding=True, name="ConPAREX(continual)"),
        lambda: make_conparex(predictor_mode="ewma", enable_kv_shedding=False, name="ConPAREX(no-shed)"),
        lambda: make_conparex(predictor_mode="ewma", enable_kv_shedding=True, name="ConPAREX"),
        lambda: make_conparex(predictor_mode="ewma", enable_kv_shedding=True, controller_kind="decreasing", name="ConPAREX(dec-eta)"),
        lambda: make_lyapunov_parex(V=5.0, slo_e2e_s=slo_s, s_scale=0.05, enable_kv_shedding=True, name="Lyapunov-PAREX(V=5)+Shed"),
    ]

    overall_rows: List[dict] = []
    stage_rows: List[dict] = []
    audits: List[dict] = []

    for seed in order_seeds:
        merged_trajs, wl = build_cross_domain_shift_workload(
            cells_in_order=stage_spec,
            hw=hw_run,
            order_seed=seed,
            rotation=rotation,
            arrival_seed=14000 + seed * 41,
        )
        sim = EdgeGPUSimulator(merged_trajs, hw_run, measure_policy_cpu=True, trace_stride=10)
        for mk in makers:
            res = sim.run(mk(), wl)
            row = dict(experiment="C4", model=sample_model, hardware=hw_run.name, order_seed=int(seed), policy=res.policy_name)
            row.update(res.summary)
            overall_rows.append(row)
            aud = _audit_row("C4", f"{sample_model}_shift_s{seed}", res)
            if aud is not None:
                audits.append(aud)

            df_o = pd.DataFrame([dataclasses.asdict(o) for o in res.outcomes])
            for st_name, grp in df_o.groupby("regime", sort=False):
                stage_rows.append(
                    dict(
                        experiment="C4",
                        model=sample_model,
                        order_seed=int(seed),
                        policy=res.policy_name,
                        stage=st_name,
                        n=int(len(grp)),
                        disagreement_rate=float(grp["disagreement"].mean()),
                        gold_accuracy=float(grp["gold_correct"].mean()),
                        delta_gold_accuracy=float((grp["gold_correct"] - grp["ref_correct"]).mean()),
                        e2e_mean_s=float(grp["e2e_latency_s"].mean()),
                        e2e_p95_s=float(grp["e2e_latency_s"].quantile(0.95)),
                        slo_attainment=float(grp["slo_met"].mean()),
                        total_preemptions=float(grp["preemptions"].sum()),
                        total_kv_shed_exits=float(grp["shed_exit"].sum()),
                        mean_s_star=float(grp.loc[grp["q_valid_gate"], "s_star_complete"].mean()) if grp["q_valid_gate"].any() else float("nan"),
                        mean_q_feedback=float(grp.loc[grp["q_valid_gate"], "q_feedback"].mean()) if grp["q_valid_gate"].any() else float("nan"),
                        generated_token_ratio_vs_ref=float(grp["generated_tokens"].sum() / max(1.0, grp["ref_tokens"].sum())),
                    )
                )

    df_all = _attach_concurrent_full_ratio(pd.DataFrame(overall_rows), ["model", "order_seed"])
    df_stage = pd.DataFrame(stage_rows)
    df_all.to_csv(out_dir / "c4_domain_shift_overall.csv", index=False)
    df_all.groupby(["model", "policy"], as_index=False).mean(numeric_only=True).to_csv(out_dir / "c4_domain_shift_overall_mean.csv", index=False)
    df_stage.to_csv(out_dir / "c4_domain_shift_by_stage.csv", index=False)
    return df_all, df_stage, audits


# ==============================================================================
# C5: Concurrency & Delayed-Feedback Gain Stability Audit (Theorems 1 & 2)
# ==============================================================================
def run_c5_gain_and_theorems(
    cell: CellDataset,
    hw: HardwareProfile,
    out_dir: Path,
    gain_grid: Sequence[float] = (0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
    concurrency_grid: Sequence[int] = (1, 4, 8, 16),
    order_seeds: Sequence[int] = (0, 1, 2, 3, 4),
    rotations: Sequence[int] = (0, 1, 2),
    load_scale: Optional[float] = None,
    max_requests: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[dict]]:
    """Part A: effective gain g = eta / s0 sweep vs dec-eta. Part B: concurrency C_max sweep at g=1.0 vs g=5.0."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lscale = float(load_scale) if load_scale is not None else float(default_load_profile_for_model(cell.model)["c5_load_scale"])
    slo_s = calibrate_slo_for_cell(cell, hw)
    hw_run = dataclasses.replace(hw, slo_e2e_s=slo_s)

    # Part A: gain sweep across all seeds x rotations
    sim = EdgeGPUSimulator(cell.trajectories, hw_run, measure_policy_cpu=False, trace_stride=20)
    gain_rows: List[dict] = []
    audits: List[dict] = []

    for seed in order_seeds:
        for rot in rotations:
            base_views = [(q, cell.budgets[(i + rot) % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
            cap_rps = estimate_full_capacity_rps(cell.trajectories, base_views, hw_run)
            wl = build_bursty_wave_workload(
                cell=cell,
                base_capacity_rps=cap_rps * lscale,
                order_seed=seed,
                rotation=rot,
                arrival_seed=15000 + seed * 53 + rot * 7,
                max_requests=max_requests,
            )
            configs = [(f"const_g_{g:g}", "active", float(g)) for g in gain_grid] + [
                ("dec_g_1.0", "decreasing", 1.0),
                ("dec_g_5.0", "decreasing", 5.0),
            ]
            for tag, kind, g_val in configs:
                # Implement gain g = eta / s_scale via s_scale = 0.05, eta = 0.05 * g
                pol = make_conparex(
                    eta=0.05 * g_val,
                    s_scale=0.05,
                    controller_kind=kind,
                    enable_kv_shedding=True,
                    name=f"ConPAREX({tag})",
                )
                res = sim.run(pol, wl)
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

                aud = _audit_row("C5_gain", f"{cell.cell_name}_{tag}_s{seed}_r{rot}", res)
                if aud is not None:
                    audits.append(aud)
                row = dict(
                    experiment="C5_gain",
                    cell=cell.cell_name,
                    controller_tag=tag,
                    controller_kind=kind,
                    effective_gain=float(g_val),
                    order_seed=int(seed),
                    rotation=int(rot),
                    path_variation_log_s=float(pol.scheduler.path_variation_log_s) if pol.scheduler is not None else 0.0,
                    tracking_mae_w50=track_mae,
                    tracking_p95_w50=track_p95,
                    thm1_bound_ok=bool(aud["bound_satisfied"]) if aud else True,
                    thm1_barrier_ok=bool(aud["barrier_satisfied"]) if aud else True,
                    thm1_overshoot=float(aud["empirical_overshoot"]) if aud else float("nan"),
                    thm1_slack=float(aud["theoretical_slack"]) if aud else float("nan"),
                    thm1_identity_res=float(aud["identity_residual"]) if aud else float("nan"),
                )
                row.update(res.summary)
                gain_rows.append(row)

    df_gain = pd.DataFrame(gain_rows)
    df_gain.to_csv(out_dir / "c5_gain_stability.csv", index=False)
    df_gain.groupby(["cell", "controller_tag", "controller_kind", "effective_gain"], as_index=False).mean(numeric_only=True).to_csv(
        out_dir / "c5_gain_stability_mean.csv", index=False
    )

    # Part B: Concurrency C_max scaling at stabilized g=1.0 vs over-gained g=5.0 (rotation 0)
    conc_rows: List[dict] = []
    for c_cap in concurrency_grid:
        hw_c = dataclasses.replace(hw_run, name=f"{hw_run.name}_c{c_cap}", max_batch_size=int(c_cap))
        base_views = [(q, cell.budgets[i % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
        cap_c = estimate_full_capacity_rps(cell.trajectories, base_views, hw_c)
        cap_reference = estimate_full_capacity_rps(cell.trajectories, base_views, hw_run)
        sim_c = EdgeGPUSimulator(cell.trajectories, hw_c, measure_policy_cpu=False, trace_stride=20)
        for seed in order_seeds:
            wl = build_bursty_wave_workload(
                cell=cell,
                base_capacity_rps=cap_reference * lscale,
                order_seed=seed,
                rotation=0,
                arrival_seed=15500 + seed * 59,
                max_requests=max_requests,
            )
            for g_val in (1.0, 5.0):
                pol = make_conparex(
                    eta=0.05 * g_val,
                    s_scale=0.05,
                    enable_kv_shedding=True,
                    name=f"ConPAREX(g={g_val:g})",
                )
                res = sim_c.run(pol, wl)
                aud = _audit_row("C5_conc", f"{cell.cell_name}_c{c_cap}_g{g_val:g}_s{seed}", res)
                if aud is not None:
                    audits.append(aud)
                row = dict(
                    experiment="C5_conc",
                    cell=cell.cell_name,
                    max_batch_size=int(c_cap),
                    full_cap_rps_at_concurrency=float(cap_c),
                    full_cap_rps_reference=float(cap_reference),
                    arrival_profile_scale=float(lscale),
                    wait_high=16.0,
                    effective_gain=float(g_val),
                    order_seed=int(seed),
                    policy=res.policy_name,
                    thm1_bound_ok=bool(aud["bound_satisfied"]) if aud else True,
                    thm1_overshoot=float(aud["empirical_overshoot"]) if aud else float("nan"),
                    thm1_slack=float(aud["theoretical_slack"]) if aud else float("nan"),
                )
                row.update(res.summary)
                conc_rows.append(row)

    df_conc = pd.DataFrame(conc_rows)
    df_conc.to_csv(out_dir / "c5_concurrency_scaling.csv", index=False)
    return df_gain, df_conc, audits


# ==============================================================================
# C6: Single-Knob Risk-Ceiling Sensitivity (s_max sweep vs Lyapunov V sweep)
# ==============================================================================
def run_c6_smax_sensitivity(
    cell: CellDataset,
    hw: HardwareProfile,
    out_dir: Path,
    s_max_grid: Sequence[float] = (0.02, 0.04, 0.06, 0.08, 0.10, 0.15),
    V_grid: Sequence[float] = (0.5, 2.0, 5.0, 20.0, 100.0),
    load_scale: Optional[float] = None,
    order_seeds: Sequence[int] = (0, 1, 2, 3, 4),
    rotation: int = 0,
    max_requests: Optional[int] = None,
) -> Tuple[pd.DataFrame, List[dict]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    lscale = float(load_scale) if load_scale is not None else float(default_load_profile_for_model(cell.model)["c6_load_scale"])
    slo_s = calibrate_slo_for_cell(cell, hw)
    hw_run = dataclasses.replace(hw, slo_e2e_s=slo_s)
    base_views = [(q, cell.budgets[(i + rotation) % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
    cap_rps = estimate_full_capacity_rps(cell.trajectories, base_views, hw_run)
    sim = EdgeGPUSimulator(cell.trajectories, hw_run, measure_policy_cpu=False, trace_stride=20)

    rows: List[dict] = []
    audits: List[dict] = []

    for seed in order_seeds:
        wl = build_bursty_wave_workload(
            cell=cell,
            base_capacity_rps=cap_rps * lscale,
            order_seed=seed,
            rotation=rotation,
            arrival_seed=16000 + seed * 61,
            max_requests=max_requests,
        )
        # References
        for ref_pol in (
            FullPolicy(),
            DeerPolicy(0.95),
            ConcurrentLaserPolicy(LaserConfig(load_mode="total"), name="LASER"),
            make_static_parex(s_star=0.02, mode="ewma", s_scale=0.05, enable_kv_shedding=False, name="Static-EWMA(s*=0.02)"),
        ):
            res = sim.run(ref_pol, wl)
            row = dict(experiment="C6", cell=cell.cell_name, hardware=hw_run.name, family="baseline", knob=float("nan"), order_seed=int(seed), policy=res.policy_name)
            row.update(res.summary)
            rows.append(row)
            aud = _audit_row("C6", f"{cell.cell_name}_ref_s{seed}", res)
            if aud is not None:
                audits.append(aud)

        # ConPAREX s_max sweep (clean single-knob control!)
        for smax in s_max_grid:
            pol = make_conparex(s_min=0.01, s_max=float(smax), enable_kv_shedding=True, name=f"ConPAREX(s_max={smax:g})")
            res = sim.run(pol, wl)
            row = dict(experiment="C6", cell=cell.cell_name, hardware=hw_run.name, family="conparex_smax", knob=float(smax), order_seed=int(seed), policy=res.policy_name)
            row.update(res.summary)
            rows.append(row)
            aud = _audit_row("C6", f"{cell.cell_name}_smax{smax:g}_s{seed}", res)
            if aud is not None:
                audits.append(aud)

        # Lyapunov V sweep comparator
        for V in V_grid:
            pol = make_lyapunov_parex(V=float(V), slo_e2e_s=slo_s, s_scale=0.05, enable_kv_shedding=True, name=f"Lyapunov-PAREX(V={V:g})+Shed")
            res = sim.run(pol, wl)
            row = dict(experiment="C6", cell=cell.cell_name, hardware=hw_run.name, family="lyapunov_V", knob=float(V), order_seed=int(seed), policy=res.policy_name)
            row.update(res.summary)
            rows.append(row)
            aud = _audit_row("C6", f"{cell.cell_name}_V{V:g}_s{seed}", res)
            if aud is not None:
                audits.append(aud)

    df = _attach_concurrent_full_ratio(pd.DataFrame(rows), ["cell", "order_seed"])
    df.to_csv(out_dir / "c6_smax_sensitivity.csv", index=False)
    df.groupby(["cell", "hardware", "family", "knob", "policy"], dropna=False, as_index=False).mean(numeric_only=True).to_csv(
        out_dir / "c6_smax_sensitivity_mean.csv", index=False
    )
    return df, audits


# ==============================================================================
# B0 Ablation: Native Self-Calibrated Initial Threshold (Lemma 1) vs Cold b0=s_min
# ==============================================================================
def run_b0_ablation(
    cell: CellDataset,
    hw: HardwareProfile,
    out_dir: Path,
    horizons: Sequence[Optional[int]] = (200, None),
    order_seeds: Sequence[int] = (0, 1, 2, 3, 4),
    rotation: int = 0,
) -> Tuple[pd.DataFrame, List[dict]]:
    """Evaluate ConPAREX native Laplace-smoothed self-calibrated b0 vs cold b0=s_min.

    Evaluates across both short edge-restart horizons (e.g. N=200, matching live GPU streams)
    and full-stream horizons under both default and tight KV capacities, recording first-half
    transient metrics alongside full-stream metrics.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    prof = default_load_profile_for_model(cell.model)
    lscale = float(max(prof["c2_bursty_scales"]))
    slo_s = calibrate_slo_for_cell(cell, hw)
    base_views = [(q, cell.budgets[(i + rotation) % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
    cap_rps = estimate_full_capacity_rps(cell.trajectories, base_views, hw)

    # Include default KV pool plus one feasible tight-KV pool
    tight_candidates = (16384, 20480, 24576)
    plan = plan_c3_kv_capacities(cell, hw, list(tight_candidates) + [hw.kv_capacity_tokens], order_seeds, rotation)
    tight_kv = next((k for k in tight_candidates if k in plan["feasible_capacities"] and k < hw.kv_capacity_tokens), None)
    kv_list: List[Tuple[str, int]] = [("default_kv", int(hw.kv_capacity_tokens))]
    if tight_kv is not None:
        kv_list.append((f"tight_kv_{tight_kv}", int(tight_kv)))

    makers: List[Callable[[], ServingPolicy]] = [
        lambda: FullPolicy(),
        lambda: DeerPolicy(0.95),
        lambda: ConcurrentLaserPolicy(LaserConfig(load_mode="total"), name="LASER"),
        lambda: make_static_parex(s_star=0.02, mode="ewma", s_scale=0.05, enable_kv_shedding=True, name="Static-EWMA(s*=0.02)+Shed"),
        lambda: make_conparex(enable_kv_shedding=True, self_calibrate_b0=False, name="ConPAREX(cold-b0)"),
        lambda: make_conparex(enable_kv_shedding=True, self_calibrate_b0=True, name="ConPAREX"),
    ]

    rows: List[dict] = []
    audits: List[dict] = []
    for kv_tag, kv_cap in kv_list:
        hw_run = dataclasses.replace(hw, name=f"{hw.name}_{kv_tag}", kv_capacity_tokens=int(kv_cap), slo_e2e_s=slo_s)
        sim = EdgeGPUSimulator(cell.trajectories, hw_run, measure_policy_cpu=False, trace_stride=20)
        for max_req in horizons:
            h_label = f"N{max_req}" if max_req is not None else f"full_N{len(cell.test_qids)}"
            for seed in order_seeds:
                wl = build_bursty_wave_workload(
                    cell=cell,
                    base_capacity_rps=cap_rps * lscale,
                    order_seed=seed,
                    rotation=rotation,
                    arrival_seed=17000 + seed * 67 + (0 if max_req is None else int(max_req)) + (kv_cap % 97),
                    max_requests=max_req,
                )
                for mk in makers:
                    pol = mk()
                    res = sim.run(pol, wl)
                    outs = res.outcomes
                    half = max(1, len(outs) // 2)
                    first_h, second_h = outs[:half], outs[half:]
                    row = dict(
                        experiment="B0_ABL",
                        cell=cell.cell_name,
                        model=cell.model,
                        dataset=cell.dataset,
                        kv_regime=kv_tag,
                        kv_capacity_tokens=int(kv_cap),
                        horizon=h_label,
                        load_mult_vs_full=float(lscale),
                        order_seed=int(seed),
                        policy=res.policy_name,
                        b0_calibrated=float(pol.b0_calibrated) if getattr(pol, "b0_calibrated", None) is not None else float("nan"),
                        first_half_p95_s=float(np.quantile([o.e2e_latency_s for o in first_h], 0.95)),
                        first_half_slo=float(np.mean([o.slo_met for o in first_h])),
                        first_half_early_rate=float(np.mean([o.early for o in first_h])),
                        second_half_p95_s=float(np.quantile([o.e2e_latency_s for o in second_h], 0.95)) if second_h else float("nan"),
                        second_half_slo=float(np.mean([o.slo_met for o in second_h])) if second_h else float("nan"),
                    )
                    row.update(res.summary)
                    rows.append(row)
                    aud = _audit_row("B0_ABL", f"{cell.cell_name}_{kv_tag}_{h_label}_s{seed}", res)
                    if aud is not None:
                        audits.append(aud)

    df = _attach_concurrent_full_ratio(pd.DataFrame(rows), ["cell", "kv_regime", "horizon", "order_seed"])
    df.to_csv(out_dir / "b0_ablation.csv", index=False)
    df_mean = df.groupby(["cell", "model", "dataset", "kv_regime", "kv_capacity_tokens", "horizon", "policy"], as_index=False).mean(numeric_only=True)
    df_mean.to_csv(out_dir / "b0_ablation_mean.csv", index=False)

    # Paired delta table: ConPAREX (native self-calibrated b0) minus ConPAREX(cold-b0)
    deltas: List[dict] = []
    for (kv_tag, h_lbl), grp in df_mean.groupby(["kv_regime", "horizon"]):
        r_cold = grp[grp["policy"] == "ConPAREX(cold-b0)"]
        r_warm = grp[grp["policy"] == "ConPAREX"]
        if r_cold.empty or r_warm.empty:
            continue
        c, w = r_cold.iloc[0], r_warm.iloc[0]
        deltas.append(
            dict(
                cell=cell.cell_name,
                kv_regime=kv_tag,
                horizon=h_lbl,
                b0_calibrated_mean=float(w["b0_calibrated"]),
                p95_cold_s=float(c["e2e_p95_s"]),
                p95_warm_s=float(w["e2e_p95_s"]),
                p95_delta_pct=100.0 * (float(w["e2e_p95_s"]) - float(c["e2e_p95_s"])) / max(1e-6, float(c["e2e_p95_s"])),
                first_half_p95_delta_pct=100.0 * (float(w["first_half_p95_s"]) - float(c["first_half_p95_s"])) / max(1e-6, float(c["first_half_p95_s"])),
                slo_delta_pp=100.0 * (float(w["slo_attainment"]) - float(c["slo_attainment"])),
                first_half_slo_delta_pp=100.0 * (float(w["first_half_slo"]) - float(c["first_half_slo"])),
                dis_delta_pp=100.0 * (float(w["disagreement_rate"]) - float(c["disagreement_rate"])),
                acc_delta_pp=100.0 * (float(w["gold_accuracy"]) - float(c["gold_accuracy"])),
                preemptions_delta_pct=100.0 * (float(w["total_preemptions"]) - float(c["total_preemptions"])) / max(1e-6, float(c["total_preemptions"])) if c["total_preemptions"] > 0 else 0.0,
            )
        )
    pd.DataFrame(deltas).to_csv(out_dir / "b0_ablation_deltas.csv", index=False)
    return df, audits


def write_conparex_audit(
    out_root: Path,
    audits: List[dict],
    all_summary_dfs: Sequence[pd.DataFrame],
    extra_meta: Optional[dict] = None,
) -> dict:
    """Write dual Theorem-1 + Resource/Timing Conservation audit summary."""
    valid_dfs = [d for d in all_summary_dfs if d is not None and not d.empty]
    total_rows = int(sum(len(d) for d in valid_dfs))
    if total_rows == 0:
        raise ValueError("No ConPAREX experiment rows were produced; check experiment and dataset selection")
    required = ["gpu_conservation_err_s", "timing_conservation_err_s", "total_gpu_busy_s", "e2e_p99_s"]
    for frame in valid_dfs:
        if any(c not in frame.columns for c in required) or not np.isfinite(frame[required].to_numpy(float)).all():
            raise ValueError("Missing or non-finite resource conservation metrics")
    max_gpu_err = max(
        (float(d["gpu_conservation_err_s"].max()) for d in valid_dfs if "gpu_conservation_err_s" in d.columns),
        default=0.0,
    )
    max_time_err = max(
        (float(d["timing_conservation_err_s"].max()) for d in valid_dfs if "timing_conservation_err_s" in d.columns),
        default=0.0,
    )
    # Float64 summation error scales with simulated time; retain the raw errors
    # and publish both tolerances rather than masking failures with NaNs.
    atol, rtol = 1e-8, 1e-12
    conservation_ok = all(
        bool((d["gpu_conservation_err_s"] <= atol + rtol * d["total_gpu_busy_s"].abs()).all())
        and bool((d["timing_conservation_err_s"] <= atol + rtol * d["e2e_p99_s"].abs()).all())
        for d in valid_dfs
    )

    meta = dict(
        suite="ConPAREX_C1_C6",
        total_summary_rows=total_rows,
        max_gpu_conservation_err_s=max_gpu_err,
        max_timing_conservation_err_s=max_time_err,
        resource_conservation_passed=conservation_ok,
        conservation_atol_s=atol,
        conservation_rtol=rtol,
        nonempty_controller_audits=sum(int(a.get("n_updates", 0)) > 0 for a in audits),
        **(extra_meta or {}),
    )
    manifest = write_audit_manifest(out_root, audits, extra_meta=meta)
    manifest["theorem1_all_passed"] = bool(manifest["theorem1_all_passed"] and meta["nonempty_controller_audits"] > 0)
    _write_json(out_root / "theorem_audit_summary.json", manifest)
    _write_json(out_root / "conparex_audit_summary.json", manifest)
    return manifest


def run_conparex_synthetic_smoke(out_dir: Path, hw: Optional[HardwareProfile] = None) -> dict:
    """Fast local end-to-end synthetic verification of ALL ConPAREX C1-C6 experiments (explicitly synthetic)."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = hw or HardwareProfile()

    c_easy = generate_synthetic_cell(n_questions=150, domain="synthetic_easy", seed=11, difficulty_shift=-0.4, mean_natural_tokens=2000.0)
    c_hard = generate_synthetic_cell(n_questions=150, domain="synthetic_hard", seed=22, difficulty_shift=0.6, mean_natural_tokens=3800.0)
    c_mid = generate_synthetic_cell(n_questions=150, domain="synthetic_mid", seed=33, difficulty_shift=0.1, mean_natural_tokens=2900.0)

    audits: List[dict] = []
    dfs: List[pd.DataFrame] = []

    d1, a1 = run_c1_capacity_sweep(c_mid, hw, out_dir / "C1", load_multipliers=(0.5, 1.0, 1.4), order_seeds=(0,), max_requests=110)
    dfs.append(d1); audits.extend(a1)

    d2, _, a2 = run_c2_bursty_pareto(c_mid, hw, out_dir / "C2", bursty_scales=(1.0,), mmbp_scale=1.0, order_seeds=(0,), max_requests=120)
    dfs.append(d2); audits.extend(a2)

    d3, _, a3 = run_c3_kv_factorial(c_hard, hw, out_dir / "C3", kv_capacities=(16384, 32768), load_scale=1.0, order_seeds=(0,), max_requests=110)
    dfs.append(d3); audits.extend(a3)

    d4, _, a4 = run_c4_domain_shift({"easy": c_easy, "hard": c_hard, "mid": c_mid}, hw, out_dir / "C4", stage_requests=90, order_seeds=(0,))
    dfs.append(d4); audits.extend(a4)

    d5g, d5c, a5 = run_c5_gain_and_theorems(
        c_mid, hw, out_dir / "C5", gain_grid=(0.5, 1.0, 5.0), concurrency_grid=(1, 8), order_seeds=(0,), rotations=(0,), max_requests=110
    )
    dfs.extend([d5g, d5c]); audits.extend(a5)

    d6, a6 = run_c6_smax_sensitivity(
        c_mid, hw, out_dir / "C6", s_max_grid=(0.03, 0.06, 0.10), V_grid=(1.0, 5.0, 25.0), order_seeds=(0,), max_requests=110
    )
    dfs.append(d6); audits.extend(a6)

    return write_conparex_audit(out_dir, audits, dfs, extra_meta=dict(data_kind="synthetic_smoke_only"))
