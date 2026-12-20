"""Targeted Go/No-Go Recheck Suite: Static-EWMA sweep, SimpleLoadRule, and Decoupled KV Shedding.

Directly answers the three decisive questions after fixing simulator preemption resume & conservation:
  1. Does any dynamic outer loop (SimpleLoadRule or Lyapunov) beat the Static-PAREX(EWMA) sweep frontier
     at matched actual disagreement / gold accuracy?
  2. How much genuine latency/SLO/preemption benefit comes specifically from Risk-Safe Graceful KV Shedding
     when attached independently to Static-PAREX(EWMA), SimpleLoadRule, and Lyapunov-PAREX (2x3 factorial)?
  3. After stabilizing the concurrent inner-loop gain (eta/s0 = 1.0 instead of 5.0), does constant eta
     still exhibit the E6 latency reversal against decreasing eta?
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .baselines import (
    ConcurrentLaserPolicy,
    DeerPolicy,
    FullPolicy,
    LaserConfig,
    ServingPolicy,
    make_lyapunov_parex,
    make_simple_load_parex,
    make_static_parex,
)
from .experiments import calibrate_slo_for_cell, write_audit_manifest
from .simulator import EdgeGPUSimulator, SimulationResult
from .store_adapter import CellDataset
from .types import HardwareProfile
from .workloads import build_bursty_wave_workload, estimate_full_capacity_rps

STATIC_EWMA_GRID = (0.01, 0.02, 0.03, 0.04, 0.06, 0.08)


def _attach_concurrent_full_ratio(df: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    """Compute exact `gpu_time_ratio_vs_concurrent_full` against paired concurrent Full on identical traffic."""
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


def _recheck_policy_suite(
    slo_s: float,
    V: float = 5.0,
    static_grid: Sequence[float] = STATIC_EWMA_GRID,
) -> List[Tuple[str, str, bool, Callable[[], ServingPolicy]]]:
    """Return list of (family, controller_group, shed_enabled, factory)."""
    suite: List[Tuple[str, str, bool, Callable[[], ServingPolicy]]] = [
        ("baseline", "Full", False, lambda: FullPolicy()),
        ("baseline", "DEER", False, lambda: DeerPolicy(0.95)),
        ("baseline", "LASER", False, lambda: ConcurrentLaserPolicy(LaserConfig(load_mode="total"), name="LASER")),
        (
            "static_freeze",
            "Static-freeze",
            False,
            lambda: make_static_parex(s_star=0.02, mode="freeze", freeze_after=200, name="Static-PAREX(freeze200,s*=0.02)"),
        ),
    ]
    for s in static_grid:
        s_val = float(s)
        suite.append(
            (
                "static_ewma_sweep",
                "Static-EWMA",
                False,
                lambda sv=s_val: make_static_parex(
                    s_star=sv,
                    mode="ewma",
                    forget_gamma=0.995,
                    eta=0.05,
                    s_scale=max(sv, 0.05),
                    enable_kv_shedding=False,
                    name=f"Static-EWMA(s*={sv:g})",
                ),
            )
        )
    for s_shed in (0.02, 0.04):
        suite.append(
            (
                "static_ewma_shed",
                "Static-EWMA",
                True,
                lambda sv=s_shed: make_static_parex(
                    s_star=sv,
                    mode="ewma",
                    forget_gamma=0.995,
                    eta=0.05,
                    s_scale=max(sv, 0.05),
                    enable_kv_shedding=True,
                    name=f"Static-EWMA(s*={sv:g})+Shed",
                ),
            )
        )
    suite.extend(
        [
            (
                "simple_load",
                "SimpleLoad",
                False,
                lambda: make_simple_load_parex(
                    s_min=0.01, s_max=0.10, eta=0.05, s_scale=0.05, enable_kv_shedding=False, name="SimpleLoad-PAREX"
                ),
            ),
            (
                "simple_load_shed",
                "SimpleLoad",
                True,
                lambda: make_simple_load_parex(
                    s_min=0.01, s_max=0.10, eta=0.05, s_scale=0.05, enable_kv_shedding=True, name="SimpleLoad-PAREX+Shed"
                ),
            ),
            (
                "lyapunov",
                "Lyapunov",
                False,
                lambda: make_lyapunov_parex(
                    V=V,
                    slo_e2e_s=slo_s,
                    eta=0.05,
                    s_scale=0.05,
                    enable_kv_shedding=False,
                    name=f"Lyapunov-PAREX(V={V:g})",
                ),
            ),
            (
                "lyapunov_shed",
                "Lyapunov",
                True,
                lambda: make_lyapunov_parex(
                    V=V,
                    slo_e2e_s=slo_s,
                    eta=0.05,
                    s_scale=0.05,
                    enable_kv_shedding=True,
                    name=f"Lyapunov-PAREX(V={V:g})+Shed",
                ),
            ),
            (
                "lyapunov_dec_eta",
                "Lyapunov-dec",
                True,
                lambda: make_lyapunov_parex(
                    V=V,
                    slo_e2e_s=slo_s,
                    eta=0.05,
                    s_scale=0.05,
                    enable_kv_shedding=True,
                    controller_kind="decreasing",
                    name=f"Lyapunov-PAREX(V={V:g},dec-eta)+Shed",
                ),
            ),
        ]
    )
    return suite


def _factorial_kv_suite(slo_s: float, V: float = 5.0) -> List[Tuple[str, bool, Callable[[], ServingPolicy]]]:
    """Clean 2x3 factorial: {Static-EWMA(2%), SimpleLoad, Lyapunov} x {no-shed, +Shed} + references."""
    return [
        ("Full", False, lambda: FullPolicy()),
        ("DEER", False, lambda: DeerPolicy(0.95)),
        ("LASER", False, lambda: ConcurrentLaserPolicy(LaserConfig(load_mode="total"), name="LASER")),
        (
            "Static-EWMA(2%)",
            False,
            lambda: make_static_parex(
                s_star=0.02, mode="ewma", eta=0.05, s_scale=0.05, enable_kv_shedding=False, name="Static-EWMA(s*=0.02)"
            ),
        ),
        (
            "Static-EWMA(2%)",
            True,
            lambda: make_static_parex(
                s_star=0.02, mode="ewma", eta=0.05, s_scale=0.05, enable_kv_shedding=True, name="Static-EWMA(s*=0.02)+Shed"
            ),
        ),
        (
            "SimpleLoad",
            False,
            lambda: make_simple_load_parex(eta=0.05, s_scale=0.05, enable_kv_shedding=False, name="SimpleLoad-PAREX"),
        ),
        (
            "SimpleLoad",
            True,
            lambda: make_simple_load_parex(eta=0.05, s_scale=0.05, enable_kv_shedding=True, name="SimpleLoad-PAREX+Shed"),
        ),
        (
            "Lyapunov",
            False,
            lambda: make_lyapunov_parex(
                V=V, slo_e2e_s=slo_s, eta=0.05, s_scale=0.05, enable_kv_shedding=False, name=f"Lyapunov-PAREX(V={V:g})"
            ),
        ),
        (
            "Lyapunov",
            True,
            lambda: make_lyapunov_parex(
                V=V, slo_e2e_s=slo_s, eta=0.05, s_scale=0.05, enable_kv_shedding=True, name=f"Lyapunov-PAREX(V={V:g})+Shed"
            ),
        ),
    ]


def run_cell_recheck(
    cell: CellDataset,
    hw: HardwareProfile,
    out_dir: Path,
    order_seeds: Sequence[int] = (0, 1, 2, 3, 4),
    load_scales: Sequence[float] = (1.0,),
    kv_capacities: Sequence[int] = (16384, 32768, 46080),
    rotation: int = 0,
    max_requests: Optional[int] = None,
    V: float = 5.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[dict]]:
    """Run Block R1 (Pareto frontier vs Static-EWMA & SimpleLoad) + Block R2 (2x3 KV shedding factorial)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slo_s = calibrate_slo_for_cell(cell, hw)
    hw_base = dataclasses.replace(hw, slo_e2e_s=slo_s)
    base_views = [(q, cell.budgets[(i + rotation) % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
    cap_rps = estimate_full_capacity_rps(cell.trajectories, base_views, hw_base)

    r1_rows: List[dict] = []
    r2_rows: List[dict] = []
    audits: List[dict] = []

    # ---- Block R1: Bursty Wave Pareto Frontier (at each requested load_scale of Full capacity) ----
    sim_r1 = EdgeGPUSimulator(cell.trajectories, hw_base, measure_policy_cpu=False, trace_stride=10)
    suite_r1 = _recheck_policy_suite(slo_s=slo_s, V=V)

    for lscale in load_scales:
        for seed in order_seeds:
            workload = build_bursty_wave_workload(
                cell=cell,
                base_capacity_rps=cap_rps * float(lscale),
                order_seed=seed,
                rotation=rotation,
                arrival_seed=7000 + seed * 37 + int(round(lscale * 100)),
                max_requests=max_requests,
            )
            for fam, ctrl_grp, shed_flag, mk in suite_r1:
                pol = mk()
                res = sim_r1.run(pol, workload)
                row = dict(
                    block="R1_pareto",
                    cell=cell.cell_name,
                    model=cell.model,
                    dataset=cell.dataset,
                    hardware=hw_base.name,
                    load_scale=float(lscale),
                    full_cap_rps=float(cap_rps),
                    order_seed=int(seed),
                    family=fam,
                    controller_group=ctrl_grp,
                    shed_enabled=bool(shed_flag),
                    policy=res.policy_name,
                )
                row.update(res.summary)
                r1_rows.append(row)
                if res.theorem1_audit is not None:
                    aud = dict(
                        experiment="R1_pareto",
                        label=f"{cell.cell_name}_ls{lscale:g}_s{seed}",
                        policy=res.policy_name,
                        hardware=hw_base.name,
                        gpu_conservation_err_s=res.summary["gpu_conservation_err_s"],
                        timing_conservation_err_s=res.summary["timing_conservation_err_s"],
                    )
                    aud.update(res.theorem1_audit)
                    audits.append(aud)

    df_r1 = _attach_concurrent_full_ratio(pd.DataFrame(r1_rows), ["cell", "load_scale", "order_seed"])
    df_r1.to_csv(out_dir / "recheck_r1_pareto.csv", index=False)

    # ---- Block R2: 2x3 Decoupled KV Shedding Factorial under Tight KV Memory ----
    # Use the highest load_scale (so Qwen-MATH is actually congested if 2.5x was requested!)
    r2_lscale = float(max(load_scales))
    suite_r2 = _factorial_kv_suite(slo_s=slo_s, V=V)
    for kv_cap in kv_capacities:
        hw_kv = dataclasses.replace(hw_base, name=f"{hw_base.name}_kv{kv_cap}", kv_capacity_tokens=int(kv_cap))
        sim_r2 = EdgeGPUSimulator(cell.trajectories, hw_kv, measure_policy_cpu=False, trace_stride=10)
        for seed in order_seeds:
            workload = build_bursty_wave_workload(
                cell=cell,
                base_capacity_rps=cap_rps * r2_lscale,
                order_seed=seed,
                rotation=rotation,
                arrival_seed=8000 + seed * 43 + kv_cap % 97,
                max_requests=max_requests,
            )
            for ctrl_grp, shed_flag, mk in suite_r2:
                pol = mk()
                res = sim_r2.run(pol, workload)
                row = dict(
                    block="R2_kv_factorial",
                    cell=cell.cell_name,
                    model=cell.model,
                    dataset=cell.dataset,
                    load_scale=r2_lscale,
                    kv_capacity_tokens=int(kv_cap),
                    order_seed=int(seed),
                    controller_group=ctrl_grp,
                    shed_enabled=bool(shed_flag),
                    policy=res.policy_name,
                )
                row.update(res.summary)
                r2_rows.append(row)
                if res.theorem1_audit is not None:
                    aud = dict(
                        experiment="R2_kv_factorial",
                        label=f"{cell.cell_name}_kv{kv_cap}_s{seed}",
                        policy=res.policy_name,
                        hardware=hw_kv.name,
                        gpu_conservation_err_s=res.summary["gpu_conservation_err_s"],
                        timing_conservation_err_s=res.summary["timing_conservation_err_s"],
                    )
                    aud.update(res.theorem1_audit)
                    audits.append(aud)

    df_r2 = _attach_concurrent_full_ratio(pd.DataFrame(r2_rows), ["cell", "kv_capacity_tokens", "order_seed"])
    df_r2.to_csv(out_dir / "recheck_r2_kv_factorial.csv", index=False)

    # Save concise mean-across-seeds summary tables for rapid human reading
    r1_mean = (
        df_r1.groupby(["cell", "load_scale", "family", "controller_group", "shed_enabled", "policy"], as_index=False)
        .mean(numeric_only=True)
        .sort_values(["load_scale", "family", "disagreement_rate"])
    )
    r1_mean.to_csv(out_dir / "recheck_r1_pareto_mean.csv", index=False)

    r2_mean = (
        df_r2.groupby(["cell", "load_scale", "kv_capacity_tokens", "controller_group", "shed_enabled", "policy"], as_index=False)
        .mean(numeric_only=True)
        .sort_values(["kv_capacity_tokens", "controller_group", "shed_enabled"])
    )
    r2_mean.to_csv(out_dir / "recheck_r2_kv_factorial_mean.csv", index=False)

    plot_recheck_cell(df_r1, df_r2, out_dir / "figures", cell.cell_name)
    return df_r1, df_r2, audits


def plot_recheck_cell(df_r1: pd.DataFrame, df_r2: pd.DataFrame, fig_dir: Path, cell_name: str) -> None:
    """Generate clean Pareto frontier & 2x3 KV-shedding factorial plots for one cell."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pareto frontier per load_scale
    if not df_r1.empty:
        agg = df_r1.groupby(["load_scale", "family", "policy"], as_index=False).mean(numeric_only=True)
        scales = sorted(agg["load_scale"].unique())
        fig, axes = plt.subplots(len(scales), 2, figsize=(13.2, 4.6 * len(scales)), squeeze=False)
        for row_i, ls in enumerate(scales):
            sub = agg[agg["load_scale"] == ls]
            sw = sub[sub["family"] == "static_ewma_sweep"].sort_values("disagreement_rate")
            others = sub[(sub["family"] != "static_ewma_sweep") & (sub["policy"] != "Full")]

            # Left: Disagreement vs P95 Latency
            ax = axes[row_i, 0]
            ax.plot(100.0 * sw["disagreement_rate"], sw["e2e_p95_s"], "k-o", linewidth=2.2, label="Static-EWMA Sweep (1%-8%)")
            for _, r in others.iterrows():
                mk = "^" if "+Shed" in r["policy"] else ("D" if r["family"] == "baseline" else "s")
                ax.scatter([100.0 * r["disagreement_rate"]], [r["e2e_p95_s"]], s=72, marker=mk, label=r["policy"], zorder=5)
            ax.set_xlabel("Actual Endpoint Disagreement (%)")
            ax.set_ylabel("P95 End-to-End Latency (s)")
            ax.set_title(f"{cell_name} ({ls:g}x Full Cap): Disagreement vs. P95 Latency", fontsize=10)
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=7.2, loc="upper right", ncol=2)

            # Right: Gold Accuracy vs SLO Attainment
            ax2 = axes[row_i, 1]
            ax2.plot(100.0 * sw["slo_attainment"], 100.0 * sw["gold_accuracy"], "k-o", linewidth=2.2, label="Static-EWMA Sweep")
            for _, r in others.iterrows():
                mk = "^" if "+Shed" in r["policy"] else ("D" if r["family"] == "baseline" else "s")
                ax2.scatter([100.0 * r["slo_attainment"]], [100.0 * r["gold_accuracy"]], s=72, marker=mk, label=r["policy"], zorder=5)
            ax2.set_xlabel("SLO Attainment (%)")
            ax2.set_ylabel("Gold Accuracy (%)")
            ax2.set_title(f"{cell_name} ({ls:g}x Full Cap): SLO Attainment vs. Gold Accuracy", fontsize=10)
            ax2.grid(True, alpha=0.25)

        fig.suptitle("Decisive Comparison Against Static-EWMA Frontier & Simple Load Rule (Fixed Simulator)", fontsize=11.5, y=1.01)
        fig.savefig(fig_dir / "fig_recheck_r1_pareto.png", dpi=200, bbox_inches="tight")
        fig.savefig(fig_dir / "fig_recheck_r1_pareto.pdf", bbox_inches="tight")
        plt.close(fig)

    # 2. 2x3 KV Shedding Factorial
    if not df_r2.empty:
        agg2 = df_r2.groupby(["kv_capacity_tokens", "controller_group", "shed_enabled", "policy"], as_index=False).mean(numeric_only=True)
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
        specs = [
            ("total_preemptions", "Preemptions per Stream", "KV Preemptions (Fixed Recompute-Resume)"),
            ("e2e_p95_s", "P95 End-to-End Latency (s)", "P95 Latency Under Tight KV Memory"),
            ("disagreement_rate", "Actual Endpoint Disagreement", "Disagreement Impact of KV Shedding"),
        ]
        for ax, (col, yl, title) in zip(axes, specs):
            for pol, grp in agg2.groupby("policy"):
                if pol == "Full":
                    continue
                grp = grp.sort_values("kv_capacity_tokens")
                ls_style = "-" if "+Shed" in pol else "--"
                lw = 2.2 if "+Shed" in pol else 1.5
                ax.plot(grp["kv_capacity_tokens"] / 1024.0, grp[col], linestyle=ls_style, linewidth=lw, marker="o", markersize=4.5, label=pol)
            ax.set_xlabel("KV-Cache Capacity (K Tokens)")
            ax.set_ylabel(yl)
            ax.set_title(title, fontsize=10)
            ax.grid(True, alpha=0.25)
        axes[0].legend(fontsize=7.3, loc="upper right")
        fig.suptitle(f"{cell_name}: 2x3 Decoupled KV Shedding Factorial (Fixed Simulator)", fontsize=11.5, y=1.03)
        fig.savefig(fig_dir / "fig_recheck_r2_kv_factorial.png", dpi=200, bbox_inches="tight")
        fig.savefig(fig_dir / "fig_recheck_r2_kv_factorial.pdf", bbox_inches="tight")
        plt.close(fig)


def write_recheck_audit(
    out_root: Path,
    audits: List[dict],
    all_r1: List[pd.DataFrame],
    all_r2: List[pd.DataFrame],
    extra_meta: Optional[dict] = None,
) -> dict:
    """Write both `theorem_audit_summary.json` (compatible with existing pod checks) and conservation checks."""
    df_all = pd.concat([d for d in (all_r1 + all_r2) if not d.empty], ignore_index=True) if (all_r1 or all_r2) else pd.DataFrame()
    max_gpu_err = float(df_all["gpu_conservation_err_s"].max()) if ("gpu_conservation_err_s" in df_all.columns and len(df_all)) else 0.0
    max_time_err = float(df_all["timing_conservation_err_s"].max()) if ("timing_conservation_err_s" in df_all.columns and len(df_all)) else 0.0
    conservation_ok = bool(max_gpu_err < 1e-8 and max_time_err < 1e-8)

    meta = dict(
        recheck_suite=True,
        total_summary_rows=int(len(df_all)),
        max_gpu_conservation_err_s=max_gpu_err,
        max_timing_conservation_err_s=max_time_err,
        resource_conservation_passed=conservation_ok,
        **(extra_meta or {}),
    )
    manifest = write_audit_manifest(out_root, audits, extra_meta=meta)
    return manifest
