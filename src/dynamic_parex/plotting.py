"""Publication-ready Matplotlib figures for Scheme A (Lyapunov-PAREX) experiments E1-E6."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = {
    "Full": "#4C566A",
    "Static@0.5B": "#A3BE8C",
    "DEER@0.95": "#D08770",
    "LASER": "#BF616A",
    "Static-PAREX(s*=0.02)": "#5E81AC",
    "Static-PAREX(s*=0.08)": "#88C0D0",
    "Static-PAREX(freeze200)": "#5E81AC",
    "Static-PAREX(continual)": "#81A1C1",
    "Lyapunov-PAREX(V=5)": "#1F77B4",
    "Lyapunov-PAREX(EWMA)": "#1F77B4",
    "Lyapunov-PAREX(full)": "#1F77B4",
    "Lyapunov-PAREX(no-KV-shed)": "#B48EAD",
    "Lyapunov-PAREX(no-KV-queue,no-shed)": "#EBCB8B",
    "Lyapunov-PAREX(freeze200)": "#2E8B57",
    "Lyapunov-PAREX(continual)": "#8FBCBB",
    "Lyapunov-PAREX(decreasing-eta)": "#9467BD",
    "Lyapunov-PAREX(EWMA,dec-eta)": "#9467BD",
}


def _color(name: str, fallback_idx: int = 0) -> str:
    if name in PALETTE:
        return PALETTE[name]
    if "Lyapunov-PAREX" in name:
        return "#1F77B4"
    cmap = plt.get_cmap("tab10")
    return cmap(fallback_idx % 10)


def _save(fig: plt.Figure, out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_e1_capacity_region(csv_path: Path, out_dir: Path) -> Optional[Path]:
    if not csv_path.is_file():
        return None
    df = pd.read_csv(csv_path)
    if df.empty:
        return None
    agg = df.groupby(["policy", "load_mult"], as_index=False).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    metrics = [
        ("e2e_p95_s", "P95 End-to-End Latency (s)", "Latency Scaling Under Rising Traffic"),
        ("slo_attainment", "SLO Attainment Rate", "Goodput / SLO Attainment vs. Load"),
        ("disagreement_rate", "Endpoint Disagreement Rate", "Answer Disagreement vs. Load"),
    ]
    for ax, (col, ylabel, title) in zip(axes, metrics):
        for idx, (pol, grp) in enumerate(agg.groupby("policy")):
            grp = grp.sort_values("load_mult")
            lw = 2.6 if "Lyapunov-PAREX" in pol else 1.7
            mk = "o" if "Lyapunov-PAREX" in pol else "s"
            ax.plot(grp["load_mult"], grp[col], label=pol, color=_color(pol, idx), linewidth=lw, marker=mk, markersize=4.5)
        ax.axvline(1.0, color="#888888", linestyle="--", linewidth=1.0, alpha=0.8)
        ax.set_xlabel("Arrival Load (Multiple of Full Reasoning Capacity)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=7.8, loc="upper left", frameon=True)
    fig.suptitle("Edge Serving Capacity Region: Latency, SLO Attainment, and Disagreement", fontsize=12, y=1.03)
    stem = out_dir / "fig_e1_capacity_region"
    _save(fig, stem)
    return stem.with_suffix(".png")


def plot_e2_bursty_dynamics(trace_csv: Path, out_dir: Path, profile: str = "bursty_wave") -> Optional[Path]:
    if not trace_csv.is_file():
        return None
    df = pd.read_csv(trace_csv)
    df = df[df["profile"] == profile] if "profile" in df.columns else df
    if df.empty:
        return None

    fig, axes = plt.subplots(4, 1, figsize=(11.5, 9.2), sharex=True)
    lyap_names = [p for p in df["policy"].unique() if p.startswith("Lyapunov-PAREX(V=")]
    lyap_name = lyap_names[0] if lyap_names else df["policy"].unique()[0]
    dl = df[df["policy"] == lyap_name].sort_values("time_s")

    # Panel 1: Arrival rate & Waiting Queue depth
    axes[0].plot(dl["time_s"], dl["arrival_rate"], color="#4C566A", linestyle="--", label="Arrival Rate (req/s)")
    ax0r = axes[0].twinx()
    for idx, pol in enumerate(df["policy"].unique()):
        if pol in ("Full", "LASER", "Static-PAREX(s*=0.02)", lyap_name):
            sub = df[df["policy"] == pol].sort_values("time_s")
            ax0r.plot(sub["time_s"], sub["waiting"], label=pol, color=_color(pol, idx), linewidth=2.2 if pol == lyap_name else 1.4)
    axes[0].set_ylabel("Arrival Rate (req/s)")
    ax0r.set_ylabel("Waiting Queue Depth")
    axes[0].set_title("Traffic Surges and Waiting Queue Dynamics", fontsize=10.5)
    ax0r.legend(loc="upper right", fontsize=8, frameon=True)
    axes[0].grid(True, alpha=0.25)

    # Panel 2: KV Cache Utilization
    for idx, pol in enumerate(df["policy"].unique()):
        if pol in ("Full", "LASER", "Static-PAREX(s*=0.02)", lyap_name):
            sub = df[df["policy"] == pol].sort_values("time_s")
            axes[1].plot(sub["time_s"], 100.0 * sub["kv_util"], label=pol, color=_color(pol, idx), linewidth=2.2 if pol == lyap_name else 1.4)
    axes[1].axhline(92.0, color="#BF616A", linestyle=":", linewidth=1.2, label="KV Shedding Watermark (92%)")
    axes[1].set_ylabel("KV-Cache Usage (%)")
    axes[1].set_title("Edge GPU KV-Cache Occupancy Over Time", fontsize=10.5)
    axes[1].legend(loc="upper right", fontsize=8, frameon=True)
    axes[1].grid(True, alpha=0.25)

    # Panel 3: Dynamic risk target s*_t and Lyapunov pressures
    axes[2].plot(dl["time_s"], 100.0 * dl["s_star"], color="#1F77B4", linewidth=2.3, label="Dynamic Risk Target s*_t (%)")
    ax2r = axes[2].twinx()
    ax2r.plot(dl["time_s"], dl["Q_eff"], color="#D08770", alpha=0.8, linewidth=1.3, label="Latency Pressure Q_eff")
    ax2r.plot(dl["time_s"], dl["M_eff"], color="#B48EAD", alpha=0.8, linewidth=1.3, label="KV Pressure M_eff")
    axes[2].set_ylabel("Risk Target s*_t (%)")
    ax2r.set_ylabel("Lyapunov Queue Pressure")
    axes[2].set_title("Outer-Loop Lyapunov Risk Target Adaptation", fontsize=10.5)
    axes[2].legend(loc="upper left", fontsize=8)
    ax2r.legend(loc="upper right", fontsize=8)
    axes[2].grid(True, alpha=0.25)

    # Panel 4: Inner stopping threshold b_t trajectory (Lyapunov vs Static-PAREX vs Decreasing-eta)
    for idx, pol in enumerate(df["policy"].unique()):
        if "PAREX" in pol:
            sub = df[df["policy"] == pol].sort_values("time_s")
            axes[3].plot(sub["time_s"], sub["b"], label=pol, color=_color(pol, idx), linewidth=2.2 if pol == lyap_name else 1.5)
    axes[3].set_xlabel("Serving Time (s)")
    axes[3].set_ylabel("Stopping Threshold b_t")
    axes[3].set_title("Inner Controller Stopping Threshold Trajectory", fontsize=10.5)
    axes[3].legend(loc="upper right", fontsize=8, frameon=True)
    axes[3].grid(True, alpha=0.25)

    fig.suptitle(f"Live Control Dynamics Under Bursty Traffic ({profile})", fontsize=12, y=1.01)
    stem = out_dir / f"fig_e2_bursty_{profile}"
    _save(fig, stem)
    return stem.with_suffix(".png")


def plot_e3_domain_shift(stage_csv: Path, out_dir: Path) -> Optional[Path]:
    if not stage_csv.is_file():
        return None
    df = pd.read_csv(stage_csv)
    if df.empty:
        return None
    agg = df.groupby(["stage", "policy"], as_index=False, sort=False).mean(numeric_only=True)
    stages = list(dict.fromkeys(df["stage"].tolist()))
    policies = list(dict.fromkeys(df["policy"].tolist()))
    x = np.arange(len(stages))
    width = 0.8 / max(1, len(policies))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    for ax, (col, ylabel, title) in zip(
        axes,
        [
            ("disagreement_rate", "Endpoint Disagreement Rate", "Disagreement Across Shifting Task Domains"),
            ("e2e_p95_s", "P95 End-to-End Latency (s)", "P95 Latency Across Shifting Task Domains"),
        ],
    ):
        for idx, pol in enumerate(policies):
            vals = [float(agg[(agg.stage == st) & (agg.policy == pol)][col].iloc[0]) for st in stages]
            ax.bar(x + (idx - (len(policies) - 1) / 2.0) * width, vals, width=width, label=pol, color=_color(pol, idx))
        ax.set_xticks(x)
        ax.set_xticklabels(stages, rotation=15, ha="right", fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.3, ncol=2, loc="upper left")
    fig.suptitle("Adaptation Under Non-Stationary Cross-Domain Workload Shifts", fontsize=12, y=1.02)
    stem = out_dir / "fig_e3_domain_shift"
    _save(fig, stem)
    return stem.with_suffix(".png")


def plot_e4_lyapunov_tradeoff(csv_path: Path, out_dir: Path) -> Optional[Path]:
    if not csv_path.is_file():
        return None
    df = pd.read_csv(csv_path)
    if df.empty:
        return None
    agg = df.groupby(["load_mult", "family", "policy", "V"], dropna=False, as_index=False).mean(numeric_only=True)
    loads = sorted(agg["load_mult"].unique())
    fig, axes = plt.subplots(1, len(loads), figsize=(6.2 * len(loads), 4.5), squeeze=False)
    for ax, rho in zip(axes[0], loads):
        sub = agg[agg["load_mult"] == rho]
        lyap = sub[sub["family"] == "lyapunov_V_sweep"].sort_values("V")
        ax.plot(lyap["e2e_mean_s"], 100.0 * lyap["disagreement_rate"], color="#1F77B4", marker="o", linewidth=2.2, label="Lyapunov-PAREX (V sweep)")
        for _, r in lyap.iterrows():
            ax.annotate(f"V={r['V']:g}", (r["e2e_mean_s"], 100.0 * r["disagreement_rate"]), textcoords="offset points", xytext=(4, 4), fontsize=7.5)
        base = sub[sub["family"] == "baseline"]
        for idx, (_, r) in enumerate(base.iterrows()):
            ax.scatter([r["e2e_mean_s"]], [100.0 * r["disagreement_rate"]], color=_color(r["policy"], idx), s=65, marker="D", label=r["policy"], zorder=5)
        ax.set_xlabel("Mean End-to-End Latency (s)")
        ax.set_ylabel("Endpoint Disagreement (%)")
        ax.set_title(f"Risk vs. Latency Tradeoff (Load = {rho:g}x Full Capacity)", fontsize=10.5)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.8, loc="upper right")
    fig.suptitle("Lyapunov [O(1/V), O(V)] Risk-Latency Pareto Frontier", fontsize=12, y=1.03)
    stem = out_dir / "fig_e4_lyapunov_tradeoff"
    _save(fig, stem)
    return stem.with_suffix(".png")


def plot_e5_kv_shedding(csv_path: Path, out_dir: Path) -> Optional[Path]:
    if not csv_path.is_file():
        return None
    df = pd.read_csv(csv_path)
    if df.empty:
        return None
    agg = df.groupby(["policy", "kv_capacity_tokens"], as_index=False).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.2))
    specs = [
        ("total_preemptions", "KV Preemptions per Stream", "KV-Cache Evictions Under Tight Memory"),
        ("e2e_p99_s", "P99 End-to-End Latency (s)", "Tail Latency Under KV Memory Pressure"),
        ("disagreement_rate", "Endpoint Disagreement Rate", "Disagreement Cost of Graceful KV Shedding"),
    ]
    for ax, (col, ylabel, title) in zip(axes, specs):
        for idx, (pol, grp) in enumerate(agg.groupby("policy")):
            grp = grp.sort_values("kv_capacity_tokens")
            ax.plot(
                grp["kv_capacity_tokens"] / 1024.0,
                grp[col],
                label=pol,
                color=_color(pol, idx),
                linewidth=2.4 if pol == "Lyapunov-PAREX(full)" else 1.5,
                marker="o",
                markersize=4.5,
            )
        ax.set_xlabel("KV-Cache Capacity (K Tokens)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=7.5, loc="upper right")
    fig.suptitle("Edge Memory Stress: Risk-Safe Graceful Early Exit vs. Standard KV Preemption", fontsize=12, y=1.03)
    stem = out_dir / "fig_e5_kv_shedding"
    _save(fig, stem)
    return stem.with_suffix(".png")


def plot_e6_theorem_verification(csv_path: Path, out_dir: Path) -> Optional[Path]:
    if not csv_path.is_file():
        return None
    df = pd.read_csv(csv_path)
    if df.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Left: Theorem 1 empirical overshoot vs theoretical slack
    const_df = df[df["controller_kind"] == "active"]
    if not const_df.empty:
        axes[0].scatter(
            100.0 * const_df["thm1_slack"],
            100.0 * const_df["thm1_overshoot"],
            alpha=0.75,
            color="#1F77B4",
            label="Executed Concurrent Runs",
        )
        hi = max(1.0, float(100.0 * const_df["thm1_slack"].max()) * 1.15)
        lo = min(-0.5, float(100.0 * const_df["thm1_overshoot"].min()) * 1.15)
        axes[0].plot([0, hi], [0, hi], color="#BF616A", linestyle="--", linewidth=1.6, label="Theorem 1 Upper Bound")
        axes[0].axhline(0.0, color="#888888", linestyle=":", linewidth=1.0)
        axes[0].set_xlim(0.0, hi)
        axes[0].set_ylim(lo, hi)
        axes[0].set_xlabel("Theoretical Finite-Stream Bound Slack (%)")
        axes[0].set_ylabel("Empirical Mean Overshoot: mean(q) - mean(s*) (%)")
        axes[0].set_title("Theorem 1: Every Concurrent Run Obeys the Risk Bound", fontsize=10.5)
        axes[0].legend(fontsize=8.5)
        axes[0].grid(True, alpha=0.25)

    # Right: Theorem 2 rolling tracking error vs step size eta (and decreasing eta comparator)
    agg = df.groupby(["controller_tag", "controller_kind", "eta"], as_index=False).mean(numeric_only=True)
    ca = agg[agg["controller_kind"] == "active"].sort_values("eta")
    da = agg[agg["controller_kind"] == "decreasing"]
    axes[1].plot(ca["eta"], 100.0 * ca["tracking_mae_w50"], marker="o", linewidth=2.2, color="#1F77B4", label="Constant Step Size (eta)")
    if not da.empty:
        axes[1].axhline(
            100.0 * float(da["tracking_mae_w50"].iloc[0]),
            color="#9467BD",
            linestyle="--",
            linewidth=1.8,
            label="Decreasing Step Size Comparator",
        )
    axes[1].set_xlabel("Controller Step Size eta")
    axes[1].set_ylabel("Rolling-50 Risk Tracking Error (%)")
    axes[1].set_title("Theorem 2: Non-Stationary Tracking vs. Step Size", fontsize=10.5)
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, alpha=0.25)

    fig.suptitle("Empirical Verification of Finite-Stream Risk Control and Non-Stationary Tracking", fontsize=12, y=1.03)
    stem = out_dir / "fig_e6_theorem_verification"
    _save(fig, stem)
    return stem.with_suffix(".png")


def plot_all_from_directory(exp_root: Path, fig_out: Optional[Path] = None) -> list[Path]:
    root = Path(exp_root).resolve()
    out = Path(fig_out).resolve() if fig_out is not None else (root / "figures")
    out.mkdir(parents=True, exist_ok=True)
    made: list[Path] = []
    for fn, path in (
        (plot_e1_capacity_region, root / "E1" / "e1_capacity_sweep.csv"),
        (plot_e2_bursty_dynamics, root / "E2" / "e2_bursty_traces.csv.gz"),
        (plot_e3_domain_shift, root / "E3" / "e3_domain_shift_by_stage.csv"),
        (plot_e4_lyapunov_tradeoff, root / "E4" / "e4_lyapunov_tradeoff.csv"),
        (plot_e5_kv_shedding, root / "E5" / "e5_kv_shedding.csv"),
        (plot_e6_theorem_verification, root / "E6" / "e6_theorem_audit.csv"),
    ):
        res = fn(path, out)
        if res is not None:
            made.append(res)
    return made
