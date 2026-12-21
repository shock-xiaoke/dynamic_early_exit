"""Publication-grade Matplotlib figures for ConPAREX experiments C1-C6."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CONPAREX_PALETTE = {
    "Full": "#4C566A",
    "Static@0.5B": "#A3BE8C",
    "DEER@0.95": "#D08770",
    "LASER": "#BF616A",
    "Static-PAREX(freeze200,s*=0.02)": "#5E81AC",
    "Static-PAREX(freeze200)": "#5E81AC",
    "Static-PAREX(continual)": "#81A1C1",
    "Static-EWMA(s*=0.02)": "#4E79A7",
    "Static-EWMA(s*=0.04)": "#76B7B2",
    "Static-EWMA(s*=0.08)": "#A0CBE8",
    "Static-EWMA(s*=0.02)+Shed": "#E15759",
    "Static-EWMA(s*=0.04)+Shed": "#FF9D9A",
    "ConPAREX(no-shed)": "#59A14F",
    "ConPAREX(cold-b0)": "#FF7F0E",
    "ConPAREX": "#1F77B4",
    "ConPAREX(dec-eta)": "#9467BD",
    "ConPAREX(freeze200)": "#2E8B57",
    "ConPAREX(continual)": "#8FBCBB",
    "Lyapunov-PAREX(V=5)": "#B48EAD",
    "Lyapunov-PAREX(V=5)+Shed": "#8C564B",
}


def _color(name: str, idx: int = 0) -> str:
    if name in CONPAREX_PALETTE:
        return CONPAREX_PALETTE[name]
    if name.startswith("ConPAREX"):
        return "#1F77B4"
    return plt.get_cmap("tab10")(idx % 10)


def _save(fig: plt.Figure, stem: Path) -> Path:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return stem.with_suffix(".png")


def plot_c1_capacity(csv_path: Path, out_dir: Path) -> Optional[Path]:
    if not csv_path.is_file():
        return None
    df = pd.read_csv(csv_path)
    if df.empty:
        return None
    agg = df.groupby(["policy", "load_mult_vs_full"], as_index=False).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.3))
    panels = [
        ("e2e_p95_s", "P95 End-to-End Latency (s)", "Tail Latency Across Arrival Rates"),
        ("slo_attainment", "SLO Attainment Rate", "SLO Attainment Across Arrival Rates"),
        ("disagreement_rate", "Actual Endpoint Disagreement", "Answer Disagreement vs. Arrival Load"),
    ]
    for ax, (col, yl, title) in zip(axes, panels):
        for idx, (pol, g) in enumerate(agg.groupby("policy")):
            g = g.sort_values("load_mult_vs_full")
            lw = 2.6 if pol == "ConPAREX" else 1.5
            mk = "o" if pol == "ConPAREX" else "s"
            ax.plot(g["load_mult_vs_full"], g[col], label=pol, color=_color(pol, idx), linewidth=lw, marker=mk, markersize=4.5)
        ax.set_xlabel("Arrival Rate (Multiple of Full Reasoning Capacity)")
        ax.set_ylabel(yl)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=7.2, loc="upper left", frameon=True)
    fig.suptitle("Stationary Load Sweep: Latency, SLO Attainment, and Answer Disagreement", fontsize=12, y=1.03)
    return _save(fig, out_dir / "fig_c1_capacity")


def plot_c2_pareto_and_dynamics(c2_dir: Path, out_dir: Path) -> List[Path]:
    made: List[Path] = []
    csv_p = c2_dir / "c2_bursty_pareto.csv"
    if csv_p.is_file():
        df = pd.read_csv(csv_p)
        bw = df[df["profile"] == "bursty_wave"]
        if not bw.empty:
            agg = bw.groupby(["load_mult_vs_full", "family", "policy"], as_index=False).mean(numeric_only=True)
            scales = sorted(agg["load_mult_vs_full"].unique())
            fig, axes = plt.subplots(len(scales), 2, figsize=(13.4, 4.5 * len(scales)), squeeze=False)
            for ri, ls in enumerate(scales):
                sub = agg[agg["load_mult_vs_full"] == ls]
                sw = sub[sub["family"] == "static_ewma_sweep"].sort_values("disagreement_rate")
                others = sub[(sub["family"] != "static_ewma_sweep") & (sub["policy"] != "Full")]

                ax = axes[ri, 0]
                ax.plot(100.0 * sw["disagreement_rate"], sw["e2e_p95_s"], "k-o", linewidth=2.2, label="Static-EWMA Sweep (1%-8%)")
                for idx, (_, r) in enumerate(others.iterrows()):
                    mk = "*" if r["policy"] == "ConPAREX" else ("^" if "+Shed" in r["policy"] else "D")
                    sz = 140 if r["policy"] == "ConPAREX" else 65
                    ax.scatter([100.0 * r["disagreement_rate"]], [r["e2e_p95_s"]], s=sz, marker=mk, color=_color(r["policy"], idx), label=r["policy"], zorder=6)
                ax.set_xlabel("Actual Endpoint Disagreement (%)")
                ax.set_ylabel("P95 End-to-End Latency (s)")
                ax.set_title(f"Disagreement vs. P95 Latency ({ls:g}x Full Cap)", fontsize=10.5)
                ax.grid(True, alpha=0.25)
                ax.legend(fontsize=7.3, ncol=2, loc="upper right")

                ax2 = axes[ri, 1]
                ax2.plot(100.0 * sw["slo_attainment"], 100.0 * sw["gold_accuracy"], "k-o", linewidth=2.2, label="Static-EWMA Sweep")
                for idx, (_, r) in enumerate(others.iterrows()):
                    mk = "*" if r["policy"] == "ConPAREX" else ("^" if "+Shed" in r["policy"] else "D")
                    sz = 140 if r["policy"] == "ConPAREX" else 65
                    ax2.scatter([100.0 * r["slo_attainment"]], [100.0 * r["gold_accuracy"]], s=sz, marker=mk, color=_color(r["policy"], idx), label=r["policy"], zorder=6)
                ax2.set_xlabel("SLO Attainment (%)")
                ax2.set_ylabel("Gold Accuracy (%)")
                ax2.set_title(f"SLO Attainment vs. Gold Accuracy ({ls:g}x Full Cap)", fontsize=10.5)
                ax2.grid(True, alpha=0.25)

            fig.suptitle("Observed Static-EWMA Sweep and Dynamic Policy Tradeoffs", fontsize=12, y=1.02)
            made.append(_save(fig, out_dir / "fig_c2_pareto"))

    tr_p = c2_dir / "c2_bursty_traces_seed0.csv.gz"
    if tr_p.is_file():
        tr = pd.read_csv(tr_p)
        if not tr.empty and "ConPAREX" in tr["policy"].unique():
            fig, axes = plt.subplots(4, 1, figsize=(11.5, 9.0), sharex=True)
            dc = tr[tr["policy"] == "ConPAREX"].sort_values("time_s")
            axes[0].plot(dc["time_s"], dc["arrival_rate"], color="#4C566A", linestyle="--", label="Arrival Rate (req/s)")
            ax0r = axes[0].twinx()
            for idx, pol in enumerate(["Full", "LASER", "Static-EWMA(s*=0.02)", "ConPAREX"]):
                sub = tr[tr["policy"] == pol].sort_values("time_s")
                if not sub.empty:
                    ax0r.plot(sub["time_s"], sub["waiting"], label=pol, color=_color(pol, idx), linewidth=2.2 if pol == "ConPAREX" else 1.4)
            axes[0].set_ylabel("Arrival Rate")
            ax0r.set_ylabel("Waiting Queue")
            axes[0].set_title("Bursty Traffic Surges and Waiting Queue Backlog", fontsize=10.5)
            ax0r.legend(fontsize=8, loc="upper right")
            axes[0].grid(True, alpha=0.25)

            for idx, pol in enumerate(["Full", "LASER", "Static-EWMA(s*=0.02)", "ConPAREX"]):
                sub = tr[tr["policy"] == pol].sort_values("time_s")
                if not sub.empty:
                    axes[1].plot(sub["time_s"], 100.0 * sub["kv_util"], label=pol, color=_color(pol, idx), linewidth=2.2 if pol == "ConPAREX" else 1.4)
            axes[1].axhline(92.0, color="#BF616A", linestyle=":", linewidth=1.2, label="KV Reclamation Watermark (92%)")
            axes[1].set_ylabel("KV-Cache Usage (%)")
            axes[1].set_title("Edge GPU KV-Cache Utilization", fontsize=10.5)
            axes[1].legend(fontsize=8, loc="upper right")
            axes[1].grid(True, alpha=0.25)

            axes[2].plot(dc["time_s"], 100.0 * dc["s_star"], color="#1F77B4", linewidth=2.2, label="ConPAREX Dynamic s*_t (%)")
            if "Lyapunov-PAREX(V=5)+Shed" in tr["policy"].unique():
                dl = tr[tr["policy"] == "Lyapunov-PAREX(V=5)+Shed"].sort_values("time_s")
                axes[2].plot(dl["time_s"], 100.0 * dl["s_star"], color="#8C564B", linestyle="--", linewidth=1.6, label="Lyapunov-PAREX s*_t (%)")
            axes[2].set_ylabel("Risk Target s*_t (%)")
            axes[2].set_title("Dynamic Risk-Budget Response During Traffic Surges", fontsize=10.5)
            axes[2].legend(fontsize=8.5, loc="upper right")
            axes[2].grid(True, alpha=0.25)

            for idx, pol in enumerate(["Static-EWMA(s*=0.02)", "ConPAREX", "ConPAREX(dec-eta)"]):
                sub = tr[tr["policy"] == pol].sort_values("time_s")
                if not sub.empty:
                    axes[3].plot(sub["time_s"], sub["b"], label=pol, color=_color(pol, idx), linewidth=2.2 if pol == "ConPAREX" else 1.5)
            axes[3].set_xlabel("Serving Time (s)")
            axes[3].set_ylabel("Stopping Threshold b_t")
            axes[3].set_title("Stabilized Inner Stopping Threshold Trajectory", fontsize=10.5)
            axes[3].legend(fontsize=8.5, loc="upper right")
            axes[3].grid(True, alpha=0.25)

            fig.suptitle("Simulated Control Dynamics Under Bursty Traffic", fontsize=12, y=1.01)
            made.append(_save(fig, out_dir / "fig_c2_dynamics"))
    return made


def plot_c3_kv_factorial(csv_path: Path, out_dir: Path) -> Optional[Path]:
    if not csv_path.is_file():
        return None
    df = pd.read_csv(csv_path)
    if df.empty:
        return None
    agg = df.groupby(["kv_capacity_tokens", "controller_group", "shed_enabled", "policy"], as_index=False).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.3))
    panels = [
        ("total_preemptions", "KV Preemptions per Stream", "KV Preemptions Across Memory Budgets"),
        ("e2e_p95_s", "P95 End-to-End Latency (s)", "Effect of KV Reclamation on Latency"),
        ("disagreement_rate", "Actual Endpoint Disagreement", "Disagreement Cost of Risk-Safe KV Reclamation"),
    ]
    for ax, (col, yl, title) in zip(axes, panels):
        for idx, (pol, g) in enumerate(agg.groupby("policy")):
            if pol == "Full":
                continue
            g = g.sort_values("kv_capacity_tokens")
            is_shed = ("+Shed" in pol) or (pol == "ConPAREX")
            ls = "-" if is_shed else "--"
            lw = 2.4 if pol == "ConPAREX" else (1.9 if is_shed else 1.4)
            ax.plot(g["kv_capacity_tokens"] / 1024.0, g[col], linestyle=ls, linewidth=lw, marker="o", markersize=4.5, color=_color(pol, idx), label=pol)
        ax.set_xlabel("KV-Cache Pool Capacity (K Tokens)")
        ax.set_ylabel(yl)
        ax.set_title(title, fontsize=10.3)
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=7.3, loc="upper right")
    fig.suptitle("KV Reclamation Factorial: Measured Controller and Reclamation Effects", fontsize=12, y=1.03)
    return _save(fig, out_dir / "fig_c3_kv_cannibalization_synergy")


def plot_c4_domain_shift(stage_csv: Path, out_dir: Path) -> Optional[Path]:
    if not stage_csv.is_file():
        return None
    df = pd.read_csv(stage_csv)
    if df.empty:
        return None
    agg = df.groupby(["stage", "policy"], as_index=False, sort=False).mean(numeric_only=True)
    stages = list(dict.fromkeys(df["stage"].tolist()))
    show_pols = [
        p for p in ("DEER@0.95", "LASER", "Static-PAREX(freeze200)", "Static-EWMA(s*=0.02)", "ConPAREX(freeze200)", "ConPAREX", "Lyapunov-PAREX(V=5)+Shed")
        if p in df["policy"].unique()
    ]
    x = np.arange(len(stages))
    width = 0.8 / max(1, len(show_pols))
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.5))
    for ax, (col, yl, title) in zip(
        axes,
        [("disagreement_rate", "Actual Disagreement Rate", "Disagreement Across Domain Shifts"), ("e2e_p95_s", "P95 Latency (s)", "P95 Latency Across Domain Shifts")],
    ):
        for idx, pol in enumerate(show_pols):
            vals = [float(agg[(agg.stage == st) & (agg.policy == pol)][col].iloc[0]) for st in stages]
            ax.bar(x + (idx - (len(show_pols) - 1) / 2.0) * width, vals, width=width, label=pol, color=_color(pol, idx))
        ax.set_xticks(x)
        ax.set_xticklabels(stages, rotation=14, ha="right", fontsize=8.5)
        ax.set_ylabel(yl)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.5, ncol=2, loc="upper left")
    fig.suptitle("Non-Stationary Cross-Domain Workload Shift Adaptation", fontsize=12, y=1.02)
    return _save(fig, out_dir / "fig_c4_domain_shift")


def plot_c5_gain_and_theorems(c5_dir: Path, out_dir: Path) -> Optional[Path]:
    gain_csv = c5_dir / "c5_gain_stability.csv"
    if not gain_csv.is_file():
        return None
    df = pd.read_csv(gain_csv)
    if df.empty:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))

    # Left: Theorem 1 overshoot vs theoretical bound slack
    ca_raw = df[df["controller_kind"] == "active"]
    axes[0].scatter(100.0 * ca_raw["thm1_slack"], 100.0 * ca_raw["thm1_overshoot"], alpha=0.7, color="#1F77B4", label="All Concurrent Runs")
    hi = max(1.0, float(100.0 * ca_raw["thm1_slack"].max()) * 1.15)
    lo = min(-0.5, float(100.0 * ca_raw["thm1_overshoot"].min()) * 1.15)
    axes[0].plot([0, hi], [0, hi], "r--", linewidth=1.6, label="Theorem 1 Bound")
    axes[0].set_xlim(0.0, hi); axes[0].set_ylim(lo, hi)
    axes[0].set_xlabel("Theorem 1 Bound Slack (%)")
    axes[0].set_ylabel("Empirical Overshoot mean(q) - mean(s*) (%)")
    axes[0].set_title("Theorem 1: Zero Violations Under Concurrency", fontsize=10.3)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25)

    # Middle: Gain stability cliff (|d log b| & P95 latency vs effective gain g = eta/s0)
    agg = df.groupby(["controller_tag", "controller_kind", "effective_gain"], as_index=False).mean(numeric_only=True)
    ca = agg[agg["controller_kind"] == "active"].sort_values("effective_gain")
    da = agg[agg["controller_kind"] == "decreasing"].sort_values("effective_gain")
    axes[1].plot(ca["effective_gain"], ca["e2e_p95_s"], "o-", color="#1F77B4", linewidth=2.2, label="Constant Gain g = eta/s0")
    if not da.empty:
        axes[1].axhline(float(da["e2e_p95_s"].iloc[0]), color="#9467BD", linestyle="--", linewidth=1.6, label="Decreasing Step (g0=1.0)")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Effective Controller Gain g = eta / s0 (log scale)")
    axes[1].set_ylabel("P95 End-to-End Latency (s)")
    axes[1].set_title("Delayed-Feedback Gain Stability vs. Tail Latency", fontsize=10.3)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.25)

    # Right: Tracking MAE & threshold oscillation |d log b| vs gain g
    axes[2].plot(ca["effective_gain"], 100.0 * ca["tracking_mae_w50"], "o-", color="#1F77B4", linewidth=2.2, label="Rolling-50 Tracking MAE (%)")
    ax2r = axes[2].twinx()
    ax2r.plot(ca["effective_gain"], ca["mean_abs_dlog_b"], "s--", color="#D08770", linewidth=1.8, label="Mean |d log b_t| Oscillation")
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Effective Controller Gain g = eta / s0 (log scale)")
    axes[2].set_ylabel("Tracking MAE (%)")
    ax2r.set_ylabel("Threshold Oscillation |d log b_t|")
    axes[2].set_title("Tracking Accuracy vs. Bang-Bang Instability", fontsize=10.3)
    axes[2].legend(loc="upper left", fontsize=7.8)
    ax2r.legend(loc="upper right", fontsize=7.8)
    axes[2].grid(True, alpha=0.25)

    fig.suptitle("Finite-Stream Numerical Audit and Delayed-Feedback Gain Diagnostics", fontsize=12, y=1.03)
    return _save(fig, out_dir / "fig_c5_gain_stability_theorems")


def plot_c6_smax_frontier(csv_path: Path, out_dir: Path) -> Optional[Path]:
    if not csv_path.is_file():
        return None
    df = pd.read_csv(csv_path)
    if df.empty:
        return None
    agg = df.groupby(["family", "knob", "policy"], dropna=False, as_index=False).mean(numeric_only=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    cp = agg[agg["family"] == "conparex_smax"].sort_values("knob")
    ly = agg[agg["family"] == "lyapunov_V"].sort_values("knob")
    base = agg[agg["family"] == "baseline"]

    ax.plot(cp["e2e_p95_s"], 100.0 * cp["disagreement_rate"], "-o", color="#1F77B4", linewidth=2.4, label="ConPAREX (s_max sweep)")
    for _, r in cp.iterrows():
        ax.annotate(f"smax={r['knob']:g}", (r["e2e_p95_s"], 100.0 * r["disagreement_rate"]), textcoords="offset points", xytext=(4, 4), fontsize=7.8)
    ax.plot(ly["e2e_p95_s"], 100.0 * ly["disagreement_rate"], "--s", color="#8C564B", linewidth=1.8, label="Lyapunov-PAREX+Shed (V sweep)")
    for idx, (_, r) in enumerate(base.iterrows()):
        if r["policy"] == "Full":
            continue
        ax.scatter([r["e2e_p95_s"]], [100.0 * r["disagreement_rate"]], s=75, marker="D", color=_color(r["policy"], idx), label=r["policy"], zorder=6)
    ax.set_xlabel("P95 End-to-End Latency (s)")
    ax.set_ylabel("Actual Endpoint Disagreement (%)")
    ax.set_title("Single-Knob Risk-Ceiling Control: ConPAREX (s_max) vs. Lyapunov (V)", fontsize=10.8)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.25)
    return _save(fig, out_dir / "fig_c6_smax_frontier")


def plot_c2f_fair_frontiers(c2f_dir: Path, out_dir: Path) -> Optional[Path]:
    csv_p = c2f_dir / "c2f_fair_controls.csv"
    if not csv_p.is_file():
        return None
    df = pd.read_csv(csv_p)
    if df.empty:
        return None
    bw = df[df["profile"] == "bursty_wave"]
    if bw.empty:
        bw = df
    agg = bw.groupby(["family", "knob", "policy"], dropna=False, as_index=False).mean(numeric_only=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.6))
    curves = [
        ("static_ewma_sweep", "Static-EWMA (1%-8%, no-shed)", "#4E79A7", "-o"),
        ("static_ewma_shed_sweep", "Static-EWMA + Shed (1%-8%)", "#E15759", "-^"),
        ("deer_sweep", "DEER Sweep (0.90-0.99)", "#D08770", "--s"),
        ("laser_sweep", "LASER Sweep (aggr-strict)", "#BF616A", ":d"),
    ]
    for fam, lbl, col, fmt in curves:
        sub = agg[agg["family"] == fam].sort_values("disagreement_rate")
        if sub.empty:
            continue
        axes[0].plot(100.0 * sub["disagreement_rate"], sub["e2e_p95_s"], fmt, color=col, linewidth=2.0, markersize=5.0, label=lbl)
        sub_acc = agg[agg["family"] == fam].sort_values("e2e_p95_s")
        axes[1].plot(sub_acc["e2e_p95_s"], 100.0 * sub_acc["gold_accuracy"], fmt, color=col, linewidth=2.0, markersize=5.0, label=lbl)

    highlights = agg[agg["family"].isin(("conparex", "conparex_ablation", "lyapunov_comp"))]
    for idx, (_, r) in enumerate(highlights.iterrows()):
        pol = str(r["policy"])
        mk = "*" if pol == "ConPAREX" else ("P" if "no-shed" in pol else "X")
        sz = 175 if pol == "ConPAREX" else 90
        axes[0].scatter([100.0 * r["disagreement_rate"]], [r["e2e_p95_s"]], s=sz, marker=mk, color=_color(pol, idx), edgecolor="black", linewidth=0.6, label=pol, zorder=8)
        axes[1].scatter([r["e2e_p95_s"]], [100.0 * r["gold_accuracy"]], s=sz, marker=mk, color=_color(pol, idx), edgecolor="black", linewidth=0.6, label=pol, zorder=8)

    axes[0].set_xlabel("Actual Endpoint Disagreement (%)")
    axes[0].set_ylabel("P95 End-to-End Latency (s)")
    axes[0].set_title("Disagreement vs. P95 Latency (All Swept Frontiers)", fontsize=10.5)
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=7.6, loc="upper right")

    axes[1].set_xlabel("P95 End-to-End Latency (s)")
    axes[1].set_ylabel("Gold Accuracy (%)")
    axes[1].set_title("P95 Latency vs. Gold Accuracy (All Swept Frontiers)", fontsize=10.5)
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=7.6, loc="lower right")

    fig.suptitle("Fair Runnable Baseline Sweeps vs. ConPAREX Under Bursty Congestion", fontsize=12, y=1.02)
    return _save(fig, out_dir / "fig_c2f_fair_frontiers")


def plot_b0_ablation(b0_dir: Path, out_dir: Path) -> Optional[Path]:
    csv_p = b0_dir / "b0_ablation_mean.csv"
    if not csv_p.is_file():
        return None
    df = pd.read_csv(csv_p)
    if df.empty:
        return None
    show_pols = [
        p for p in ("DEER@0.95", "Static-EWMA(s*=0.02)+Shed", "ConPAREX(cold-b0)", "ConPAREX")
        if p in df["policy"].unique()
    ]
    if not show_pols:
        return None

    df = df.copy()
    df["regime_lbl"] = df["kv_regime"].astype(str) + "\n" + df["horizon"].astype(str)
    regimes = list(dict.fromkeys(df["regime_lbl"].tolist()))
    x = np.arange(len(regimes))
    width = 0.8 / max(1, len(show_pols))

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
    panels = [
        ("first_half_p95_s", 1.0, "First-Half P95 Latency (s)", "Cold-Start Transient (First Half)"),
        ("e2e_p95_s", 1.0, "Overall P95 Latency (s)", "Full-Stream Tail Latency"),
        ("disagreement_rate", 100.0, "Actual Endpoint Disagreement (%)", "Answer Disagreement Cost"),
    ]
    for ax, (col, scale, yl, title) in zip(axes, panels):
        for idx, pol in enumerate(show_pols):
            vals = []
            for rg in regimes:
                sub = df[(df["regime_lbl"] == rg) & (df["policy"] == pol)]
                vals.append(scale * float(sub[col].iloc[0]) if not sub.empty else float("nan"))
            ax.bar(
                x + (idx - (len(show_pols) - 1) / 2.0) * width,
                vals,
                width=width,
                label=pol,
                color=_color(pol, idx),
            )
        ax.set_xticks(x)
        ax.set_xticklabels(regimes, fontsize=8.3)
        ax.set_ylabel(yl)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, axis="y", alpha=0.25)

    axes[0].legend(fontsize=7.8, loc="upper left")
    fig.suptitle("Native Self-Calibrated Threshold b0 (Lemma 1) vs. Cold Start b0=s_min", fontsize=12, y=1.03)
    return _save(fig, out_dir / "fig_b0_ablation")


def plot_all_conparex(exp_root: Path, fig_out: Optional[Path] = None) -> List[Path]:
    root = Path(exp_root).resolve()
    out = Path(fig_out).resolve() if fig_out is not None else (root / "figures")
    out.mkdir(parents=True, exist_ok=True)
    made: List[Path] = []
    for p in (
        plot_c1_capacity(root / "C1" / "c1_capacity_sweep.csv", out),
        plot_c2f_fair_frontiers(root / "C2F", out),
        plot_c3_kv_factorial(root / "C3" / "c3_kv_factorial.csv", out),
        plot_c4_domain_shift(root / "C4" / "c4_domain_shift_by_stage.csv", out),
        plot_c5_gain_and_theorems(root / "C5", out),
        plot_c6_smax_frontier(root / "C6" / "c6_smax_sensitivity.csv", out),
        plot_b0_ablation(root / "B0", out),
    ):
        if p is not None:
            made.append(p)
    made.extend(plot_c2_pareto_and_dynamics(root / "C2", out))
    return made
