"""Offline evaluator & publication plotter for C7b live RTX 4090 vLLM serving runs.

Reads completed `live_<policy>_summary.json`, `live_<policy>_requests.csv`, and `live_<policy>_trace.csv`
from a live output directory and computes:
  * Paired actual live endpoint disagreement against the paired live `Full` run (`live_disagreement_rate`),
    kept strictly distinct from controller predicted score feedback (`mean_q_feedback`);
  * Offline gold accuracy (`gold_accuracy_known` + `gold_known_coverage`) from an optional separate
    `<prompts>_private_gold.json` sidecar (never seen by the live runner);
  * Live Theorem-1 finite-stream audit summary (`live_audit_summary.json`);
  * Publication figures: `figures/fig_c7_live_gpu_summary.{png,pdf}` and `figures/fig_c7_live_gpu_trace.{png,pdf}`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..plotting_conparex import _color, _save
from .parsing import make_answer_equiv


def _clean_ans(val) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return None
    return s


def _grade_against_private_gold(
    answer: Optional[str],
    gold_entry: Optional[dict],
) -> Optional[int]:
    if not gold_entry:
        return None
    if answer is None:
        return 0
    gmap = gold_entry.get("gold_map") or {}
    if answer in gmap:
        return int(gmap[answer])
    fmt = str(gold_entry.get("answer_format", "math")).lower()
    letters = gold_entry.get("options_letters") or None
    eq = make_answer_equiv(fmt, letters)
    known_correct = list(gold_entry.get("known_correct") or [])
    if known_correct:
        for kc in known_correct:
            if eq(answer, kc):
                return 1
        # For MC and numeric tasks, the canonical gold value is unique; if we know it and didn't match, it's 0.
        if fmt in ("mc", "numeric"):
            return 0
    # Check equivalence against known wrong answers in gmap
    for k, v in gmap.items():
        if eq(answer, k):
            return int(v)
    return None


def grade_live_directory(
    live_dir: Path,
    private_gold_path: Optional[Path] = None,
    make_plots: bool = True,
) -> Tuple[pd.DataFrame, dict]:
    live_dir = Path(live_dir).resolve()
    sum_files = sorted(live_dir.glob("live_*_summary.json"))
    if not sum_files:
        raise FileNotFoundError(f"No live_*_summary.json files found in {live_dir}")

    private_gold: Dict[str, dict] = {}
    if private_gold_path is not None and Path(private_gold_path).is_file():
        private_gold = json.loads(Path(private_gold_path).read_text(encoding="utf-8"))

    # Load paired live Full reference answers if available
    full_req_path = live_dir / "live_full_requests.csv"
    full_df: Optional[pd.DataFrame] = pd.read_csv(full_req_path) if full_req_path.is_file() else None
    full_ans_by_pos: Dict[int, Optional[str]] = {}
    full_tid_by_pos: Dict[int, str] = {}
    full_tot_tokens = float("nan")
    full_p95_s = float("nan")
    if full_df is not None and not full_df.empty:
        for _, r in full_df.iterrows():
            p = int(r["position"])
            full_ans_by_pos[p] = _clean_ans(r.get("delivered_answer"))
            full_tid_by_pos[p] = str(r["task_id"])
        full_tot_tokens = float((full_df["reasoning_tokens"] + full_df["readout_tokens"]).sum())
        full_p95_s = float(full_df["e2e_latency_s"].quantile(0.95))

    summary_rows: List[dict] = []
    paired_frames: List[pd.DataFrame] = []
    thm1_audits: List[dict] = []
    total_telem_failures = 0

    for sf in sum_files:
        pol_key = sf.name[len("live_") : -len("_summary.json")]
        sdata = json.loads(sf.read_text(encoding="utf-8"))
        req_path = live_dir / f"live_{pol_key}_requests.csv"
        if not req_path.is_file():
            continue
        rdf = pd.read_csv(req_path)
        total_telem_failures += int(sdata.get("telemetry_failures", 0))

        aud = sdata.get("theorem1_audit")
        if aud is not None:
            thm1_audits.append(dict(policy_key=pol_key, policy=sdata.get("policy", pol_key), **aud))

        dis_flags: List[float] = []
        both_valid_dis: List[float] = []
        valid_flags: List[int] = []
        gold_vals: List[float] = []

        for _, r in rdf.iterrows():
            pos = int(r["position"])
            tid = str(r["task_id"])
            ans = _clean_ans(r.get("delivered_answer"))
            valid_flags.append(1 if ans is not None else 0)
            fmt = str(r.get("answer_format", "math")) if "answer_format" in rdf.columns else "math"
            gold_entry = private_gold.get(tid)
            letters = (gold_entry or {}).get("options_letters")
            if gold_entry and "answer_format" in gold_entry:
                fmt = str(gold_entry["answer_format"])
            eq = make_answer_equiv(fmt, letters)

            if full_ans_by_pos and pos in full_ans_by_pos:
                if full_tid_by_pos.get(pos) != tid:
                    raise ValueError(f"Paired task_id mismatch at position {pos}: {pol_key}={tid} vs full={full_tid_by_pos.get(pos)}")
                f_ans = full_ans_by_pos[pos]
                if ans is None and f_ans is None:
                    d_flag = 0.0
                else:
                    d_flag = 0.0 if eq(ans, f_ans) else 1.0
                dis_flags.append(d_flag)
                if ans is not None and f_ans is not None:
                    both_valid_dis.append(d_flag)
            else:
                dis_flags.append(float("nan"))

            g = _grade_against_private_gold(ans, gold_entry)
            gold_vals.append(float(g) if g is not None else float("nan"))

        rdf = rdf.copy()
        rdf.insert(0, "policy_key", pol_key)
        rdf.insert(1, "policy", str(sdata.get("policy", pol_key)))
        rdf["live_disagreement_vs_full"] = dis_flags
        rdf["gold_correct_offline"] = gold_vals
        paired_frames.append(rdf)

        known_gold = [v for v in gold_vals if math.isfinite(v)]
        tot_gen = float((rdf["reasoning_tokens"] + rdf["readout_tokens"]).sum())
        e2e_p95 = float(sdata.get("e2e_p95_s", rdf["e2e_latency_s"].quantile(0.95)))
        half_n = max(1, len(rdf) // 2)
        rdf_first = rdf.iloc[:half_n]
        rdf_second = rdf.iloc[half_n:]
        b0_val = sdata.get("b0_calibrated")
        row = dict(
            policy_key=pol_key,
            policy=str(sdata.get("policy", pol_key)),
            n=int(len(rdf)),
            b0_calibrated=float(b0_val) if b0_val is not None else float("nan"),
            e2e_mean_s=float(sdata.get("e2e_mean_s", rdf["e2e_latency_s"].mean())),
            e2e_p50_s=float(sdata.get("e2e_p50_s", rdf["e2e_latency_s"].quantile(0.50))),
            e2e_p95_s=e2e_p95,
            e2e_p99_s=float(sdata.get("e2e_p99_s", rdf["e2e_latency_s"].quantile(0.99))),
            first_half_p95_s=float(rdf_first["e2e_latency_s"].quantile(0.95)),
            first_half_slo=float(rdf_first["slo_met"].mean()),
            second_half_p95_s=float(rdf_second["e2e_latency_s"].quantile(0.95)) if len(rdf_second) > 0 else float("nan"),
            second_half_slo=float(rdf_second["slo_met"].mean()) if len(rdf_second) > 0 else float("nan"),
            p95_speedup_vs_live_full=(full_p95_s / max(1e-6, e2e_p95)) if math.isfinite(full_p95_s) else float("nan"),
            queue_wait_mean_s=float(sdata.get("queue_wait_mean_s", rdf["queue_wait_s"].mean())),
            slo_attainment=float(sdata.get("slo_attainment", rdf["slo_met"].mean())),
            early_exit_rate=float(sdata.get("early_exit_rate", rdf["early"].mean())),
            shed_exits=int(sdata.get("shed_exits", rdf["shed_exit"].sum())),
            valid_answer_rate=float(np.mean(valid_flags)) if valid_flags else float("nan"),
            mean_q_feedback=float(sdata.get("mean_q_feedback", rdf["q_feedback"].mean())),
            live_disagreement_rate=float(np.nanmean(dis_flags)) if any(math.isfinite(x) for x in dis_flags) else float("nan"),
            live_disagreement_both_valid=float(np.mean(both_valid_dis)) if both_valid_dis else float("nan"),
            gold_accuracy_known=float(np.mean(known_gold)) if known_gold else float("nan"),
            gold_known_coverage=float(len(known_gold) / max(1, len(rdf))) if private_gold else 0.0,
            total_generated_tokens=int(tot_gen),
            token_ratio_vs_live_full=(tot_gen / max(1.0, full_tot_tokens)) if math.isfinite(full_tot_tokens) else float("nan"),
            vllm_preemptions_total_delta=float(sdata.get("vllm_preemptions_total_delta", float("nan"))),
            peak_kv_util=float(sdata.get("peak_kv_util", float("nan"))),
            mean_kv_util=float(sdata.get("mean_kv_util", float("nan"))),
            apc_hit_rate=float(sdata.get("apc_hit_rate", float("nan"))),
            wall_makespan_s=float(sdata.get("wall_makespan_s", float("nan"))),
            throughput_req_per_s=float(sdata.get("throughput_req_per_s", float("nan"))),
            mean_policy_cpu_ms=float(sdata.get("mean_policy_cpu_ms", 1000.0 * rdf["policy_cpu_s"].mean())),
            telemetry_failures=int(sdata.get("telemetry_failures", 0)),
            thm1_bound_ok=bool(aud["bound_satisfied"]) if aud is not None else True,
            thm1_barrier_ok=bool(aud["barrier_satisfied"]) if aud is not None else True,
            thm1_identity_res=float(aud["identity_residual"]) if aud is not None else float("nan"),
        )
        summary_rows.append(row)

    # Canonical policy order for clean tables & plots
    order_rank = {
        "full": 0,
        "deer": 1,
        "laser": 2,
        "static_parex": 3,
        "static_parex_shed": 4,
        "static_parex_04": 5,
        "static_parex_04_shed": 6,
        "conparex_uniform": 7,
        "conparex_cold_b0": 8,
        "conparex_no_shed": 9,
        "conparex": 10,
        "lyapunov_parex": 11,
    }
    df_sum = pd.DataFrame(summary_rows)
    df_sum["_rank"] = df_sum["policy_key"].map(lambda k: order_rank.get(k, 99))
    df_sum = df_sum.sort_values(["_rank", "policy_key"]).drop(columns=["_rank"]).reset_index(drop=True)
    df_sum.to_csv(live_dir / "live_comparison_summary.csv", index=False)

    if paired_frames:
        pd.concat(paired_frames, ignore_index=True).to_csv(live_dir / "live_paired_requests.csv", index=False)

    thm1_all_ok = all(bool(a["bound_satisfied"]) and bool(a["barrier_satisfied"]) for a in thm1_audits) if thm1_audits else True
    max_res = max((abs(float(a["identity_residual"])) for a in thm1_audits), default=0.0)
    audit_manifest = dict(
        live_dir=str(live_dir),
        n_policies=int(len(df_sum)),
        policies=df_sum["policy"].tolist(),
        paired_full_present=bool(full_df is not None and not full_df.empty),
        private_gold_loaded=bool(private_gold),
        total_audited_risk_policies=int(len(thm1_audits)),
        theorem1_all_passed=bool(thm1_all_ok),
        max_abs_identity_residual=float(max_res),
        total_telemetry_failures=int(total_telem_failures),
        audits=thm1_audits,
    )
    (live_dir / "live_audit_summary.json").write_text(json.dumps(audit_manifest, indent=2) + "\n", encoding="utf-8")

    if make_plots:
        fig_dir = live_dir / "figures"
        _plot_live_summary(df_sum, fig_dir)
        _plot_live_traces(live_dir, fig_dir)

    return df_sum, audit_manifest


def _plot_live_summary(df: pd.DataFrame, out_dir: Path) -> Optional[Path]:
    if df.empty:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    pols = df["policy"].tolist()
    colors = [_color(p, i) for i, p in enumerate(pols)]
    x = np.arange(len(pols))

    # Panel 1: Live P95 Latency vs Live Disagreement (or P95 bar if no paired Full)
    has_dis = df["live_disagreement_rate"].notna().any()
    if has_dis:
        non_full = df[df["policy_key"] != "full"]
        for i, (_, r) in enumerate(non_full.iterrows()):
            pol = str(r["policy"])
            mk = "*" if pol == "ConPAREX" else ("^" if "+Shed" in pol else "o")
            sz = 170 if pol == "ConPAREX" else 80
            axes[0].scatter(
                [100.0 * r["live_disagreement_rate"]],
                [r["e2e_p95_s"]],
                s=sz,
                marker=mk,
                color=_color(pol, i),
                edgecolor="black",
                linewidth=0.6,
                label=pol,
                zorder=6,
            )
        axes[0].set_xlabel("Live Endpoint Disagreement vs. Live Full (%)")
        axes[0].set_ylabel("Live Wall-Clock P95 Latency (s)")
        axes[0].set_title("Live RTX 4090: Disagreement vs. P95 Latency", fontsize=10.3)
        axes[0].legend(fontsize=7.5, loc="upper right")
    else:
        axes[0].bar(x, df["e2e_p95_s"], color=colors)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(pols, rotation=24, ha="right", fontsize=8)
        axes[0].set_ylabel("Live Wall-Clock P95 Latency (s)")
        axes[0].set_title("Live RTX 4090: P95 End-to-End Latency", fontsize=10.3)
    axes[0].grid(True, alpha=0.25)

    # Panel 2: Live SLO Attainment (%)
    axes[1].bar(x, 100.0 * df["slo_attainment"], color=colors)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(pols, rotation=24, ha="right", fontsize=8)
    axes[1].set_ylabel("Live SLO Attainment (%)")
    axes[1].set_ylim(0.0, 105.0)
    axes[1].set_title("Live RTX 4090: SLO Attainment", fontsize=10.3)
    axes[1].grid(True, axis="y", alpha=0.25)

    # Panel 3: Real vLLM KV Preemptions & Shed Exits
    pre = df["vllm_preemptions_total_delta"].fillna(0.0).to_numpy(float)
    shed = df["shed_exits"].fillna(0.0).to_numpy(float)
    w = 0.38
    axes[2].bar(x - w / 2, pre, width=w, color="#BF616A", label="vLLM KV Preemptions")
    axes[2].bar(x + w / 2, shed, width=w, color="#1F77B4", label="Graceful KV Shed Exits")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(pols, rotation=24, ha="right", fontsize=8)
    axes[2].set_ylabel("Count per Stream")
    axes[2].set_title("Live RTX 4090: Preemptions vs. Graceful Reclamation", fontsize=10.3)
    axes[2].legend(fontsize=8)
    axes[2].grid(True, axis="y", alpha=0.25)

    fig.suptitle("Single-GPU RTX 4090 Live vLLM (APC) Serving Evaluation", fontsize=12, y=1.03)
    return _save(fig, out_dir / "fig_c7_live_gpu_summary")


def _plot_live_traces(live_dir: Path, out_dir: Path) -> Optional[Path]:
    show = [
        ("full", "Full"),
        ("static_parex", "Static-EWMA(s*=0.02)"),
        ("static_parex_shed", "Static-EWMA(s*=0.02)+Shed"),
        ("conparex_cold_b0", "ConPAREX(cold-b0)"),
        ("conparex_no_shed", "ConPAREX(no-shed)"),
        ("conparex", "ConPAREX"),
    ]
    traces: Dict[str, pd.DataFrame] = {}
    for key, label in show:
        tp = live_dir / f"live_{key}_trace.csv"
        if tp.is_file():
            tdf = pd.read_csv(tp)
            if not tdf.empty:
                traces[label] = tdf
    if not traces:
        return None

    fig, axes = plt.subplots(4, 1, figsize=(11.5, 9.0), sharex=True)
    for idx, (lbl, tdf) in enumerate(traces.items()):
        lw = 2.2 if lbl == "ConPAREX" else 1.4
        col = _color(lbl, idx)
        axes[0].plot(tdf["wall_s"], 100.0 * tdf["kv_util"], label=lbl, color=col, linewidth=lw)
        q_tot = tdf["client_waiting"] + tdf["vllm_waiting"]
        axes[1].plot(tdf["wall_s"], q_tot, label=lbl, color=col, linewidth=lw)
        pre_rel = tdf["vllm_preemptions"] - float(tdf["vllm_preemptions"].iloc[0])
        axes[2].plot(tdf["wall_s"], pre_rel, label=lbl, color=col, linewidth=lw)

    axes[0].axhline(92.0, color="#BF616A", linestyle=":", linewidth=1.2, label="KV Reclamation Watermark (92%)")
    axes[0].set_ylabel("vLLM KV Usage (%)")
    axes[0].set_title("Live RTX 4090 GPU KV-Cache Utilization Over Wall-Clock Time", fontsize=10.5)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].grid(True, alpha=0.25)

    axes[1].set_ylabel("Waiting Requests")
    axes[1].set_title("Live Queue Backlog (Client + vLLM Scheduler)", fontsize=10.5)
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].grid(True, alpha=0.25)

    axes[2].set_ylabel("Cumulative Preemptions")
    axes[2].set_title("Real vLLM KV-Cache Preemptions", fontsize=10.5)
    axes[2].legend(fontsize=8, loc="upper left")
    axes[2].grid(True, alpha=0.25)

    if "ConPAREX" in traces:
        dc = traces["ConPAREX"]
        axes[3].plot(dc["wall_s"], 100.0 * dc["s_star"], color="#1F77B4", linewidth=2.2, label="ConPAREX Dynamic s*_t (%)")
        ax3r = axes[3].twinx()
        ax3r.plot(dc["wall_s"], dc["b"], color="#D08770", linestyle="--", linewidth=1.8, label="ConPAREX b_t (SelfCal)")
        if "ConPAREX(cold-b0)" in traces:
            dc_cold = traces["ConPAREX(cold-b0)"]
            ax3r.plot(dc_cold["wall_s"], dc_cold["b"], color="#FF7F0E", linestyle=":", linewidth=1.8, label="ConPAREX(cold-b0) b_t")
        axes[3].set_ylabel("Risk Target s*_t (%)")
        ax3r.set_ylabel("Threshold b_t")
        axes[3].legend(loc="upper left", fontsize=8)
        ax3r.legend(loc="upper right", fontsize=8)
    axes[3].set_xlabel("Live Wall-Clock Serving Time (s)")
    axes[3].set_title("Live ConPAREX Risk-Budget & Threshold Trajectory", fontsize=10.5)
    axes[3].grid(True, alpha=0.25)

    fig.suptitle("Live Single-GPU RTX 4090 Telemetry Under Bursty Reasoning Traffic", fontsize=12, y=1.01)
    return _save(fig, out_dir / "fig_c7_live_gpu_trace")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Offline paired disagreement, gold grading & figures for C7b live runs")
    ap.add_argument("--dir", required=True, help="Live experiment output directory")
    ap.add_argument("--private-gold", default=None, help="Optional private gold JSON from export_prompts")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)

    df_sum, manifest = grade_live_directory(
        Path(a.dir),
        private_gold_path=Path(a.private_gold) if a.private_gold else None,
        make_plots=not a.no_plot,
    )
    cols = [
        c
        for c in (
            "policy",
            "n",
            "e2e_p50_s",
            "e2e_p95_s",
            "slo_attainment",
            "live_disagreement_rate",
            "mean_q_feedback",
            "gold_accuracy_known",
            "gold_known_coverage",
            "token_ratio_vs_live_full",
            "vllm_preemptions_total_delta",
            "shed_exits",
            "mean_policy_cpu_ms",
        )
        if c in df_sum.columns
    ]
    print(df_sum[cols].to_string(index=False))
    print("\nAudit:", json.dumps({k: v for k, v in manifest.items() if k != "audits"}, indent=2))
    if not manifest["theorem1_all_passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
