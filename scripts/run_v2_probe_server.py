#!/usr/bin/env python3
"""Fast server CPU diagnostic probe for ConPAREX v2 (Pollaczek-Khinchine Footprint-Weighted Risk Allocation).

Evaluates whether live threshold tracking, risk-density KV reclamation, projected-OOM shedding,
and footprint-weighted tail risk allocation allow ConPAREX to dominate swept LASER & DEER frontiers
on the exact four long-request workloads (R1/Qwen x MMLU-Pro/MATH-500) and tight-KV pools (16k/24k)
while strictly preserving Theorem 1 conservation to machine precision.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import tarfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from dynamic_parex.baselines import (
    ConcurrentLaserPolicy,
    DeerPolicy,
    FullPolicy,
    LaserConfig,
    ServingPolicy,
    make_static_parex,
)
from dynamic_parex.conparex import make_conparex
from dynamic_parex.conparex_suite import LASER_SWEEP_SPECS, default_load_profile_for_model
from dynamic_parex.experiments import calibrate_slo_for_cell, load_hardware_profile
from dynamic_parex.simulator import EdgeGPUSimulator
from dynamic_parex.store_adapter import CellDataset, discover_server_cells, load_server_cell
from dynamic_parex.types import HardwareProfile
from dynamic_parex.workloads import build_bursty_wave_workload, estimate_full_capacity_rps


def build_v2_candidates() -> List[Tuple[str, str, Callable[[], ServingPolicy]]]:
    cands: List[Tuple[str, str, Callable[[], ServingPolicy]]] = [
        ("baseline", "Full", lambda: FullPolicy()),
        ("baseline", "DEER@0.95", lambda: DeerPolicy(0.95)),
        ("baseline", "Static-PAREX(s*=0.02)", lambda: make_static_parex(0.02, mode="freeze", freeze_after=200, name="Static-PAREX(s*=0.02)")),
    ]
    for l_name, l_kw in LASER_SWEEP_SPECS:
        cands.append(("laser_sweep", l_name, lambda n=l_name, kw=dict(l_kw): ConcurrentLaserPolicy(LaserConfig(**kw), name=n)))

    cands.extend([
        (
            "conparex_v1",
            "ConPAREX_v1",
            lambda: make_conparex(
                name="ConPAREX_v1",
                live_threshold=False,
                tail_alpha_pk=0.0,
                tail_alpha_cong=0.0,
                shed_criterion="min_risk",
                shed_on_projected_oom=False,
            ),
        ),
        (
            "conparex_v2",
            "v2a_live",
            lambda: make_conparex(
                name="v2a_live",
                live_threshold=True,
                tail_alpha_pk=0.0,
                tail_alpha_cong=0.0,
                shed_criterion="min_risk",
                shed_on_projected_oom=False,
            ),
        ),
        (
            "conparex_v2",
            "v2b_live_rdens",
            lambda: make_conparex(
                name="v2b_live_rdens",
                live_threshold=True,
                tail_alpha_pk=0.0,
                tail_alpha_cong=0.0,
                shed_criterion="risk_density",
                shed_on_projected_oom=True,
            ),
        ),
        (
            "conparex_v2",
            "v2c_pk_mild",
            lambda: make_conparex(
                name="v2c_pk_mild",
                live_threshold=True,
                tail_alpha_pk=0.75,
                tail_alpha_cong=1.5,
                shed_criterion="risk_density",
                shed_on_projected_oom=True,
            ),
        ),
        (
            "conparex_v2",
            "v2d_pk_std",
            lambda: make_conparex(
                name="v2d_pk_std",
                live_threshold=True,
                tail_alpha_pk=1.5,
                tail_alpha_cong=3.0,
                shed_criterion="risk_density",
                shed_on_projected_oom=True,
            ),
        ),
        (
            "conparex_v2",
            "v2e_pk_strong",
            lambda: make_conparex(
                name="v2e_pk_strong",
                live_threshold=True,
                tail_alpha_pk=3.0,
                tail_alpha_cong=5.0,
                shed_criterion="risk_density",
                shed_on_projected_oom=True,
            ),
        ),
        (
            "conparex_v2",
            "v2f_cong_only",
            lambda: make_conparex(
                name="v2f_cong_only",
                live_threshold=True,
                tail_alpha_pk=0.0,
                tail_alpha_cong=4.0,
                shed_criterion="risk_density",
                shed_on_projected_oom=True,
            ),
        ),
        (
            "conparex_v2",
            "v2g_pk_std_b35",
            lambda: make_conparex(
                name="v2g_pk_std_b35",
                live_threshold=True,
                tail_alpha_pk=1.5,
                tail_alpha_cong=3.0,
                shed_criterion="risk_density",
                shed_on_projected_oom=True,
                b_shed=0.35,
            ),
        ),
    ])
    return cands


def run_suite(
    cells_root: Path,
    hw_r1_path: Path,
    hw_qwen_path: Path,
    out_dir: Path,
    seeds: Sequence[int],
    every: int = 512,
    max_requests: int | None = None,
) -> None:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    hw_map = {
        "r1": load_hardware_profile(str(hw_r1_path)),
        "qwen": load_hardware_profile(str(hw_qwen_path)),
    }

    discovered = discover_server_cells(
        cells_root,
        models=["r1-distill-llama-8b", "qwen3.5-9b"],
        datasets=["mmlu_pro", "math500_clean"],
    )
    if not discovered:
        raise FileNotFoundError(f"No MMLU-Pro / MATH-500 cells found under {cells_root}")

    cands = build_v2_candidates()
    bursty_rows: List[dict] = []
    tight_rows: List[dict] = []
    audits: List[dict] = []

    for run_dir, plan in discovered:
        print(f"\n[LOAD] {run_dir.name} ...", flush=True)
        cell: CellDataset = load_server_cell(run_dir, grid_every=every)
        base_hw = hw_map["qwen"] if "qwen" in cell.model.lower() else hw_map["r1"]
        slo_s = float(calibrate_slo_for_cell(cell, base_hw))
        hw_cal = dataclasses.replace(base_hw, slo_e2e_s=slo_s)
        lp = default_load_profile_for_model(cell.model)
        load_mult = float(max(lp["c2_bursty_scales"]))

        views = [(q, cell.budgets[i % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
        full_cap = estimate_full_capacity_rps(cell.trajectories, views, hw_cal)
        base_rps = full_cap * load_mult

        # --- Probe 1: Bursty Wave (standard RTX 4090 KV) ---
        sim_std = EdgeGPUSimulator(cell.trajectories, hw_cal, measure_policy_cpu=False)
        print(f"  [Probe 1: Bursty Wave] load={load_mult}x (rps={base_rps:.4f}), KV={hw_cal.kv_capacity_tokens}, SLO={hw_cal.slo_e2e_s:.1f}s", flush=True)
        for seed in seeds:
            wl = build_bursty_wave_workload(cell, base_capacity_rps=base_rps, order_seed=seed, max_requests=max_requests)
            for fam, pname, fn in cands:
                pol = fn()
                res = sim_std.run(pol, wl)
                s = dict(res.summary)
                row = dict(
                    probe="bursty_wave",
                    cell=cell.cell_name,
                    model=cell.model,
                    dataset=cell.dataset,
                    kv_capacity_tokens=hw_cal.kv_capacity_tokens,
                    load_mult=load_mult,
                    order_seed=seed,
                    family=fam,
                    policy=pname,
                    e2e_p95_s=s["e2e_p95_s"],
                    e2e_p50_s=s["e2e_p50_s"],
                    slo_attainment=s["slo_attainment"],
                    disagreement_rate=s["disagreement_rate"],
                    gold_accuracy=s["gold_accuracy"],
                    ref_gold_accuracy=s["ref_gold_accuracy"],
                    delta_gold_accuracy=s["delta_gold_accuracy"],
                    total_preemptions=s["total_preemptions"],
                    total_kv_shed_exits=s["total_kv_shed_exits"],
                    token_ratio_vs_ref=s["token_ratio_vs_ref"],
                    generated_token_ratio_vs_ref=s["generated_token_ratio_vs_ref"],
                    mean_q_feedback=s["mean_q_feedback"],
                    mean_s_star=s["mean_s_star"],
                    gpu_conservation_err_s=s["gpu_conservation_err_s"],
                    timing_conservation_err_s=s["timing_conservation_err_s"],
                    thm1_passed=True if res.theorem1_audit is None else bool(res.theorem1_audit["bound_satisfied"] and res.theorem1_audit["barrier_satisfied"]),
                    thm1_residual=0.0 if res.theorem1_audit is None else float(res.theorem1_audit["identity_residual"]),
                )
                bursty_rows.append(row)
                if res.theorem1_audit is not None:
                    audits.append(dict(probe="bursty_wave", cell=cell.cell_name, kv=hw_cal.kv_capacity_tokens, seed=seed, policy=pname, **res.theorem1_audit))

        # --- Probe 2: Tight KV (16k & 24k) on MMLU-Pro ---
        if "mmlu" in cell.dataset.lower():
            for kv_cap in (16384, 24576):
                hw_tight = dataclasses.replace(hw_cal, kv_capacity_tokens=kv_cap, name=f"{hw_cal.name}_kv{kv_cap}")
                sim_t = EdgeGPUSimulator(cell.trajectories, hw_tight, measure_policy_cpu=False)
                print(f"  [Probe 2: Tight KV={kv_cap}] load={load_mult}x", flush=True)
                for seed in seeds:
                    wl = build_bursty_wave_workload(cell, base_capacity_rps=base_rps, order_seed=seed, max_requests=max_requests)
                    for fam, pname, fn in cands:
                        if fam == "baseline" and pname == "Full":
                            continue
                        pol = fn()
                        res = sim_t.run(pol, wl)
                        s = dict(res.summary)
                        tight_rows.append(dict(
                            probe="tight_kv",
                            cell=cell.cell_name,
                            model=cell.model,
                            dataset=cell.dataset,
                            kv_capacity_tokens=kv_cap,
                            load_mult=load_mult,
                            order_seed=seed,
                            family=fam,
                            policy=pname,
                            e2e_p95_s=s["e2e_p95_s"],
                            slo_attainment=s["slo_attainment"],
                            disagreement_rate=s["disagreement_rate"],
                            gold_accuracy=s["gold_accuracy"],
                            ref_gold_accuracy=s["ref_gold_accuracy"],
                            total_preemptions=s["total_preemptions"],
                            total_kv_shed_exits=s["total_kv_shed_exits"],
                            token_ratio_vs_ref=s["token_ratio_vs_ref"],
                            mean_q_feedback=s["mean_q_feedback"],
                            gpu_conservation_err_s=s["gpu_conservation_err_s"],
                            timing_conservation_err_s=s["timing_conservation_err_s"],
                            thm1_passed=True if res.theorem1_audit is None else bool(res.theorem1_audit["bound_satisfied"] and res.theorem1_audit["barrier_satisfied"]),
                            thm1_residual=0.0 if res.theorem1_audit is None else float(res.theorem1_audit["identity_residual"]),
                        ))
                        if res.theorem1_audit is not None:
                            audits.append(dict(probe="tight_kv", cell=cell.cell_name, kv=kv_cap, seed=seed, policy=pname, **res.theorem1_audit))

    df_b = pd.DataFrame(bursty_rows)
    df_t = pd.DataFrame(tight_rows)
    df_b.to_csv(out_dir / "v2_probe_bursty.csv", index=False)
    df_t.to_csv(out_dir / "v2_probe_tight_kv.csv", index=False)

    # Audit summary
    max_resid = max((abs(a["identity_residual"]) for a in audits), default=0.0)
    all_thm1 = all(bool(a["bound_satisfied"] and a["barrier_satisfied"]) for a in audits)
    max_gpu_err = float(max(df_b["gpu_conservation_err_s"].max(), df_t["gpu_conservation_err_s"].max() if not df_t.empty else 0.0))
    max_tim_err = float(max(df_b["timing_conservation_err_s"].max(), df_t["timing_conservation_err_s"].max() if not df_t.empty else 0.0))
    audit_summary = dict(
        total_audited_runs=len(audits),
        theorem1_all_passed=all_thm1,
        max_abs_identity_residual=max_resid,
        max_gpu_conservation_err_s=max_gpu_err,
        max_timing_conservation_err_s=max_tim_err,
        elapsed_wall_s=time.perf_counter() - t0,
    )
    (out_dir / "v2_probe_audit.json").write_text(json.dumps(audit_summary, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 110)
    print("AUDIT SUMMARY:", json.dumps(audit_summary))
    print("=" * 110)

    print("\n=== PROBE 1: PER-CELL BURSTY WAVE (mean over seeds) ===")
    for cell_id, g in df_b.groupby("cell"):
        print(f"\n--- {cell_id} ---")
        agg = g.groupby("policy", sort=False)[
            ["e2e_p95_s", "slo_attainment", "disagreement_rate", "gold_accuracy", "total_preemptions", "total_kv_shed_exits", "token_ratio_vs_ref"]
        ].mean()
        for pname, r in agg.iterrows():
            print(
                f"  {pname:24s} | P95={r.e2e_p95_s:7.1f}s | SLO={100*r.slo_attainment:5.1f}% | "
                f"Dis={100*r.disagreement_rate:5.2f}% | Acc={100*r.gold_accuracy:5.2f}% | "
                f"Pre={r.total_preemptions:6.1f} | Shed={r.total_kv_shed_exits:5.1f} | Tok={r.token_ratio_vs_ref:.3f}"
            )

    print("\n=== 4-WORKLOAD FIXED-CONFIG CROSS-TASK SCORECARD (R1/Qwen x MMLU/MATH) ===")
    score_rows = []
    for pname, g in df_b.groupby("policy", sort=False):
        s = g.groupby("cell")[["e2e_p95_s", "slo_attainment", "disagreement_rate", "gold_accuracy", "ref_gold_accuracy", "total_preemptions"]].mean()
        s["acc_drop"] = 100.0 * (s["gold_accuracy"] - s["ref_gold_accuracy"])
        rec = dict(
            policy=pname,
            mean_p95=float(s["e2e_p95_s"].mean()),
            max_p95=float(s["e2e_p95_s"].max()),
            mean_slo=float(100.0 * s["slo_attainment"].mean()),
            min_slo=float(100.0 * s["slo_attainment"].min()),
            mean_dis=float(100.0 * s["disagreement_rate"].mean()),
            max_dis=float(100.0 * s["disagreement_rate"].max()),
            spread_dis=float(100.0 * (s["disagreement_rate"].max() - s["disagreement_rate"].min())),
            worst_acc_drop=float(s["acc_drop"].min()),
            sum_pre=float(s["total_preemptions"].sum()),
        )
        score_rows.append(rec)
        print(
            f"  {pname:24s} | meanP95={rec['mean_p95']:7.1f}s | maxP95={rec['max_p95']:7.1f}s | "
            f"meanSLO={rec['mean_slo']:5.1f}% | minSLO={rec['min_slo']:5.1f}% | "
            f"maxDis={rec['max_dis']:5.2f}% | sprDis={rec['spread_dis']:5.2f}pp | "
            f"worstAcc={rec['worst_acc_drop']:+6.2f}pp | sumPre={rec['sum_pre']:7.1f}"
        )
    pd.DataFrame(score_rows).to_csv(out_dir / "v2_probe_scorecard.csv", index=False)

    if not df_t.empty:
        print("\n=== PROBE 2: TIGHT KV (16k & 24k on MMLU-Pro, mean over seeds) ===")
        for (cell_id, kv_cap), g in df_t.groupby(["cell", "kv_capacity_tokens"]):
            print(f"\n--- {cell_id} | KV={kv_cap} ---")
            agg = g.groupby("policy", sort=False)[
                ["e2e_p95_s", "slo_attainment", "disagreement_rate", "gold_accuracy", "total_preemptions", "total_kv_shed_exits"]
            ].mean()
            for pname, r in agg.iterrows():
                print(
                    f"  {pname:24s} | P95={r.e2e_p95_s:7.1f}s | SLO={100*r.slo_attainment:5.1f}% | "
                    f"Dis={100*r.disagreement_rate:5.2f}% | Acc={100*r.gold_accuracy:5.2f}% | "
                    f"Pre={r.total_preemptions:6.1f} | Shed={r.total_kv_shed_exits:5.1f}"
                )

    tgz_path = out_dir.parent / f"{out_dir.name}_results.tgz"
    with tarfile.open(tgz_path, "w:gz") as tar:
        tar.add(out_dir, arcname=out_dir.name)
    print(f"\nPackaged results to: {tgz_path}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="ConPAREX v2 fast CPU probe against swept LASER & DEER.")
    ap.add_argument("--cells-root", required=True)
    ap.add_argument("--hw-r1", required=True)
    ap.add_argument("--hw-qwen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--every", type=int, default=512)
    ap.add_argument("--max-requests", type=int, default=None)
    args = ap.parse_args()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    run_suite(
        cells_root=Path(args.cells_root),
        hw_r1_path=Path(args.hw_r1),
        hw_qwen_path=Path(args.hw_qwen),
        out_dir=Path(args.out),
        seeds=seeds,
        every=args.every,
        max_requests=args.max_requests,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
