"""Comprehensive tests for ConPAREX API, C1-C6 suite, plotting, dual audits, and live runner policy builder."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dynamic_parex.cli import main as cli_main
from dynamic_parex.conparex import ConParexConfig, make_conparex
from dynamic_parex.conparex_suite import default_load_profile_for_model
from dynamic_parex.live.vllm_runner import _build_live_policy
from dynamic_parex.simulator import EdgeGPUSimulator
from dynamic_parex.store_adapter import generate_synthetic_cell
from dynamic_parex.types import HardwareProfile
from dynamic_parex.workloads import build_bursty_wave_workload, estimate_full_capacity_rps


def test_conparex_factory_and_oscillation_diagnostics():
    """Verify canonical unified ConPAREX defaults (dual risk-density allocation, g=1.0, self-cal b0, KV shedding)."""
    pol = make_conparex()
    assert pol.name == "ConPAREX"
    assert pol.supports_kv_shedding is True
    assert pol.cfg.self_calibrate_b0 is True
    assert pol.cfg.live_threshold is True
    assert pol.cfg.tail_alpha_pk == 3.0
    assert pol.cfg.tail_alpha_cong == 5.0
    assert pol.cfg.shed_criterion == "risk_density"
    assert pol.cfg.shed_on_projected_oom is True
    assert pol.scheduler_kind == "simple_load"
    assert abs((pol.ctrl.eta / pol.ctrl.s_scale) - 1.0) < 1e-12

    pol_unif = make_conparex(
        live_threshold=False, tail_alpha_pk=0.0, tail_alpha_cong=0.0, shed_criterion="min_risk", shed_on_projected_oom=False
    )
    assert "uniform" in pol_unif.name

    pol_cold = make_conparex(self_calibrate_b0=False)
    assert pol_cold.name == "ConPAREX(cold-b0)"
    assert pol_cold.cfg.self_calibrate_b0 is False

    pol_ns = make_conparex(enable_kv_shedding=False)
    assert pol_ns.name == "ConPAREX(no-shed)"
    assert pol_ns.supports_kv_shedding is False

    # Live runner accepts conparex, conparex_uniform, conparex_cold_b0 & conparex_no_shed cleanly
    lp = _build_live_policy("conparex", slo_s=45.0, V=5.0)
    assert lp.name == "ConPAREX" and lp.supports_kv_shedding is True and lp.cfg.self_calibrate_b0 is True and lp.cfg.live_threshold is True
    lp_unif = _build_live_policy("conparex_uniform", slo_s=45.0, V=5.0)
    assert lp_unif.name == "ConPAREX(uniform)" and lp_unif.cfg.live_threshold is False
    lp_cold = _build_live_policy("conparex_cold_b0", slo_s=45.0, V=5.0)
    assert lp_cold.name == "ConPAREX(cold-b0)" and lp_cold.supports_kv_shedding is True and lp_cold.cfg.self_calibrate_b0 is False
    lp_ns = _build_live_policy("conparex_no_shed", slo_s=45.0, V=5.0)
    assert lp_ns.supports_kv_shedding is False

    # Check simulator separates generated_tokens from recompute_tokens and reports oscillation stats
    cell = generate_synthetic_cell(n_questions=130, domain="synthetic_cp", seed=17, mean_natural_tokens=3200.0)
    hw = HardwareProfile(name="cp_tight", kv_capacity_tokens=16384, max_batch_size=12, slo_e2e_s=45.0)
    views = [(q, cell.budgets[i % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
    cap = estimate_full_capacity_rps(cell.trajectories, views, hw)
    wl = build_bursty_wave_workload(cell, base_capacity_rps=cap * 1.15, order_seed=0, max_requests=120)

    res = EdgeGPUSimulator(cell.trajectories, hw, measure_policy_cpu=True).run(pol, wl)
    assert pol.b0_calibrated is not None
    assert 0.01 <= pol.b0_calibrated <= 0.25
    assert res.summary["gpu_conservation_err_s"] < 1e-10
    assert res.summary["timing_conservation_err_s"] < 1e-10
    assert res.theorem1_audit["bound_satisfied"] is True
    assert res.theorem1_audit["barrier_satisfied"] is True
    assert np.isfinite(res.summary["mean_abs_dlog_b"])
    assert np.isfinite(res.summary["generated_token_ratio_vs_ref"])
    assert res.summary["generated_token_ratio_vs_ref"] <= res.summary["token_ratio_vs_ref"] + 1e-12
    for o in res.outcomes:
        assert o.generated_tokens == o.reasoning_tokens + o.readout_tokens
        assert o.total_tokens == o.generated_tokens + o.recompute_tokens


def test_default_load_profiles_transparent():
    r1 = default_load_profile_for_model("r1-distill-llama-8b")
    qw = default_load_profile_for_model("qwen3.5-9b")
    assert max(qw["c1_loads"]) > max(r1["c1_loads"])
    assert 1.0 in qw["c2_bursty_scales"] and 2.5 in qw["c2_bursty_scales"]


def test_cli_conparex_smoke_c1_to_c6_and_plots(tmp_path: Path):
    """Full end-to-end verification of ConPAREX C1-C6 suite, tables, figures, and dual audits."""
    out_dir = tmp_path / "conparex_smoke"
    rc = cli_main(["conparex-smoke", "--out", str(out_dir)])
    assert rc == 0

    audit = json.loads((out_dir / "conparex_audit_summary.json").read_text(encoding="utf-8"))
    assert audit["data_kind"] == "synthetic_smoke_only"
    assert audit["suite"] == "ConPAREX_C1_C6"
    assert audit["theorem1_all_passed"] is True
    assert audit["resource_conservation_passed"] is True
    assert audit["max_abs_identity_residual"] < 1e-10
    assert audit["max_gpu_conservation_err_s"] < 1e-9
    assert audit["max_timing_conservation_err_s"] < 1e-9

    # Verify concurrent Full ratio == 1.0 on C1, C2, C3, C4, C6
    for csv_rel in (
        "C1/c1_capacity_sweep.csv",
        "C2/c2_bursty_pareto.csv",
        "C3/c3_kv_factorial.csv",
        "C4/c4_domain_shift_overall.csv",
        "C6/c6_smax_sensitivity.csv",
    ):
        df = pd.read_csv(out_dir / csv_rel)
        full_ratios = df[df["policy"] == "Full"]["gpu_time_ratio_vs_concurrent_full"].to_numpy(float)
        assert len(full_ratios) > 0
        assert np.allclose(full_ratios, 1.0, atol=1e-12), f"Full concurrent ratio != 1.0 in {csv_rel}"

    for rel in (
        "theorem_audit_summary.json",
        "conparex_audit_summary.json",
        "C1/c1_capacity_sweep.csv",
        "C1/c1_capacity_sweep_mean.csv",
        "C2/c2_bursty_pareto.csv",
        "C2/c2_matched_disagreement.csv",
        "C2/c2_bursty_traces_seed0.csv.gz",
        "C3/c3_kv_factorial.csv",
        "C3/c3_factorial_deltas.csv",
        "C3/c3_interactions.csv",
        "C4/c4_domain_shift_overall.csv",
        "C4/c4_domain_shift_by_stage.csv",
        "C5/c5_gain_stability.csv",
        "C5/c5_concurrency_scaling.csv",
        "C6/c6_smax_sensitivity.csv",
        "figures/fig_c1_capacity.png",
        "figures/fig_c2_pareto.png",
        "figures/fig_c2_dynamics.png",
        "figures/fig_c3_kv_cannibalization_synergy.png",
        "figures/fig_c4_domain_shift.png",
        "figures/fig_c5_gain_stability_theorems.png",
        "figures/fig_c6_smax_frontier.png",
    ):
        assert (out_dir / rel).is_file(), f"missing expected ConPAREX artifact: {rel}"


def test_c2f_fair_controls_and_plot(tmp_path: Path):
    """Verify C2F runs full 6-point Static-EWMA+Shed, 5-point DEER, 4-point LASER sweeps and plots cleanly."""
    from dynamic_parex.conparex_suite import run_c2f_fair_controls, write_conparex_audit
    from dynamic_parex.plotting_conparex import plot_all_conparex

    cell = generate_synthetic_cell(n_questions=100, domain="synthetic_c2f", seed=29, mean_natural_tokens=3000.0)
    hw = HardwareProfile(name="c2f_hw", kv_capacity_tokens=24576, max_batch_size=12, slo_e2e_s=45.0)
    out = tmp_path / "cell_c2f"
    df, df_m, audits = run_c2f_fair_controls(
        cell, hw, out / "C2F", bursty_scale=1.0, order_seeds=(0,), max_requests=90, include_mmbp=False
    )
    fams = set(df["family"].unique())
    assert {"static_ewma_sweep", "static_ewma_shed_sweep", "deer_sweep", "laser_sweep", "conparex", "conparex_ablation", "lyapunov_comp"} <= fams
    assert len(df[df["family"] == "static_ewma_shed_sweep"]) == 6
    assert len(df[df["family"] == "deer_sweep"]) == 5
    assert len(df[df["family"] == "laser_sweep"]) == 4
    assert not df_m.empty
    assert {"static_ewma_shed_sweep", "static_ewma_sweep", "deer_sweep", "laser_sweep"} <= set(df_m["reference_family"].unique())
    assert "runnable_cons_policy" in df_m.columns and "runnable_nearest_policy" in df_m.columns

    manifest = write_conparex_audit(out, audits, [df], extra_meta=dict(data_kind="synthetic_smoke_only"))
    assert manifest["theorem1_all_passed"] is True
    assert manifest["resource_conservation_passed"] is True

    figs = plot_all_conparex(out)
    assert any(p.name == "fig_c2f_fair_frontiers.png" for p in figs)
    assert (out / "figures" / "fig_c2f_fair_frontiers.pdf").is_file()


def test_b0_ablation_and_plot(tmp_path: Path):
    """Verify B0 ablation compares native SelfCal-b0 vs cold b0=s_min across horizons & KV pools and plots cleanly."""
    from dynamic_parex.conparex_suite import run_b0_ablation, write_conparex_audit
    from dynamic_parex.plotting_conparex import plot_all_conparex

    cell = generate_synthetic_cell(n_questions=100, domain="synthetic_b0", seed=37, mean_natural_tokens=3000.0)
    hw = HardwareProfile(name="b0_hw", kv_capacity_tokens=32768, max_batch_size=12, slo_e2e_s=45.0)
    out = tmp_path / "cell_b0"
    df, audits = run_b0_ablation(
        cell, hw, out / "B0", horizons=(60, 100), order_seeds=(0,)
    )
    assert not df.empty
    assert {"ConPAREX", "ConPAREX(cold-b0)", "Static-EWMA(s*=0.02)+Shed", "DEER@0.95"} <= set(df["policy"].unique())
    assert (out / "B0" / "b0_ablation.csv").is_file()
    assert (out / "B0" / "b0_ablation_mean.csv").is_file()
    assert (out / "B0" / "b0_ablation_deltas.csv").is_file()
    b0_warm = df[df["policy"] == "ConPAREX"]["b0_calibrated"].to_numpy(float)
    assert np.isfinite(b0_warm).all() and (b0_warm >= 0.01).all() and (b0_warm <= 0.25).all()
    b0_cold = df[df["policy"] == "ConPAREX(cold-b0)"]["b0_calibrated"].to_numpy(float)
    assert np.isnan(b0_cold).all()

    manifest = write_conparex_audit(out, audits, [df], extra_meta=dict(data_kind="synthetic_smoke_only"))
    assert manifest["theorem1_all_passed"] is True
    assert manifest["resource_conservation_passed"] is True

    figs = plot_all_conparex(out)
    assert any(p.name == "fig_b0_ablation.png" for p in figs)
    assert (out / "figures" / "fig_b0_ablation.pdf").is_file()
