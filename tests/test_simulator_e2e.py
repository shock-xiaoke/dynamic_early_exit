"""End-to-end synthetic smoke test covering E1-E6, CLI, plotting, and live helper parsing."""
from __future__ import annotations

import json
from pathlib import Path

from dynamic_parex.cli import main as cli_main
from dynamic_parex.live.calibrate_gpu import parse_vllm_kv_usage
from dynamic_parex.live.vllm_runner import compute_geomean_confidence, extract_boxed_answer


def test_cli_smoke_e1_to_e6_and_plots(tmp_path: Path):
    out_dir = tmp_path / "smoke_out"
    rc = cli_main(["smoke", "--out", str(out_dir)])
    assert rc == 0

    audit_path = out_dir / "theorem_audit_summary.json"
    assert audit_path.is_file()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["data_kind"] == "synthetic_smoke_only"
    assert audit["total_audited_runs"] > 10
    assert audit["theorem1_all_passed"] is True
    assert audit["max_abs_identity_residual"] < 1e-10

    for rel in (
        "E1/e1_capacity_sweep.csv",
        "E2/e2_bursty_summary.csv",
        "E2/e2_bursty_traces.csv.gz",
        "E3/e3_domain_shift_overall.csv",
        "E3/e3_domain_shift_by_stage.csv",
        "E4/e4_lyapunov_tradeoff.csv",
        "E5/e5_kv_shedding.csv",
        "E6/e6_theorem_audit.csv",
        "figures/fig_e1_capacity_region.png",
        "figures/fig_e2_bursty_bursty_wave.png",
        "figures/fig_e3_domain_shift.png",
        "figures/fig_e4_lyapunov_tradeoff.png",
        "figures/fig_e5_kv_shedding.png",
        "figures/fig_e6_theorem_verification.png",
    ):
        assert (out_dir / rel).is_file(), f"missing expected output: {rel}"


def test_live_vllm_parsers():
    sample_metrics = """
# HELP vllm:gpu_cache_usage_perc GPU KV-cache usage.
vllm:gpu_cache_usage_perc{model_name="r1"} 0.845
vllm:num_requests_running{model_name="r1"} 9.0
vllm:num_requests_waiting{model_name="r1"} 4.0
vllm:num_preemptions_total{model_name="r1"} 2.0
"""
    m = parse_vllm_kv_usage(sample_metrics)
    assert abs(m["kv_util"] - 0.845) < 1e-9
    assert m["running"] == 9
    assert m["waiting"] == 4
    assert m["preemptions"] == 2.0

    assert extract_boxed_answer("Therefore the answer is \\boxed{\\frac{3}{4}}.") == "\\frac{3}{4}"
    assert extract_boxed_answer("No boxed answer") is None
    assert abs(compute_geomean_confidence([-0.1, -0.1]) - 0.9048374180359595) < 1e-9
