"""C7a: Live edge GPU microbenchmark to calibrate continuous-batching decode, KV, and APC parameters.

Measures real wall-clock decode step latency across batch sizes m in {1, 2, 4, 8, 12, 16} and
context lengths, fits (base_tpot_s, batch_alpha, kv_alpha) by OLS, measures Automatic Prefix
Caching (APC) trial readout speedup across cold vs warm probes, and writes a calibrated
HardwareProfile JSON ready for both Phase 0 simulator validation and C7b arrival-rate calibration.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import time
import urllib.request
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..experiments import calibrate_slo_for_cell
from ..store_adapter import load_server_cell
from ..types import HardwareProfile
from ..workloads import estimate_full_capacity_rps


def _post_json(url: str, payload: dict, timeout_s: float = 300.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_text(url: str, timeout_s: float = 10.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8")


def parse_vllm_kv_usage(metrics_text: str) -> dict:
    """Extract live KV occupancy, running/waiting counts, preemptions, and APC counters from vLLM /metrics."""
    out = dict(
        kv_util=0.0,
        running=0,
        waiting=0,
        preemptions=0.0,
        prefix_cache_hits=0.0,
        prefix_cache_queries=0.0,
        prefix_cache_hit_rate=float("nan"),
    )
    for line in metrics_text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        key, val = parts[0], parts[-1]
        try:
            fval = float(val)
        except ValueError:
            continue
        if key.startswith("vllm:gpu_cache_usage_perc") or key.startswith("vllm:kv_cache_usage_perc"):
            out["kv_util"] = fval
        elif key.startswith("vllm:num_requests_running"):
            out["running"] = int(round(fval))
        elif key.startswith("vllm:num_requests_waiting"):
            out["waiting"] = int(round(fval))
        elif key.startswith("vllm:num_preemptions_total"):
            out["preemptions"] = fval
        elif key.startswith("vllm:gpu_prefix_cache_hits_total") or key.startswith("vllm:prefix_cache_hits_total"):
            out["prefix_cache_hits"] = fval
        elif key.startswith("vllm:gpu_prefix_cache_queries_total") or key.startswith("vllm:prefix_cache_queries_total"):
            out["prefix_cache_queries"] = fval
        elif key.startswith("vllm:gpu_prefix_cache_hit_rate") or key.startswith("vllm:prefix_cache_hit_rate"):
            out["prefix_cache_hit_rate"] = fval
    return out


def benchmark_vllm_http(
    base_url: str,
    model: str,
    batch_sizes: Sequence[int] = (1, 2, 4, 8, 12),
    prompt_words: Sequence[int] = (200, 800, 1600),
    decode_tokens: int = 128,
    apc_trials: int = 3,
    kv_capacity_tokens: int = 46080,
) -> dict:
    """Probe concurrent decode scaling and prefix-cached trial readout latency against live vLLM."""
    comp_url = base_url.rstrip("/") + "/v1/completions"
    met_url = base_url.rstrip("/") + "/metrics"
    rows: List[dict] = []

    def one_call(prompt_text: str, max_tok: int, temp: float = 0.0) -> Tuple[float, int]:
        t0 = time.perf_counter()
        res = _post_json(
            comp_url,
            dict(
                model=model,
                prompt=prompt_text,
                max_tokens=max_tok,
                temperature=temp,
                ignore_eos=True,
            ),
        )
        dt = time.perf_counter() - t0
        tok = int(res.get("usage", {}).get("completion_tokens", max_tok))
        return dt, tok

    # Warmup
    one_call("Solve 12 + 34 step by step.", 32)

    for pw in prompt_words:
        base_prompt = ("Consider the algebraic recurrence x_{n+1} = 2 x_n + 1. " * (pw // 8 + 1))[: pw * 6]
        for m in batch_sizes:
            prompts = [f"[req {i} salt {pw}_{m}_{int(time.time())}] " + base_prompt for i in range(m)]
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=m) as ex:
                futs = [ex.submit(one_call, p, decode_tokens, 0.0) for p in prompts]
                res_list = [f.result() for f in futs]
            wall = time.perf_counter() - t0
            mean_lat = float(np.mean([r[0] for r in res_list]))
            tot_tok = sum(r[1] for r in res_list)
            tpot = mean_lat / max(1, decode_tokens)
            try:
                met = parse_vllm_kv_usage(_get_text(met_url))
            except Exception:
                met = dict(kv_util=0.0, running=0, waiting=0, preemptions=0.0, prefix_cache_hits=0.0, prefix_cache_queries=0.0)
            rows.append(
                dict(
                    prompt_words=int(pw),
                    batch_size=int(m),
                    decode_tokens=int(decode_tokens),
                    wall_s=wall,
                    mean_req_s=mean_lat,
                    tpot_s=tpot,
                    agg_tok_per_s=tot_tok / max(1e-6, wall),
                    kv_util_post=met["kv_util"],
                )
            )

    # Measure prefix-cached trial readout latency across multiple fresh cold/warm pairs
    try:
        met_before_apc = parse_vllm_kv_usage(_get_text(met_url))
    except Exception:
        met_before_apc = dict(prefix_cache_hits=0.0, prefix_cache_queries=0.0)

    cold_times: List[float] = []
    warm_times: List[float] = []
    salt_base = int(time.time() * 1000) % 1000000
    for tr_i in range(max(1, int(apc_trials))):
        long_prefix = (
            f"[apc_trial_{salt_base}_{tr_i}] "
            + ("Step-by-step algebra derivation: " * 250)
            + "\n</think>\n\nThe final answer is \\boxed{"
        )
        c_s, _ = one_call(long_prefix, 24, 0.0)
        w_s, _ = one_call(long_prefix, 24, 0.0)
        cold_times.append(c_s)
        warm_times.append(w_s)

    try:
        met_after_apc = parse_vllm_kv_usage(_get_text(met_url))
    except Exception:
        met_after_apc = met_before_apc

    cold_med = float(np.median(cold_times))
    warm_med = float(np.median(warm_times))
    dq = float(met_after_apc.get("prefix_cache_queries", 0.0) - met_before_apc.get("prefix_cache_queries", 0.0))
    dh = float(met_after_apc.get("prefix_cache_hits", 0.0) - met_before_apc.get("prefix_cache_hits", 0.0))
    gauge_hr = float(met_after_apc.get("prefix_cache_hit_rate", float("nan")))
    apc_hit_rate = (dh / dq) if dq > 0.0 else gauge_hr

    # Fit tpot_s / tpot_base = 1 + batch_alpha * (m - 1) + kv_alpha * rho_est
    # Add light ridge penalty so large-KV GPUs (e.g. 48 GB A6000) do not push batch_alpha into kv_alpha.
    base_rows = [r for r in rows if r["batch_size"] == 1]
    base_tpot = float(np.median([r["tpot_s"] for r in base_rows])) if base_rows else float(np.median([r["tpot_s"] for r in rows]))
    X = np.array([[r["batch_size"] - 1.0, (r["batch_size"] * r["prompt_words"] * 1.3) / max(1.0, float(kv_capacity_tokens))] for r in rows], dtype=float)
    y = np.array([r["tpot_s"] / max(1e-6, base_tpot) - 1.0 for r in rows], dtype=float)
    ridge = np.diag([1e-4, 0.25])
    coef = np.linalg.solve(X.T @ X + ridge, X.T @ y)
    batch_alpha = float(np.clip(coef[0], 0.01, 0.5))
    kv_alpha = float(np.clip(coef[1], 0.0, 0.35))

    max_m = max(int(r["batch_size"]) for r in rows)
    peak_agg_tps = float(max(r["agg_tok_per_s"] for r in rows if r["batch_size"] == max_m))

    return dict(
        base_tpot_s=base_tpot,
        batch_alpha=batch_alpha,
        kv_alpha=kv_alpha,
        peak_agg_tok_per_s=peak_agg_tps,
        readout_cold_s=cold_med,
        readout_apc_warm_s=warm_med,
        apc_speedup=cold_med / max(1e-6, warm_med),
        apc_metric_hit_rate=apc_hit_rate,
        measurements=rows,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="C7a Live GPU continuous-batching & APC calibration")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000", help="vLLM OpenAI server URL")
    ap.add_argument("--model", required=True, help="Served model name in vLLM")
    ap.add_argument("--base-hw", required=True, help="Base HardwareProfile JSON to update")
    ap.add_argument("--out", required=True, help="Output calibrated HardwareProfile JSON")
    ap.add_argument("--report", default=None, help="Optional raw calibration report JSON")
    ap.add_argument("--batch-sizes", default="1,2,4,8,12", help="Comma-separated concurrency levels")
    ap.add_argument("--prompt-words", default="200,800,1600", help="Comma-separated prompt word lengths")
    ap.add_argument("--decode-tokens", type=int, default=128)
    ap.add_argument("--cell-dir", nargs="+", default=None, help="Optional read-only cell dir(s) to estimate calibrated cap_rps and SLO")
    ap.add_argument("--load-scale", type=float, default=1.0, help="Target load multiplier of calibrated Full capacity")
    a = ap.parse_args(argv)

    hw_raw = json.loads(Path(a.base_hw).read_text(encoding="utf-8"))
    fields = {f.name for f in dataclasses.fields(HardwareProfile)}
    hw = HardwareProfile(**{k: v for k, v in hw_raw.items() if k in fields})

    b_sizes = tuple(int(x.strip()) for x in a.batch_sizes.split(",") if x.strip())
    p_words = tuple(int(x.strip()) for x in a.prompt_words.split(",") if x.strip())

    cal = benchmark_vllm_http(
        a.base_url,
        a.model,
        batch_sizes=b_sizes,
        prompt_words=p_words,
        decode_tokens=a.decode_tokens,
        kv_capacity_tokens=hw.kv_capacity_tokens,
    )
    hw_cal = dataclasses.replace(
        hw,
        name=f"{hw.name}__calibrated",
        default_tpot_s=cal["base_tpot_s"],
        batch_alpha=cal["batch_alpha"],
        kv_alpha=cal["kv_alpha"],
        prefix_sharing_readout=bool(cal["apc_speedup"] > 1.15),
    )

    if a.cell_dir:
        caps, slos, tok_caps = [], [], []
        for cd in a.cell_dir:
            cell = load_server_cell(Path(cd), grid_every=512, verify_hashes=False)
            views = [(q, cell.budgets[i % len(cell.budgets)]) for i, q in enumerate(cell.test_qids)]
            caps.append(estimate_full_capacity_rps(cell.trajectories, views, hw_cal))
            slos.append(calibrate_slo_for_cell(cell, hw_cal))
            # Direct physical upper bound from measured aggregate decode tok/s on this live GPU
            mean_tok = float(
                np.mean(
                    [
                        float(cell.trajectories[q].n[cell.trajectories[q].view_len(B) - 1])
                        + float(cell.trajectories[q].greedy_tok[cell.trajectories[q].view_len(B) - 1])
                        for q, B in views[:500]
                    ]
                )
            )
            tok_caps.append(float(cal["peak_agg_tok_per_s"]) / max(1.0, mean_tok))
        cap_model = float(np.median(caps))
        cap_measured = float(np.median(tok_caps))
        # Never exceed the GPU's physically measured aggregate token throughput
        cap_rps = min(cap_model, cap_measured)
        slo_s = float(np.median(slos))
        hw_cal = dataclasses.replace(hw_cal, slo_e2e_s=slo_s)
        cal["estimated_full_cap_rps_model"] = cap_model
        cal["estimated_full_cap_rps_measured"] = cap_measured
        cal["estimated_full_cap_rps"] = cap_rps
        cal["recommended_arrival_rps"] = float(cap_rps * float(a.load_scale))
        cal["calibrated_slo_e2e_s"] = slo_s

    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(dataclasses.asdict(hw_cal), indent=2) + "\n", encoding="utf-8")
    if a.report:
        rp = Path(a.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(calibrated_hw=str(out_p), **{k: v for k, v in cal.items() if k != "measurements"}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
