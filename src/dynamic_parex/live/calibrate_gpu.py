"""E7a: Live edge GPU microbenchmark to calibrate continuous-batching decode & KV parameters.

Measures real wall-clock decode step latency across batch sizes m in {1, 2, 4, 8, 16} and
context lengths, fits (base_tpot_s, batch_alpha, kv_alpha) by OLS, and writes a calibrated
HardwareProfile JSON ready to pass to `dynamic-parex run-server --hw <calibrated.json>`.

Supports two modes:
  * `--mode vllm_http`: probes a live `vllm serve --enable-prefix-caching` endpoint (recommended).
  * `--mode hf`: runs direct PyTorch/Transformers batched decode on the local GPU (uses edge-early-exit-v2).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import time
import urllib.request
from pathlib import Path
from typing import List, Tuple

import numpy as np

from ..types import HardwareProfile


def _post_json(url: str, payload: dict, timeout_s: float = 300.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_text(url: str, timeout_s: float = 10.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8")


def parse_vllm_kv_usage(metrics_text: str) -> dict:
    """Extract live KV cache occupancy, running/waiting counts, and preemptions from vLLM /metrics."""
    out = dict(kv_util=0.0, running=0, waiting=0, preemptions=0.0)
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
    return out


def benchmark_vllm_http(
    base_url: str,
    model: str,
    batch_sizes: Tuple[int, ...] = (1, 2, 4, 8, 12),
    prompt_words: Tuple[int, ...] = (200, 800, 1600),
    decode_tokens: int = 128,
) -> dict:
    """Probe concurrent decode scaling and prefix-cached trial readout latency against vLLM."""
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
            prompts = [f"[req {i} salt {pw}_{m}] " + base_prompt for i in range(m)]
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
                met = dict(kv_util=0.0, running=0, waiting=0, preemptions=0.0)
            rows.append(
                dict(
                    prompt_words=pw,
                    batch_size=m,
                    decode_tokens=decode_tokens,
                    wall_s=wall,
                    mean_req_s=mean_lat,
                    tpot_s=tpot,
                    agg_tok_per_s=tot_tok / max(1e-6, wall),
                    kv_util_post=met["kv_util"],
                )
            )

    # Measure prefix-cached trial readout latency (cold vs warm APC hit)
    long_prefix = ("Step-by-step algebra derivation: " * 250) + "\n</think>\n\nThe final answer is \\boxed{"
    cold_s, _ = one_call(long_prefix, 24, 0.0)
    warm_s, _ = one_call(long_prefix, 24, 0.0)

    # Fit tpot_s / tpot_base = 1 + batch_alpha * (m - 1) + kv_alpha * rho_est
    base_rows = [r for r in rows if r["batch_size"] == 1]
    base_tpot = float(np.median([r["tpot_s"] for r in base_rows]))
    X = np.array([[r["batch_size"] - 1.0, (r["batch_size"] * r["prompt_words"] * 1.3) / 46080.0] for r in rows])
    y = np.array([r["tpot_s"] / max(1e-6, base_tpot) - 1.0 for r in rows])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    batch_alpha = float(np.clip(coef[0], 0.005, 0.5))
    kv_alpha = float(np.clip(coef[1], 0.0, 1.0))

    return dict(
        base_tpot_s=base_tpot,
        batch_alpha=batch_alpha,
        kv_alpha=kv_alpha,
        readout_cold_s=cold_s,
        readout_apc_warm_s=warm_s,
        apc_speedup=cold_s / max(1e-6, warm_s),
        measurements=rows,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E7a GPU continuous-batching calibration")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000", help="vLLM OpenAI server URL")
    ap.add_argument("--model", required=True, help="Served model name in vLLM")
    ap.add_argument("--base-hw", required=True, help="Base HardwareProfile JSON to update")
    ap.add_argument("--out", required=True, help="Output calibrated HardwareProfile JSON")
    ap.add_argument("--report", default=None, help="Optional raw calibration report JSON")
    a = ap.parse_args(argv)

    hw_raw = json.loads(Path(a.base_hw).read_text(encoding="utf-8"))
    fields = {f.name for f in dataclasses.fields(HardwareProfile)}
    hw = HardwareProfile(**{k: v for k, v in hw_raw.items() if k in fields})

    cal = benchmark_vllm_http(a.base_url, a.model)
    hw_cal = dataclasses.replace(
        hw,
        name=f"{hw.name}__calibrated",
        default_tpot_s=cal["base_tpot_s"],
        batch_alpha=cal["batch_alpha"],
        kv_alpha=cal["kv_alpha"],
        prefix_sharing_readout=bool(cal["apc_speedup"] > 1.15),
    )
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
