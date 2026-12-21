"""End-to-end integration tests for Phase 1 live RTX 4090 serving: parsing, C7a, C7b, and offline grading."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import pytest

from dynamic_parex.live.calibrate_gpu import benchmark_vllm_http, parse_vllm_kv_usage
from dynamic_parex.live.grade_live import grade_live_directory
from dynamic_parex.live.parsing import (
    boxed_end,
    compute_boxed_confidence,
    compute_induced_boxed_confidence,
    last_boxed,
    make_answer_equiv,
    parse_induced_boxed_answer,
    parse_live_answer,
)
from dynamic_parex.live.vllm_runner import main as live_runner_main


def test_format_aware_parsing_and_boxed_confidence():
    # Nested braces in MATH
    assert last_boxed(r"Thus the value is \boxed{\frac{3}{4}}.") == r"\frac{3}{4}"
    assert parse_live_answer(r"Answer: \boxed{\sqrt{\frac{1}{2}}}", "math") == r"\sqrt{\frac{1}{2}}"

    # Numeric (GSM8K)
    assert parse_live_answer("Therefore #### 1,250", "numeric") == "1250"
    assert make_answer_equiv("numeric")("1,250", "$1250.00") is True
    assert make_answer_equiv("numeric")("1250", "1251") is False

    # Multiple choice (MMLU-Pro)
    assert parse_live_answer(r"So \boxed{\text{C}}", "mc", ["A", "B", "C", "D"]) == "C"
    assert parse_live_answer("The final answer is (B).", "mc", ["A", "B", "C", "D"]) == "B"
    assert make_answer_equiv("mc", ["A", "B", "C", "D"])(r"\text{B}", "(B)") is True
    assert make_answer_equiv("mc", ["A", "B", "C", "D"])("B", "C") is False

    # Boxed-span confidence ignores low-confidence filler text outside \boxed{...}
    txt = r"Okay, so \boxed{B} done."
    tokens = ["Okay, so ", r"\boxed{", "B", "}", " done."]
    lps = [-2.0, -0.5, -0.02, -0.1, -3.0]
    conf = compute_boxed_confidence(txt, lps, tokens)
    assert conf is not None and conf == pytest.approx(0.98019867, rel=1e-4)

    # Induced boxed parsing (exact ACL cs-paper-v0.3 protocol after `**Final Answer**\n\boxed{`)
    assert boxed_end(r"\frac{3}{4}} trailing") == len(r"\frac{3}{4}}")
    assert boxed_end(r"\{1, 2\}}") == len(r"\{1, 2\}}")
    assert boxed_end(r"\frac{3}{4}") is None
    ans_m, end_m = parse_induced_boxed_answer(r"\frac{3}{4}} extra text", "math")
    assert ans_m == r"\frac{3}{4}" and end_m == len(r"\frac{3}{4}")
    ans_mc, end_mc = parse_induced_boxed_answer(r"\text{B}} explanation", "mc", ["A", "B", "C", "D"])
    assert ans_mc == "B" and end_mc == len(r"\text{B}")
    ans_num, _ = parse_induced_boxed_answer("1,250} done", "numeric")
    assert ans_num == "1,250"
    assert parse_induced_boxed_answer("B without close", "mc", ["A", "B"]) == (None, None)

    # Induced boxed confidence strictly scores content tokens before outer `}`
    ind_tokens = ["B", "}", " extra"]
    ind_lps = [-0.03, -2.5, -4.0]
    ind_conf = compute_induced_boxed_confidence("B} extra", 1, ind_lps, ind_tokens)
    assert ind_conf is not None and ind_conf == pytest.approx(0.9704455, rel=1e-4)


def test_parse_vllm_metrics_with_apc_counters():
    txt = """
# HELP vllm:kv_cache_usage_perc KV cache usage
vllm:kv_cache_usage_perc{engine="0"} 0.87
vllm:num_requests_running{engine="0"} 6
vllm:num_requests_waiting{engine="0"} 3
vllm:num_preemptions_total{engine="0"} 14
vllm:gpu_prefix_cache_hits_total{engine="0"} 8400
vllm:gpu_prefix_cache_queries_total{engine="0"} 10000
"""
    m = parse_vllm_kv_usage(txt)
    assert m["kv_util"] == pytest.approx(0.87)
    assert m["running"] == 6
    assert m["waiting"] == 3
    assert m["preemptions"] == pytest.approx(14.0)
    assert m["prefix_cache_hits"] == pytest.approx(8400.0)
    assert m["prefix_cache_queries"] == pytest.approx(10000.0)


def test_mock_vllm_http_c7a_c7b_and_offline_grader_e2e(tmp_path: Path):
    """Spin up an in-process mock OpenAI/vLLM HTTP server and verify C7a -> C7b -> grade_live end-to-end."""
    state_lock = threading.Lock()
    state = dict(
        kv_util=0.35,
        preemptions=0.0,
        apc_hits=0.0,
        apc_queries=0.0,
        seen_prefixes=set(),
        calls=0,
    )

    class MockVLLMHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
                return
            if self.path == "/metrics":
                with state_lock:
                    body = (
                        f"vllm:kv_cache_usage_perc {state['kv_util']:.4f}\n"
                        f"vllm:num_requests_running 0\n"
                        f"vllm:num_requests_waiting 0\n"
                        f"vllm:num_preemptions_total {state['preemptions']:.1f}\n"
                        f"vllm:gpu_prefix_cache_hits_total {state['apc_hits']:.1f}\n"
                        f"vllm:gpu_prefix_cache_queries_total {state['apc_queries']:.1f}\n"
                    ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            if self.path != "/v1/completions":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = str(payload.get("prompt", ""))
            max_tok = int(payload.get("max_tokens", 32))
            is_readout = "</think>" in prompt

            with state_lock:
                state["calls"] += 1
                prefix_key = prompt[:160]
                state["apc_queries"] += 100.0
                warm = prefix_key in state["seen_prefixes"]
                if warm:
                    state["apc_hits"] += 90.0
                else:
                    state["seen_prefixes"].add(prefix_key)
                # Exercise elevated KV briefly mid-run
                state["kv_util"] = 0.94 if (state["calls"] % 5 == 0) else 0.42

            # Slight delay so cold vs warm APC timing and wall latency are positive
            time.sleep(0.002 if warm else 0.006)

            if is_readout:
                assert prompt.rstrip().endswith(r"\boxed{"), f"Expected induced boxed prompt, got tail: {prompt[-40:]!r}"
                # Choose deterministic answer from question tag in prompt
                ans_letter = "B" if "Q_EVEN" in prompt else "C"
                # Early checkpoint (short prefix) has lower confidence than later reasoning
                n_steps = prompt.count("STEP;")
                lp = -0.015 if n_steps >= 1 else -0.25
                tokens = [ans_letter, "}"]
                tok_lps = [lp, -0.05]
                resp = dict(
                    choices=[
                        dict(
                            text=f"{ans_letter}}}",
                            finish_reason="stop",
                            logprobs=dict(tokens=tokens, token_logprobs=tok_lps),
                        )
                    ],
                    usage=dict(completion_tokens=len(tokens)),
                )
            else:
                # Reasoning chunk: finish naturally after 2 chunks
                n_steps = prompt.count("STEP;")
                if max_tok >= 1024 or n_steps >= 1:
                    txt = "STEP; done reasoning."
                    fin = "stop"
                    tok = min(max_tok, 64)
                else:
                    txt = "STEP; continuing derivation."
                    fin = "length"
                    tok = min(max_tok, 512)
                resp = dict(
                    choices=[dict(text=txt, finish_reason=fin)],
                    usage=dict(completion_tokens=tok),
                )

            out = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockVLLMHandler)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    try:
        # 1. C7a calibration against mock server
        cal = benchmark_vllm_http(
            base_url=base_url,
            model="mock-r1",
            batch_sizes=(1, 2),
            prompt_words=(80,),
            decode_tokens=16,
            apc_trials=2,
        )
        assert cal["base_tpot_s"] > 0.0
        assert cal["apc_speedup"] > 1.0
        assert cal["apc_metric_hit_rate"] > 0.0

        # 2. Build 24 synthetic MC prompts + separate private gold sidecar
        prompts_path = tmp_path / "live_prompts.jsonl"
        gold_path = tmp_path / "live_prompts_private_gold.json"
        items = []
        private_gold = {}
        for i in range(24):
            tag = "Q_EVEN" if i % 2 == 0 else "Q_ODD"
            gold_letter = "B" if i % 2 == 0 else "C"
            tid = f"mock_mc_{i:03d}"
            items.append(
                dict(
                    task_id=tid,
                    dataset="mmlu_pro",
                    regime="mmlu_pro",
                    answer_format="mc",
                    rendered_prompt=f"[{tag}] Question {i}?\nA) 1\nB) 2\nC) 3\n<think>\n",
                    budget=1024,
                    prompt_tokens=60,
                    seed=i + 1,
                    forced_suffix="\n</think>\n\n",
                    options_letters=["A", "B", "C", "D"],
                )
            )
            private_gold[tid] = dict(
                dataset="mmlu_pro",
                answer_format="mc",
                options_letters=["A", "B", "C", "D"],
                gold_map={gold_letter: 1, "A": 0},
                known_correct=[gold_letter],
            )
        prompts_path.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")
        gold_path.write_text(json.dumps(private_gold, indent=2) + "\n", encoding="utf-8")

        live_out = tmp_path / "live_run"
        for pol in ("full", "deer", "static_parex_shed", "conparex"):
            rc = live_runner_main(
                [
                    "--base-url", base_url,
                    "--model", "mock-r1",
                    "--prompts-jsonl", str(prompts_path),
                    "--policy", pol,
                    "--arrival-rps", "120.0",
                    "--bursty",
                    "--wave-profile", "5phase",
                    "--max-concurrency", "4",
                    "--slo-s", "2.0",
                    "--limit", "24",
                    "--wait-idle",
                    "--warmup",
                    "--out", str(live_out),
                ]
            )
            assert rc == 0
            assert (live_out / f"live_{pol}_requests.csv").is_file()
            assert (live_out / f"live_{pol}_summary.json").is_file()
            assert (live_out / f"live_{pol}_trace.csv").is_file()

        # Verify --skip-existing idempotency
        rc_skip = live_runner_main(
            [
                "--base-url", base_url,
                "--model", "mock-r1",
                "--prompts-jsonl", str(prompts_path),
                "--policy", "conparex",
                "--limit", "24",
                "--skip-existing",
                "--out", str(live_out),
            ]
        )
        assert rc_skip == 0

        # 3. Offline paired endpoint-disagreement & gold grading + figures
        df_sum, manifest = grade_live_directory(live_out, private_gold_path=gold_path, make_plots=True)
        assert manifest["paired_full_present"] is True
        assert manifest["private_gold_loaded"] is True
        assert manifest["theorem1_all_passed"] is True
        assert manifest["total_telemetry_failures"] == 0
        assert len(df_sum) == 4
        assert set(df_sum["policy_key"]) == {"full", "deer", "static_parex_shed", "conparex"}
        # All answers match live Full and gold on this deterministic mock
        assert (df_sum["live_disagreement_rate"] == 0.0).all()
        assert (df_sum["gold_accuracy_known"] == 1.0).all()
        assert (df_sum["gold_known_coverage"] == 1.0).all()
        assert (live_out / "live_comparison_summary.csv").is_file()
        assert (live_out / "live_paired_requests.csv").is_file()
        assert (live_out / "live_audit_summary.json").is_file()
        assert (live_out / "figures" / "fig_c7_live_gpu_summary.png").is_file()
        assert (live_out / "figures" / "fig_c7_live_gpu_trace.png").is_file()
    finally:
        server.shutdown()
        server.server_close()
