"""C7b: Experimental concurrent HTTP runner against vLLM with Automatic Prefix Caching (APC).

Executes real concurrent bursty request streams against a live single-GPU vLLM server
(`vllm serve ... --enable-prefix-caching`) using the EXACT same `ServingPolicy` implementations
(`FullPolicy`, `DeerPolicy`, `ConcurrentLaserPolicy`, `Static-PAREX`, `Lyapunov-PAREX`) from
`dynamic_parex.baselines`.

Key systems architecture:
  * Reasoning proceeds in 512-token segments (stopping early if `</think>` appears naturally).
  * At each checkpoint, a greedy trial readout appends `\n</think>\n\n` to the exact prompt+prefix.
    Automatic Prefix Caching may reuse retained blocks. Cache hits and persistent KV residency
    must be measured; client-side shedding takes effect between HTTP operations.
  * Real GPU telemetry (`kv_cache_usage_perc`, running/waiting queues, preemptions) is scraped
    live from vLLM's `/metrics` endpoint and fed directly to `LyapunovQueueScheduler` and
    `RiskSafeKVShedder`.
  * The HTTP transport uses Python stdlib; policy calculations also require the core package dependencies.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..baselines import (
    ConcurrentLaserPolicy,
    DeerPolicy,
    FullPolicy,
    LaserConfig,
    ServingPolicy,
    SystemState,
    make_lyapunov_parex,
    make_static_parex,
)
from ..conparex import make_conparex
from ..features import FunctionChecker
from ..types import Checkpoint, RequestInfo
from .calibrate_gpu import parse_vllm_kv_usage

BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")


def default_answer_equiv(a: Optional[str], b: Optional[str]) -> bool:
    """Use pinned `edgeexit.vetostop.judge.same_v2` if installed; otherwise normalized match."""
    if a is None or b is None:
        return False
    try:
        from edgeexit.vetostop.judge import same_v2
        return bool(same_v2(a, b))
    except Exception:
        na = re.sub(r"\s+", "", str(a)).strip("$").lower()
        nb = re.sub(r"\s+", "", str(b)).strip("$").lower()
        return na == nb


def extract_boxed_answer(text: str) -> Optional[str]:
    matches = BOXED_RE.findall(text)
    if matches:
        return matches[-1].strip()
    return None


def compute_geomean_confidence(logprobs_list: List[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in logprobs_list if v is not None and math.isfinite(v)]
    if not vals:
        return None
    return float(math.exp(sum(vals) / len(vals)))


@dataclass
class LiveRequestRecord:
    position: int
    task_id: str
    budget: int
    arrival_s: float
    dispatch_s: float
    finish_s: float
    queue_wait_s: float
    service_s: float
    e2e_latency_s: float
    slo_met: bool
    exit_index: int
    early: bool
    exit_reason: str
    shed_exit: bool
    reasoning_tokens: int
    readout_tokens: int
    delivered_answer: Optional[str]
    s_star_dispatch: float
    b_dispatch: float
    q_feedback: float
    kv_util_dispatch: float
    kv_util_complete: float
    vllm_preemptions_delta: float
    policy_cpu_s: float


class VLLMLiveClient:
    """Thread-safe OpenAI-compatible vLLM client with APC trial readouts and `/metrics` scraper."""

    def __init__(
        self,
        base_url: str,
        model: str,
        forced_suffix: str = "\n</think>\n\n",
        think_end_tag: str = "</think>",
        timeout_s: float = 300.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.comp_url = self.base_url + "/v1/completions"
        self.met_url = self.base_url + "/metrics"
        self.model = model
        self.forced_suffix = forced_suffix
        self.think_end_tag = think_end_tag
        self.timeout_s = timeout_s

    def _post(self, payload: dict) -> dict:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.comp_url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def metrics(self) -> dict:
        try:
            with urllib.request.urlopen(self.met_url, timeout=5.0) as resp:
                return parse_vllm_kv_usage(resp.read().decode("utf-8"))
        except Exception:
            return dict(kv_util=0.0, running=0, waiting=0, preemptions=0.0, available=False)

    def generate_reasoning_chunk(
        self,
        prompt_plus_prefix: str,
        chunk_tokens: int,
        seed: int = 1,
    ) -> Tuple[str, int, bool]:
        """Generate up to `chunk_tokens` of thinking; returns (text, n_tokens, ended_naturally)."""
        res = self._post(
            dict(
                model=self.model,
                prompt=prompt_plus_prefix,
                max_tokens=int(chunk_tokens),
                temperature=0.6,
                top_p=0.95,
                seed=int(seed),
                stop=[self.think_end_tag],
            )
        )
        choice = res["choices"][0]
        text = str(choice.get("text", ""))
        finish = str(choice.get("finish_reason", ""))
        tok = int(res.get("usage", {}).get("completion_tokens", 0))
        ended = finish == "stop"
        return text, tok, ended

    def trial_readout(
        self,
        prompt_plus_prefix: str,
        max_answer_tokens: int = 64,
    ) -> Tuple[Optional[str], Optional[float], int, str]:
        """Execute an APC prefix-shared greedy trial readout and return (answer, confidence, n_tok, raw_text)."""
        probe_prompt = prompt_plus_prefix + self.forced_suffix
        res = self._post(
            dict(
                model=self.model,
                prompt=probe_prompt,
                max_tokens=int(max_answer_tokens),
                temperature=0.0,
                logprobs=1,
            )
        )
        choice = res["choices"][0]
        text = str(choice.get("text", ""))
        tok = int(res.get("usage", {}).get("completion_tokens", 0))
        lp_info = choice.get("logprobs") or {}
        tok_lps = lp_info.get("token_logprobs") or []
        ans = extract_boxed_answer(text)
        conf = compute_geomean_confidence(tok_lps) if ans is not None else None
        return ans, conf, tok, text


class LiveConcurrentHarness:
    """Runs an arriving stream of real prompts concurrently against vLLM under any ServingPolicy."""

    def __init__(
        self,
        client: VLLMLiveClient,
        policy: ServingPolicy,
        max_concurrency: int = 12,
        grid_every: int = 512,
        slo_e2e_s: float = 45.0,
        same_fn: Callable[[Optional[str], Optional[str]], bool] = default_answer_equiv,
    ):
        self.client = client
        self.policy = policy
        self.max_concurrency = int(max_concurrency)
        self.grid_every = int(grid_every)
        self.slo_e2e_s = float(slo_e2e_s)
        self.same_fn = same_fn

        self._lock = threading.Lock()
        self._active_sessions: Dict[int, Tuple[object, int, threading.Event]] = {}
        self._shed_targets: Dict[int, Tuple[int, float]] = {}
        self._waiting_count = 0
        self._metrics_cache = dict(kv_util=0.0, running=0, waiting=0, preemptions=0.0)
        self.telemetry_failures = 0

    def _refresh_metrics(self, strict: bool = False) -> None:
        try:
            met = self.client.metrics()
            if met.get("available", True) is False:
                raise RuntimeError("vLLM metrics unavailable")
            if not math.isfinite(float(met["kv_util"])):
                raise RuntimeError("non-finite KV metric")
            with self._lock:
                self._metrics_cache = dict(met)
        except Exception:
            with self._lock:
                self.telemetry_failures += 1
            if strict:
                raise RuntimeError("Cannot initialize vLLM telemetry; check /metrics")

    def _poll_metrics(self, stop: threading.Event) -> None:
        while not stop.wait(0.25):
            self._refresh_metrics()

    def _sys_state(self, now_s: float) -> Tuple[SystemState, float]:
        # HTTP polling runs outside the policy mutex; workers read a snapshot.
        met = self._metrics_cache
        kv_u = float(met["kv_util"])
        # Represent KV utilization in normalized 10000-unit capacity for live mode
        st = SystemState(
            now_s=now_s,
            waiting_count=self._waiting_count,
            active_count=len(self._active_sessions),
            max_batch_size=self.max_concurrency,
            kv_used_tokens=int(round(kv_u * 10000.0)),
            kv_capacity_tokens=10000,
        )
        return st, float(met["preemptions"])

    def _serve_one(self, pos: int, item: dict, arrival_rel_s: float, t0_wall: float) -> LiveRequestRecord:
        budget = int(item.get("budget", 4096))
        prompt = str(item["rendered_prompt"])
        task_id = str(item.get("task_id", f"req_{pos:05d}"))
        prompt_tok = int(item.get("prompt_tokens", max(50, len(prompt) // 4)))
        seed = int(item.get("seed", 1))

        # run_stream submits at the scheduled arrival; executor waiting is part
        # of the request's E2E latency, even when every worker is occupied.
        arr_actual = float(arrival_rel_s)
        disp_s = time.perf_counter() - t0_wall
        checker = FunctionChecker(self.same_fn)
        info = RequestInfo(position=pos, question_id=task_id, budget=budget, prompt_tokens=prompt_tok, arrival_s=arr_actual)
        cancel_ev = threading.Event()
        policy_cpu = 0.0

        with self._lock:
            self._waiting_count = max(0, self._waiting_count - 1)
            sys_st, pre0 = self._sys_state(disp_s)
            kv_util_dispatch = float(sys_st.kv_utilization)
            c0 = time.thread_time()
            sess = self.policy.start_request(pos, info, checker, sys_st)
            policy_cpu += time.thread_time() - c0
            self._active_sessions[pos] = (sess, prompt_tok, cancel_ev)

        prefix = prompt
        reason_tok = 0
        rd_tok = 0
        ckpt_idx = 0
        delivered_ans: Optional[str] = None
        shed = False
        delivered_idx = 0

        try:
            if not self.policy.observes_intermediate_checkpoints:
                # Full reasoning: generate straight up to budget without intermediate readouts
                txt, n_tok, _ = self.client.generate_reasoning_chunk(prefix, budget, seed=seed)
                prefix += txt
                reason_tok += n_tok
                ans, conf, rtok, _ = self.client.trial_readout(prefix)
                rd_tok += rtok
                delivered_ans = ans
                checker.reveal(0, ans)
                cp = Checkpoint(0, reason_tok, budget, True, "natural_end" if n_tok < budget else "cap", ans is not None, ans, conf)
                with self._lock:
                    sys_st, _ = self._sys_state(time.perf_counter() - t0_wall)
                    sess.observe(cp, sys_st)
                delivered_idx = 0
            else:
                # Checkpoint loop: n = 0, 512, 1024, ...
                ended_naturally = False
                while True:
                    # Check if another thread triggered risk-safe KV shedding on this request
                    with self._lock:
                        if pos in self._shed_targets:
                            s_idx, s_score = self._shed_targets.pop(pos)
                            sess.done = True
                            sess.exit_score = s_score
                            sess.shed_exit = True
                            sess.exit_reason = "kv_shed"
                            delivered_idx = s_idx
                            delivered_ans = sess.hist.cps[s_idx].answer
                            shed = True
                            break

                    is_end = ended_naturally or (reason_tok >= budget)
                    ans, conf, rtok, _ = self.client.trial_readout(prefix)
                    rd_tok += rtok
                    checker.reveal(ckpt_idx, ans)
                    cp = Checkpoint(
                        index=ckpt_idx,
                        tokens=reason_tok,
                        budget=budget,
                        is_endpoint=is_end,
                        endpoint_reason=("natural_end" if ended_naturally else "cap") if is_end else None,
                        valid=(ans is not None and conf is not None),
                        answer=ans,
                        confidence=conf,
                    )
                    with self._lock:
                        sys_st, _ = self._sys_state(time.perf_counter() - t0_wall)
                        c0 = time.thread_time()
                        dec = sess.observe(cp, sys_st)
                        policy_cpu += time.thread_time() - c0
                        self._active_sessions[pos] = (sess, prompt_tok + reason_tok, cancel_ev)

                        # Check proactive risk-safe KV shedding across active requests
                        if self.policy.supports_kv_shedding and sys_st.kv_utilization >= 0.92:
                            choice = self.policy.try_kv_shed(
                                [(s, kv) for rid, (s, kv, _) in self._active_sessions.items() if rid != pos],
                                sys_st,
                            )
                            if choice is not None:
                                v_id, v_idx, v_score = choice
                                self._shed_targets[v_id] = (v_idx, v_score)

                    if dec.stop or is_end:
                        delivered_idx = ckpt_idx
                        delivered_ans = ans
                        break

                    ckpt_idx += 1
                    step_tok = min(self.grid_every, budget - reason_tok)
                    txt, n_tok, ended_naturally = self.client.generate_reasoning_chunk(
                        prefix, step_tok, seed=seed + ckpt_idx
                    )
                    prefix += txt
                    reason_tok += n_tok
        finally:
            fin_s = time.perf_counter() - t0_wall
            q_wait = max(0.0, disp_s - arr_actual)
            srv_s = max(1e-6, fin_s - disp_s)
            e2e_s = max(srv_s, fin_s - arr_actual)
            with self._lock:
                self._active_sessions.pop(pos, None)
                self._shed_targets.pop(pos, None)
                sys_end, pre1 = self._sys_state(fin_s)
                c0 = time.thread_time()
                meta = self.policy.complete_request(
                    session=sess,
                    delivered_index=delivered_idx,
                    e2e_latency_s=e2e_s,
                    service_s=srv_s,
                    kv_token_share=sys_end.kv_utilization * (srv_s / max(1.0, self.slo_e2e_s)),
                    sys_state=sys_end,
                )
                policy_cpu += time.thread_time() - c0

        return LiveRequestRecord(
            position=pos,
            task_id=task_id,
            budget=budget,
            arrival_s=arr_actual,
            dispatch_s=disp_s,
            finish_s=fin_s,
            queue_wait_s=q_wait,
            service_s=srv_s,
            e2e_latency_s=e2e_s,
            slo_met=bool(e2e_s <= self.slo_e2e_s),
            exit_index=delivered_idx,
            early=bool(not sess.hist.cps[delivered_idx].is_endpoint) if sess.hist.cps else False,
            exit_reason=sess.exit_reason or "endpoint",
            shed_exit=shed,
            reasoning_tokens=reason_tok,
            readout_tokens=rd_tok,
            delivered_answer=delivered_ans,
            s_star_dispatch=float(sess.s_star_dispatch),
            b_dispatch=float(sess.b_dispatch),
            q_feedback=float(meta["q_feedback"]),
            kv_util_dispatch=kv_util_dispatch,
            kv_util_complete=float(sys_end.kv_utilization),
            vllm_preemptions_delta=max(0.0, pre1 - pre0),
            policy_cpu_s=policy_cpu,
        )

    def run_stream(self, items: List[dict], arrival_times_s: List[float]) -> List[LiveRequestRecord]:
        if len(items) != len(arrival_times_s):
            raise ValueError("items and arrival_times_s must have the same length")
        arrivals = [float(t) for t in arrival_times_s]
        if any(not math.isfinite(t) or t < 0.0 for t in arrivals) or any(
            b < a for a, b in zip(arrivals, arrivals[1:])
        ):
            raise ValueError("arrival_times_s must be finite, nonnegative, and sorted")
        self._refresh_metrics(strict=True)
        stop_monitor = threading.Event()
        monitor = threading.Thread(target=self._poll_metrics, args=(stop_monitor,), daemon=True)
        monitor.start()
        t0 = time.perf_counter()
        records: List[LiveRequestRecord] = []
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_concurrency) as ex:
                futs = []
                for i, (item, arr_t) in enumerate(zip(items, arrivals)):
                    delay = t0 + arr_t - time.perf_counter()
                    if delay > 0.0:
                        time.sleep(delay)
                    with self._lock:
                        self._waiting_count += 1
                    futs.append(ex.submit(self._serve_one, i, item, arr_t, t0))
                for fut in concurrent.futures.as_completed(futs):
                    records.append(fut.result())
        finally:
            stop_monitor.set()
            monitor.join(timeout=0.5)
        records.sort(key=lambda r: r.position)
        return records


def _build_live_policy(kind: str, slo_s: float, V: float) -> ServingPolicy:
    if kind == "full":
        return FullPolicy()
    if kind == "deer":
        return DeerPolicy(0.95)
    if kind == "laser":
        return ConcurrentLaserPolicy(LaserConfig(load_mode="total"), name="LASER")
    if kind == "static_parex":
        return make_static_parex(0.02, mode="ewma", s_scale=0.05, enable_kv_shedding=False, name="Static-EWMA(s*=0.02)")
    if kind == "conparex_no_shed":
        return make_conparex(enable_kv_shedding=False, name="ConPAREX(no-shed)")
    if kind == "conparex":
        return make_conparex(enable_kv_shedding=True, name="ConPAREX")
    if kind == "lyapunov_parex":
        return make_lyapunov_parex(V=V, slo_e2e_s=slo_s, s_scale=0.05, enable_kv_shedding=True, name=f"Lyapunov-PAREX(V={V:g})+Shed")
    raise ValueError(f"unknown live policy: {kind}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="C7b Live concurrent vLLM edge-serving benchmark (ConPAREX)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts-jsonl", required=True, help="JSONL with {task_id, rendered_prompt, budget, prompt_tokens}")
    ap.add_argument(
        "--policy",
        choices=["full", "deer", "laser", "static_parex", "conparex_no_shed", "conparex", "lyapunov_parex"],
        required=True,
    )
    ap.add_argument("--arrival-rps", type=float, default=0.35, help="Base arrival rate (req/s); surges 2.5x mid-stream")
    ap.add_argument("--bursty", action="store_true", help="Apply 3-phase low -> surge -> recovery arrival wave")
    ap.add_argument("--max-concurrency", type=int, default=12)
    ap.add_argument("--slo-s", type=float, default=45.0)
    ap.add_argument("--V", type=float, default=5.0)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    items = [json.loads(line) for line in Path(a.prompts_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    items = items[: a.limit]
    rng = np.random.default_rng(777)
    arr_times: List[float] = []
    cur = 0.0
    for i in range(len(items)):
        rate = a.arrival_rps
        if a.bursty:
            frac = i / max(1, len(items))
            if 0.30 <= frac < 0.65:
                rate = a.arrival_rps * 2.5
        if i > 0:
            cur += float(rng.exponential(1.0 / max(1e-4, rate)))
        arr_times.append(cur)

    client = VLLMLiveClient(a.base_url, a.model)
    pol = _build_live_policy(a.policy, slo_s=a.slo_s, V=a.V)
    harness = LiveConcurrentHarness(
        client=client,
        policy=pol,
        max_concurrency=a.max_concurrency,
        slo_e2e_s=a.slo_s,
    )
    recs = harness.run_stream(items, arr_times)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([asdict(r) for r in recs])
    df.to_csv(out_dir / f"live_{a.policy}_requests.csv", index=False)
    aud = pol.audit_theorem1(c_max=a.max_concurrency)
    summary = dict(
        policy=pol.name,
        n=len(recs),
        e2e_mean_s=float(df["e2e_latency_s"].mean()),
        e2e_p95_s=float(df["e2e_latency_s"].quantile(0.95)),
        e2e_p99_s=float(df["e2e_latency_s"].quantile(0.99)),
        slo_attainment=float(df["slo_met"].mean()),
        early_exit_rate=float(df["early"].mean()),
        shed_exits=int(df["shed_exit"].sum()),
        mean_policy_cpu_ms=float(1000.0 * df["policy_cpu_s"].mean()),
        telemetry_failures=int(harness.telemetry_failures),
        theorem1_audit=asdict(aud) if aud is not None else None,
    )
    (out_dir / f"live_{a.policy}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
