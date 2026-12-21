"""C7b: Concurrent HTTP serving harness against live vLLM with Automatic Prefix Caching (APC).

Executes real concurrent bursty request streams against a live single-GPU vLLM server
(`vllm serve ... --enable-prefix-caching`) using the EXACT same `ServingPolicy` implementations
(`FullPolicy`, `DeerPolicy`, `ConcurrentLaserPolicy`, `Static-PAREX`, `ConPAREX`, `Lyapunov-PAREX`)
from `dynamic_parex.baselines` and `dynamic_parex.conparex`.

Key systems architecture:
  * Reasoning proceeds in `grid_every` (default 512) token segments, stopping early on `</think>`.
  * At each checkpoint, a greedy trial readout appends `forced_suffix` (`\\n</think>\\n\\n`) to the
    exact prompt+prefix so vLLM Automatic Prefix Caching reuses KV blocks across checkpoints.
  * Real GPU telemetry (`kv_cache_usage_perc`, running/waiting queues, preemptions, APC hits) is
    polled asynchronously from `/metrics` outside the policy mutex and logged to `live_<policy>_trace.csv`.
  * Answer parsing and equivalence are format-aware (`math`, `numeric`, `mc`), matching `cs-paper-v0.3`.
  * Gold labels are NEVER loaded or seen during live serving; post-hoc grading runs separately via
    `dynamic_parex.live.grade_live`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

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
from .parsing import (
    compute_boxed_confidence,
    compute_geomean_confidence,
    compute_induced_boxed_confidence,
    last_boxed,
    make_answer_equiv,
    parse_induced_boxed_answer,
    parse_live_answer,
)

DEFAULT_FORCED_INDUCER = "\n</think>\n\n**Final Answer**\n\\boxed{"


def default_answer_equiv(a: Optional[str], b: Optional[str]) -> bool:
    """Format-default math answer equivalence (delegates to `parsing.make_answer_equiv('math')`)."""
    return make_answer_equiv("math")(a, b)


def extract_boxed_answer(text: str) -> Optional[str]:
    """Brace-matched extraction of the last `\\boxed{...}` answer."""
    return last_boxed(text)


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
    dataset: str = ""
    regime: str = ""
    answer_format: str = "math"
    vllm_running_dispatch: int = 0
    vllm_waiting_dispatch: int = 0


class VLLMLiveClient:
    """Thread-safe OpenAI-compatible vLLM client with APC trial readouts and `/metrics` scraper."""

    def __init__(
        self,
        base_url: str,
        model: str,
        forced_suffix: str = DEFAULT_FORCED_INDUCER,
        think_end_tag: str = "</think>",
        timeout_s: float = 3600.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.comp_url = self.base_url + "/v1/completions"
        self.met_url = self.base_url + "/metrics"
        self.model = model
        self.forced_suffix = forced_suffix
        self.think_end_tag = think_end_tag
        self.timeout_s = float(timeout_s)

    def _post(self, payload: dict) -> dict:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.comp_url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def metrics(self) -> dict:
        try:
            with urllib.request.urlopen(self.met_url, timeout=5.0) as resp:
                met = parse_vllm_kv_usage(resp.read().decode("utf-8"))
                met["available"] = True
                return met
        except Exception:
            return dict(
                kv_util=0.0,
                running=0,
                waiting=0,
                preemptions=0.0,
                prefix_cache_hits=0.0,
                prefix_cache_queries=0.0,
                available=False,
            )

    def wait_until_idle(self, timeout_s: float = 120.0, poll_s: float = 0.5) -> bool:
        deadline = time.perf_counter() + float(timeout_s)
        while time.perf_counter() < deadline:
            met = self.metrics()
            if met.get("available") and int(met.get("running", 0)) == 0 and int(met.get("waiting", 0)) == 0:
                return True
            time.sleep(poll_s)
        return False

    def warmup(self) -> None:
        self._post(
            dict(
                model=self.model,
                prompt="Solve 2 + 2 = ",
                max_tokens=8,
                temperature=0.0,
            )
        )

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
        # Guard against zero-token progress so the checkpoint loop can never spin indefinitely.
        ended = (finish == "stop") or (tok <= 0)
        return text, tok, ended

    def trial_readout(
        self,
        prompt_plus_prefix: str,
        max_answer_tokens: int = 64,
        answer_format: str = "math",
        valid_letters: Optional[Sequence[str]] = None,
        forced_suffix: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[float], int, str]:
        """Execute an APC prefix-shared greedy trial readout and return (answer, confidence, n_tok, raw_text).

        Uses the ACL paper's boxed answer inducer (`\\n</think>\\n\\n**Final Answer**\\n\\boxed{`) so the
        model emits only the compact boxed answer content (~2-25 tokens) instead of a multi-paragraph
        summary, and computes confidence strictly over the boxed answer content tokens before `}`.
        """
        suffix = self.forced_suffix if forced_suffix is None else str(forced_suffix)
        # Upgrade legacy bare think-close suffixes unless a full boxed inducer is already present
        if suffix.strip() == self.think_end_tag:
            suffix = self.forced_suffix
        if suffix and self.think_end_tag in suffix and prompt_plus_prefix.rstrip().endswith(self.think_end_tag):
            after_close = suffix.split(self.think_end_tag, 1)[1].lstrip("\n")
            probe_prompt = prompt_plus_prefix + "\n\n" + after_close
        else:
            probe_prompt = prompt_plus_prefix + suffix

        induced_box = probe_prompt.rstrip().endswith("\\boxed{") or probe_prompt.rstrip().endswith("\\fbox{")
        fmt = (answer_format or "math").lower()
        eff_max_tok = min(int(max_answer_tokens), 24) if (induced_box and fmt in ("mc", "numeric")) else int(max_answer_tokens)
        payload = dict(
            model=self.model,
            prompt=probe_prompt,
            max_tokens=eff_max_tok,
            temperature=0.0,
            logprobs=1,
        )
        if induced_box:
            payload["stop"] = ["\n"] if fmt in ("mc", "numeric") else ["\n\n"]
        res = self._post(payload)
        choice = res["choices"][0]
        text = str(choice.get("text", ""))
        tok = int(res.get("usage", {}).get("completion_tokens", 0))
        lp_info = choice.get("logprobs") or {}
        tok_lps = lp_info.get("token_logprobs") or []
        tok_strs = lp_info.get("tokens")
        if induced_box:
            ans, content_end = parse_induced_boxed_answer(
                text, answer_format=answer_format, valid_letters=valid_letters
            )
            conf = (
                compute_induced_boxed_confidence(text, content_end, tok_lps, tok_strs)
                if (ans is not None and content_end is not None)
                else None
            )
        else:
            ans = parse_live_answer(text, answer_format=answer_format, valid_letters=valid_letters)
            conf = compute_boxed_confidence(text, tok_lps, tok_strs) if ans is not None else None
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
        same_fn: Optional[Callable[[Optional[str], Optional[str]], bool]] = None,
        max_answer_tokens: int = 64,
        trace_interval_s: float = 0.25,
        kv_capacity_tokens: int = 46080,
    ):
        self.client = client
        self.policy = policy
        self.max_concurrency = int(max_concurrency)
        self.grid_every = int(grid_every)
        self.slo_e2e_s = float(slo_e2e_s)
        self.same_fn = same_fn
        self.max_answer_tokens = int(max_answer_tokens)
        self.trace_interval_s = float(trace_interval_s)
        self.kv_capacity_tokens = max(1024, int(kv_capacity_tokens))

        self._lock = threading.Lock()
        self._active_sessions: Dict[int, Tuple[object, int, threading.Event]] = {}
        self._shed_targets: Dict[int, Tuple[int, float]] = {}
        self._waiting_count = 0
        self._metrics_cache = dict(
            kv_util=0.0,
            running=0,
            waiting=0,
            preemptions=0.0,
            prefix_cache_hits=0.0,
            prefix_cache_queries=0.0,
        )
        self.telemetry_failures = 0
        self.metrics_trace: List[dict] = []
        self._t0_wall: Optional[float] = None
        self.run_stats: Dict[str, float] = {}

    def _refresh_metrics(self, strict: bool = False, record_trace: bool = False) -> None:
        try:
            met = self.client.metrics()
            if met.get("available", True) is False:
                raise RuntimeError("vLLM metrics unavailable")
            if not math.isfinite(float(met["kv_util"])):
                raise RuntimeError("non-finite KV metric")
            with self._lock:
                self._metrics_cache = dict(met)
                if record_trace and self._t0_wall is not None:
                    tel = self.policy.current_telemetry()
                    self.metrics_trace.append(
                        dict(
                            wall_s=float(time.perf_counter() - self._t0_wall),
                            kv_util=float(met.get("kv_util", 0.0)),
                            vllm_running=int(met.get("running", 0)),
                            vllm_waiting=int(met.get("waiting", 0)),
                            vllm_preemptions=float(met.get("preemptions", 0.0)),
                            prefix_cache_hits=float(met.get("prefix_cache_hits", 0.0)),
                            prefix_cache_queries=float(met.get("prefix_cache_queries", 0.0)),
                            client_active=len(self._active_sessions),
                            client_waiting=int(self._waiting_count),
                            s_star=float(tel.get("s_star", float("nan"))),
                            b=float(tel.get("b", float("nan"))),
                        )
                    )
        except Exception:
            with self._lock:
                self.telemetry_failures += 1
            if strict:
                raise RuntimeError("Cannot initialize vLLM telemetry; check /metrics")

    def _poll_metrics(self, stop: threading.Event) -> None:
        while not stop.wait(self.trace_interval_s):
            self._refresh_metrics(record_trace=True)

    def _sys_state(self, now_s: float) -> Tuple[SystemState, float]:
        # HTTP polling runs outside the policy mutex; workers read a snapshot.
        met = self._metrics_cache
        kv_u = float(met["kv_util"])
        kv_cap = int(self.kv_capacity_tokens)
        st = SystemState(
            now_s=now_s,
            waiting_count=self._waiting_count,
            active_count=len(self._active_sessions),
            max_batch_size=self.max_concurrency,
            kv_used_tokens=int(round(kv_u * float(kv_cap))),
            kv_capacity_tokens=kv_cap,
        )
        return st, float(met["preemptions"])

    def _call_trial_readout(
        self,
        prefix: str,
        answer_format: str,
        valid_letters: Optional[Sequence[str]],
        forced_suffix: Optional[str],
    ) -> Tuple[Optional[str], Optional[float], int, str]:
        if isinstance(self.client, VLLMLiveClient):
            return self.client.trial_readout(
                prefix,
                max_answer_tokens=self.max_answer_tokens,
                answer_format=answer_format,
                valid_letters=valid_letters,
                forced_suffix=forced_suffix,
            )
        return self.client.trial_readout(prefix)

    def _serve_one(self, pos: int, item: dict, arrival_rel_s: float, t0_wall: float, regime: str = "") -> LiveRequestRecord:
        budget = int(item.get("budget", 4096))
        prompt = str(item["rendered_prompt"])
        task_id = str(item.get("task_id", f"req_{pos:05d}"))
        prompt_tok = int(item.get("prompt_tokens", max(50, len(prompt) // 4)))
        seed = int(item.get("seed", 1))
        dataset = str(item.get("dataset", ""))
        item_regime = regime or str(item.get("regime", dataset))
        answer_format = str(item.get("answer_format", "math"))
        valid_letters = item.get("options_letters") or None
        forced_suffix = item.get("forced_suffix")

        # run_stream submits at the scheduled arrival; executor waiting is part
        # of the request's E2E latency, even when every worker is occupied.
        arr_actual = float(arrival_rel_s)
        disp_s = time.perf_counter() - t0_wall
        eq_fn = self.same_fn if self.same_fn is not None else make_answer_equiv(answer_format, valid_letters)
        checker = FunctionChecker(eq_fn)
        info = RequestInfo(
            position=pos,
            question_id=task_id,
            budget=budget,
            prompt_tokens=prompt_tok,
            arrival_s=arr_actual,
            domain=dataset,
        )
        cancel_ev = threading.Event()
        policy_cpu = 0.0
        rho_shed = float(getattr(self.policy, "_rho_shed", 0.92))

        with self._lock:
            self._waiting_count = max(0, self._waiting_count - 1)
            sys_st, pre0 = self._sys_state(disp_s)
            kv_util_dispatch = float(sys_st.kv_utilization)
            vllm_run_disp = int(self._metrics_cache.get("running", 0))
            vllm_wait_disp = int(self._metrics_cache.get("waiting", 0))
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
                txt, n_tok, ended = self.client.generate_reasoning_chunk(prefix, budget, seed=seed)
                prefix += txt
                reason_tok += n_tok
                ans, conf, rtok, _ = self._call_trial_readout(prefix, answer_format, valid_letters, forced_suffix)
                rd_tok += rtok
                delivered_ans = ans
                checker.reveal(0, ans)
                cp = Checkpoint(
                    0,
                    reason_tok,
                    budget,
                    True,
                    "natural_end" if (ended and reason_tok < budget) else "cap",
                    ans is not None,
                    ans,
                    conf,
                )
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
                    ans, conf, rtok, _ = self._call_trial_readout(prefix, answer_format, valid_letters, forced_suffix)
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
                        if self.policy.supports_kv_shedding and sys_st.kv_utilization >= rho_shed:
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
            dataset=dataset,
            regime=item_regime,
            answer_format=answer_format,
            vllm_running_dispatch=vllm_run_disp,
            vllm_waiting_dispatch=vllm_wait_disp,
        )

    def run_stream(
        self,
        items: List[dict],
        arrival_times_s: List[float],
        regimes: Optional[Sequence[str]] = None,
    ) -> List[LiveRequestRecord]:
        if len(items) != len(arrival_times_s):
            raise ValueError("items and arrival_times_s must have the same length")
        if regimes is not None and len(regimes) != len(items):
            raise ValueError("regimes must have the same length as items")
        arrivals = [float(t) for t in arrival_times_s]
        if any(not math.isfinite(t) or t < 0.0 for t in arrivals) or any(
            b < a for a, b in zip(arrivals, arrivals[1:])
        ):
            raise ValueError("arrival_times_s must be finite, nonnegative, and sorted")

        self.metrics_trace = []
        self._refresh_metrics(strict=True)
        pre_start = float(self._metrics_cache.get("preemptions", 0.0))
        apc_hits_start = float(self._metrics_cache.get("prefix_cache_hits", 0.0))
        apc_q_start = float(self._metrics_cache.get("prefix_cache_queries", 0.0))

        t0 = time.perf_counter()
        self._t0_wall = t0
        stop_monitor = threading.Event()
        monitor = threading.Thread(target=self._poll_metrics, args=(stop_monitor,), daemon=True)
        monitor.start()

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
                    reg = str(regimes[i]) if regimes is not None else str(item.get("regime", ""))
                    futs.append(ex.submit(self._serve_one, i, item, arr_t, t0, reg))
                for fut in concurrent.futures.as_completed(futs):
                    records.append(fut.result())
        finally:
            stop_monitor.set()
            monitor.join(timeout=0.5)
            self._refresh_metrics(strict=False, record_trace=True)

        wall_makespan_s = max(1e-6, time.perf_counter() - t0)
        pre_end = float(self._metrics_cache.get("preemptions", pre_start))
        apc_hits_end = float(self._metrics_cache.get("prefix_cache_hits", apc_hits_start))
        apc_q_end = float(self._metrics_cache.get("prefix_cache_queries", apc_q_start))
        dq = max(0.0, apc_q_end - apc_q_start)
        dh = max(0.0, apc_hits_end - apc_hits_start)
        gauge_hr = float(self._metrics_cache.get("prefix_cache_hit_rate", float("nan")))
        kv_vals = [float(t["kv_util"]) for t in self.metrics_trace] if self.metrics_trace else [0.0]

        self.run_stats = dict(
            wall_makespan_s=float(wall_makespan_s),
            throughput_req_per_s=float(len(records) / wall_makespan_s),
            vllm_preemptions_total_delta=max(0.0, pre_end - pre_start),
            peak_kv_util=float(max(kv_vals)),
            mean_kv_util=float(np.mean(kv_vals)),
            apc_hits_delta=dh,
            apc_queries_delta=dq,
            apc_hit_rate=(dh / dq) if dq > 0.0 else gauge_hr,
        )
        records.sort(key=lambda r: r.position)
        return records


def build_live_arrival_times(
    n_items: int,
    base_rps: float,
    wave_profile: str = "5phase",
    surge_mult: float = 2.5,
    arrival_seed: int = 777,
) -> Tuple[List[float], List[str]]:
    """Build deterministic Poisson arrival timestamps matching Phase-0 bursty wave dynamics."""
    if n_items <= 0:
        return [], []
    if base_rps <= 0.0 or not math.isfinite(base_rps):
        raise ValueError("base_rps must be finite and positive")

    rng = np.random.default_rng(int(arrival_seed))
    arr_times: List[float] = []
    regimes: List[str] = []
    cur = 0.0

    # 5-phase wave matches `workloads.build_bursty_wave_workload` (warmup -> surge1 -> recovery -> surge2 -> cooldown)
    phases_5 = (
        ("warmup_low", 0.22, 0.45),
        ("surge_1", 0.42, 1.35),
        ("recovery_valley", 0.60, 0.45),
        ("surge_2_heavy", 0.82, 1.60),
        ("cooldown", 1.01, 0.50),
    )

    for i in range(n_items):
        frac = i / max(1, n_items)
        if wave_profile == "5phase":
            rate = base_rps * 0.50
            reg = "cooldown"
            for r_name, cum_f, mult in phases_5:
                if frac < cum_f:
                    rate = base_rps * mult
                    reg = r_name
                    break
        elif wave_profile == "3phase":
            if frac < 0.30:
                rate, reg = base_rps, "warmup_low"
            elif frac < 0.65:
                rate, reg = base_rps * float(surge_mult), "surge"
            else:
                rate, reg = base_rps, "recovery"
        elif wave_profile == "stationary":
            rate, reg = base_rps, "stationary"
        else:
            raise ValueError(f"unknown wave_profile: {wave_profile}")

        if i > 0:
            cur += float(rng.exponential(1.0 / max(1e-5, rate)))
        arr_times.append(cur)
        regimes.append(reg)

    return arr_times, regimes


def _build_live_policy(
    kind: str,
    slo_s: float,
    V: float,
    kv_shed_watermark: float = 0.92,
) -> ServingPolicy:
    if kind == "full":
        return FullPolicy()
    if kind == "deer":
        return DeerPolicy(0.95)
    if kind == "laser":
        return ConcurrentLaserPolicy(LaserConfig(load_mode="total"), name="LASER")
    if kind == "static_parex":
        return make_static_parex(0.02, mode="ewma", s_scale=0.05, enable_kv_shedding=False, name="Static-EWMA(s*=0.02)")
    if kind == "static_parex_shed":
        return make_static_parex(
            0.02,
            mode="ewma",
            s_scale=0.05,
            enable_kv_shedding=True,
            rho_shed=kv_shed_watermark,
            shed_criterion="risk_density",
            shed_on_projected_oom=True,
            name="Static-EWMA(s*=0.02)+Shed",
        )
    if kind == "static_parex_04":
        return make_static_parex(0.04, mode="ewma", s_scale=0.05, enable_kv_shedding=False, name="Static-EWMA(s*=0.04)")
    if kind == "static_parex_04_shed":
        return make_static_parex(
            0.04,
            mode="ewma",
            s_scale=0.05,
            enable_kv_shedding=True,
            rho_shed=kv_shed_watermark,
            shed_criterion="risk_density",
            shed_on_projected_oom=True,
            name="Static-EWMA(s*=0.04)+Shed",
        )
    if kind == "conparex_uniform":
        return make_conparex(
            enable_kv_shedding=True,
            rho_shed=kv_shed_watermark,
            live_threshold=False,
            tail_alpha_pk=0.0,
            tail_alpha_cong=0.0,
            shed_criterion="min_risk",
            shed_on_projected_oom=False,
            name="ConPAREX(uniform)",
        )
    if kind == "conparex_no_shed":
        return make_conparex(enable_kv_shedding=False, name="ConPAREX(no-shed)")
    if kind == "conparex_cold_b0":
        return make_conparex(enable_kv_shedding=True, self_calibrate_b0=False, rho_shed=kv_shed_watermark, name="ConPAREX(cold-b0)")
    if kind == "conparex":
        return make_conparex(enable_kv_shedding=True, rho_shed=kv_shed_watermark, name="ConPAREX")
    if kind == "lyapunov_parex":
        return make_lyapunov_parex(
            V=V,
            slo_e2e_s=slo_s,
            s_scale=0.05,
            enable_kv_shedding=True,
            rho_shed=kv_shed_watermark,
            shed_criterion="risk_density",
            shed_on_projected_oom=True,
            name=f"Lyapunov-PAREX(V={V:g})+Shed",
        )
    raise ValueError(f"unknown live policy: {kind}")


LIVE_POLICY_CHOICES = [
    "full",
    "deer",
    "laser",
    "static_parex",
    "static_parex_shed",
    "static_parex_04",
    "static_parex_04_shed",
    "conparex_uniform",
    "conparex_no_shed",
    "conparex_cold_b0",
    "conparex",
    "lyapunov_parex",
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="C7b Live concurrent vLLM edge-serving benchmark (ConPAREX)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts-jsonl", required=True, help="JSONL with {task_id, rendered_prompt, budget, prompt_tokens}")
    ap.add_argument("--policy", choices=LIVE_POLICY_CHOICES, required=True)
    ap.add_argument("--arrival-rps", type=float, default=0.16, help="Base arrival rate (req/s); scaled by wave profile")
    ap.add_argument("--bursty", action="store_true", help="Apply bursty arrival wave (uses --wave-profile)")
    ap.add_argument("--wave-profile", choices=["5phase", "3phase", "stationary"], default="5phase")
    ap.add_argument("--surge-mult", type=float, default=2.5, help="Surge multiplier when --wave-profile=3phase")
    ap.add_argument("--arrival-seed", type=int, default=777)
    ap.add_argument("--max-concurrency", type=int, default=12)
    ap.add_argument("--grid-every", type=int, default=512)
    ap.add_argument("--max-answer-tokens", type=int, default=64)
    ap.add_argument("--kv-shed-watermark", type=float, default=0.92)
    ap.add_argument("--kv-capacity-tokens", type=int, default=46080, help="Physical GPU KV pool capacity in tokens (for footprint ratio)")
    ap.add_argument("--request-timeout-s", type=float, default=3600.0, help="Per-HTTP completion timeout in seconds")
    ap.add_argument("--slo-s", type=float, default=45.0)
    ap.add_argument("--V", type=float, default=5.0)
    ap.add_argument("--limit", type=int, default=180)
    ap.add_argument("--wait-idle", action="store_true", help="Wait for vLLM running==0 & waiting==0 before starting")
    ap.add_argument("--warmup", action="store_true", help="Send a short warmup completion before timing")
    ap.add_argument("--skip-existing", action="store_true", help="Skip if summary & requests CSV already complete")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = [json.loads(line) for line in Path(a.prompts_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    items = items[: a.limit]

    sum_path = out_dir / f"live_{a.policy}_summary.json"
    req_path = out_dir / f"live_{a.policy}_requests.csv"
    if a.skip_existing and sum_path.is_file() and req_path.is_file():
        try:
            prev = json.loads(sum_path.read_text(encoding="utf-8"))
            if int(prev.get("n", -1)) == len(items):
                print(f"[SKIP] {a.policy} already completed (n={len(items)}) at {sum_path}")
                return 0
        except Exception:
            pass

    effective_wave = a.wave_profile if a.bursty else "stationary"
    arr_times, regimes = build_live_arrival_times(
        n_items=len(items),
        base_rps=a.arrival_rps,
        wave_profile=effective_wave,
        surge_mult=a.surge_mult,
        arrival_seed=a.arrival_seed,
    )

    client = VLLMLiveClient(a.base_url, a.model, timeout_s=a.request_timeout_s)
    if a.wait_idle:
        client.wait_until_idle(timeout_s=120.0)
    if a.warmup:
        client.warmup()
        if a.wait_idle:
            client.wait_until_idle(timeout_s=30.0)

    pol = _build_live_policy(a.policy, slo_s=a.slo_s, V=a.V, kv_shed_watermark=a.kv_shed_watermark)
    harness = LiveConcurrentHarness(
        client=client,
        policy=pol,
        max_concurrency=a.max_concurrency,
        grid_every=a.grid_every,
        slo_e2e_s=a.slo_s,
        max_answer_tokens=a.max_answer_tokens,
        kv_capacity_tokens=a.kv_capacity_tokens,
    )
    recs = harness.run_stream(items, arr_times, regimes=regimes)

    df = pd.DataFrame([asdict(r) for r in recs])
    df.to_csv(req_path, index=False)
    if harness.metrics_trace:
        pd.DataFrame(harness.metrics_trace).to_csv(out_dir / f"live_{a.policy}_trace.csv", index=False)

    aud = pol.audit_theorem1(c_max=a.max_concurrency)
    tot_reason = int(df["reasoning_tokens"].sum())
    tot_readout = int(df["readout_tokens"].sum())
    summary = dict(
        policy_key=a.policy,
        policy=pol.name,
        model=a.model,
        n=len(recs),
        arrival_rps=float(a.arrival_rps),
        wave_profile=effective_wave,
        max_concurrency=int(a.max_concurrency),
        slo_e2e_s=float(a.slo_s),
        e2e_mean_s=float(df["e2e_latency_s"].mean()),
        e2e_p50_s=float(df["e2e_latency_s"].quantile(0.50)),
        e2e_p95_s=float(df["e2e_latency_s"].quantile(0.95)),
        e2e_p99_s=float(df["e2e_latency_s"].quantile(0.99)),
        queue_wait_mean_s=float(df["queue_wait_s"].mean()),
        queue_wait_p95_s=float(df["queue_wait_s"].quantile(0.95)),
        service_mean_s=float(df["service_s"].mean()),
        slo_attainment=float(df["slo_met"].mean()),
        early_exit_rate=float(df["early"].mean()),
        shed_exits=int(df["shed_exit"].sum()),
        mean_s_star_dispatch=float(df["s_star_dispatch"].mean()) if df["s_star_dispatch"].notna().any() else float("nan"),
        b0_calibrated=getattr(pol, "b0_calibrated", None),
        mean_q_feedback=float(df["q_feedback"].mean()),
        total_reasoning_tokens=tot_reason,
        total_readout_tokens=tot_readout,
        total_generated_tokens=tot_reason + tot_readout,
        mean_generated_tokens=float((tot_reason + tot_readout) / max(1, len(recs))),
        mean_policy_cpu_ms=float(1000.0 * df["policy_cpu_s"].mean()),
        telemetry_failures=int(harness.telemetry_failures),
        **harness.run_stats,
        theorem1_audit=asdict(aud) if aud is not None else None,
    )
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
