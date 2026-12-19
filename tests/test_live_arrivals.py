"""Live-runner scheduling checks without a GPU or an HTTP server."""
import time

import pytest

from dynamic_parex.baselines import FullPolicy
from dynamic_parex.live.vllm_runner import LiveConcurrentHarness


class FakeClient:
    def metrics(self):
        return dict(kv_util=0.0, running=0, waiting=0, preemptions=0.0)

    def generate_reasoning_chunk(self, prefix, chunk_tokens, seed=1):
        time.sleep(0.02)
        return "reasoning", 1, True

    def trial_readout(self, prefix):
        return "42", 0.99, 1, r"\boxed{42}"


def test_worker_queue_delay_is_included_in_e2e_latency():
    harness = LiveConcurrentHarness(FakeClient(), FullPolicy(), max_concurrency=1)
    items = [dict(task_id=str(i), rendered_prompt="Question", budget=16) for i in range(3)]
    records = harness.run_stream(items, [0.0, 0.0, 0.0])
    assert [r.arrival_s for r in records] == [0.0, 0.0, 0.0]
    assert records[1].dispatch_s >= records[0].finish_s
    assert records[2].dispatch_s >= records[1].finish_s
    assert records[1].queue_wait_s >= records[0].service_s
    for record in records:
        assert record.e2e_latency_s == pytest.approx(record.queue_wait_s + record.service_s)
    assert harness._waiting_count == 0


def test_invalid_arrival_stream_is_rejected():
    harness = LiveConcurrentHarness(FakeClient(), FullPolicy(), max_concurrency=1)
    with pytest.raises(ValueError, match="same length"):
        harness.run_stream([], [0.0])
    with pytest.raises(ValueError, match="sorted"):
        harness.run_stream([{}, {}], [1.0, 0.0])
