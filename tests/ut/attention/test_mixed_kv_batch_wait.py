# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the default-off same-precision waiting preference."""

from types import SimpleNamespace
from unittest.mock import patch

from vllm_ascend.ascend_config import MixedKVCacheConfig
from vllm_ascend.core.mixed_kv_scheduler import MixedKVScheduler


class _Queue:
    def __init__(self, items):
        self.items = list(items)

    def __iter__(self):
        return iter(self.items)

    def __len__(self):
        return len(self.items)

    def remove_requests(self, requests):
        removed = {id(request) for request in requests}
        self.items = [request for request in self.items if id(request) not in removed]

    def prepend_requests(self, requests):
        self.items = list(reversed(list(requests))) + self.items


def _request(request_id, precision, age_ms):
    return SimpleNamespace(
        request_id=request_id,
        sampling_params=SimpleNamespace(extra_args={"kv_cache_precision": precision}),
        arrival_time=1000.0 - age_ms / 1000.0,
    )


def _scheduler(waiting, running=(), wait_ms=32.0, policy="FCFS"):
    scheduler = object.__new__(MixedKVScheduler)
    scheduler.waiting = _Queue(waiting)
    scheduler.running = list(running)
    scheduler._same_precision_wait_s = wait_ms / 1000.0
    scheduler._schedule_trace_path = None
    scheduler.policy = SimpleNamespace(name=policy)
    scheduler.cache_aware_window = 0
    return scheduler


def test_same_precision_wait_config_defaults_disabled():
    config = MixedKVCacheConfig(enabled=True)
    assert config.same_precision_wait_ms == 0.0
    config = MixedKVCacheConfig(enabled=True, same_precision_wait_ms=32.0)
    assert config.same_precision_wait_ms == 32.0


def test_same_precision_reorders_waiting_within_budget():
    running = [_request("run-bf16", "bf16", 500)]
    int8_old = _request("i-old", "int8", 6)
    bf16_new = _request("b-new", "bf16", 1)
    int8_new = _request("i-new", "int8", 2)
    bf16_mid = _request("b-mid", "bf16", 3)
    # FCFS queue order is arrival order: oldest first.
    scheduler = _scheduler([int8_old, bf16_mid, int8_new, bf16_new], running)
    with patch("vllm_ascend.core.mixed_kv_scheduler.time.time", return_value=1000.0):
        info = scheduler._reorder_waiting_for_same_precision()
    assert info["preferred"] == "bf16"
    assert info["reordered"] is True
    assert [request.request_id for request in scheduler.waiting.items] == [
        "b-mid",
        "b-new",
        "i-old",
        "i-new",
    ]
    assert [request.request_id for request in scheduler.running] == ["run-bf16"]
    assert all(
        request.sampling_params.extra_args["kv_cache_precision"] in ("bf16", "int8")
        for request in scheduler.waiting.items
    )


def test_same_precision_restores_fair_order_after_budget():
    running = [_request("run-bf16", "bf16", 500)]
    # Oldest waiting request has exceeded the 32 ms budget.
    old_int8 = _request("i-old", "int8", 40)
    new_bf16 = _request("b-new", "bf16", 1)
    scheduler = _scheduler([old_int8, new_bf16], running)
    with patch("vllm_ascend.core.mixed_kv_scheduler.time.time", return_value=1000.0):
        info = scheduler._reorder_waiting_for_same_precision()
    assert info["reordered"] is False
    assert [request.request_id for request in scheduler.waiting.items] == ["i-old", "b-new"]


def test_same_precision_does_not_idle_or_reorder_without_same_class():
    running = [_request("run-bf16", "bf16", 500)]
    waiting = [_request("i-1", "int8", 5), _request("i-2", "int8", 1)]
    scheduler = _scheduler(waiting, running)
    with patch("vllm_ascend.core.mixed_kv_scheduler.time.time", return_value=1000.0):
        info = scheduler._reorder_waiting_for_same_precision()
    assert info["reordered"] is False
    assert [request.request_id for request in scheduler.waiting.items] == ["i-1", "i-2"]


def test_same_precision_skips_mixed_running_batch():
    running = [_request("run-bf16", "bf16", 500), _request("run-int8", "int8", 400)]
    waiting = [_request("i-1", "int8", 5), _request("b-1", "bf16", 1)]
    scheduler = _scheduler(waiting, running)
    with patch("vllm_ascend.core.mixed_kv_scheduler.time.time", return_value=1000.0):
        info = scheduler._reorder_waiting_for_same_precision()
    assert info["reordered"] is False
    assert [request.request_id for request in scheduler.waiting.items] == ["i-1", "b-1"]


def test_same_precision_disabled_by_default_and_non_fcfs_skips():
    waiting = [_request("i-1", "int8", 5), _request("b-1", "bf16", 1)]
    scheduler = _scheduler(waiting, [_request("run", "bf16", 10)], wait_ms=0.0)
    with patch("vllm_ascend.core.mixed_kv_scheduler.time.time", return_value=1000.0):
        info = scheduler._reorder_waiting_for_same_precision()
    assert info["enabled"] is False and info["reordered"] is False
    scheduler = _scheduler(waiting, [_request("run", "bf16", 10)], policy="PRIORITY")
    with patch("vllm_ascend.core.mixed_kv_scheduler.time.time", return_value=1000.0):
        info = scheduler._reorder_waiting_for_same_precision()
    assert info["reordered"] is False
    assert [request.request_id for request in scheduler.waiting.items] == ["i-1", "b-1"]


def test_same_precision_skips_auto_precision_waiting():
    waiting = [_request("i-1", "int8", 5), _request("a-1", "auto", 1)]
    scheduler = _scheduler(waiting, [_request("run", "bf16", 10)])
    with patch("vllm_ascend.core.mixed_kv_scheduler.time.time", return_value=1000.0):
        info = scheduler._reorder_waiting_for_same_precision()
    assert info["reordered"] is False
    assert [request.request_id for request in scheduler.waiting.items] == ["i-1", "a-1"]


def test_same_precision_restores_previously_reordered_queue_after_budget():
    running = [_request("run-bf16", "bf16", 500)]
    int8_old = _request("i-old", "int8", 5)
    bf16_new = _request("b-new", "bf16", 1)
    scheduler = _scheduler([int8_old, bf16_new], running)
    with patch("vllm_ascend.core.mixed_kv_scheduler.time.time", return_value=1000.0):
        first = scheduler._reorder_waiting_for_same_precision()
    assert first["reordered"] is True
    assert [request.request_id for request in scheduler.waiting.items] == ["b-new", "i-old"]
    # Once the oldest request exceeds the wait budget, restore original fair order.
    with patch("vllm_ascend.core.mixed_kv_scheduler.time.time", return_value=1001.0):
        second = scheduler._reorder_waiting_for_same_precision()
    assert second["reordered"] is False
    assert second["restored_fair_order"] is True
    assert [request.request_id for request in scheduler.waiting.items] == ["i-old", "b-new"]
