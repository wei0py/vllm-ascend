# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
import time
from functools import partial

from vllm.exceptions import VLLMValidationError
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import KVCachePackedMetadata
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

from vllm_ascend.core.mixed_kv_arena import STORAGE_PRECISIONS, MixedKVArena, packed_attention_group_id

REQUEST_KEY = "kv_cache_precision"
PRECISIONS = (*STORAGE_PRECISIONS, "auto")


def request_precision(params) -> str:
    extra_args = getattr(params, "extra_args", None) or {}
    precision = extra_args.get(REQUEST_KEY, "bf16")
    if precision not in PRECISIONS:
        raise VLLMValidationError(f"Choose one of {', '.join(PRECISIONS)}.", parameter=REQUEST_KEY, value=precision)
    return precision


class PackedKVCacheManager(KVCacheManager):
    """Charge each allocation based on the request's effective format."""

    def __init__(self, kv_cache_config, *args, bf16_units=2, **kwargs):
        super().__init__(kv_cache_config, *args, **kwargs)
        self.arena = MixedKVArena(kv_cache_config.num_blocks - 1, bf16_units)
        self.attention_group_id = packed_attention_group_id(kv_cache_config.kv_cache_groups)
        self.attention_manager = self.coordinator.single_type_managers[self.attention_group_id]
        self.page_size = self.attention_manager.block_size
        self.downshifted_requests: set[str] = set()
        if self.arena.free_pages("bf16") < cdiv(self.max_model_len, self.page_size):
            raise ValueError("Packed KV needs enough BF16 pages for one max-length request. Reduce --max-model-len.")

    @property
    def usage(self) -> float:
        return self.arena.used_units / self.arena.num_units

    def precision(self, request) -> str:
        requested = request_precision(request.sampling_params)
        if requested == "auto":
            return "int8" if request.request_id in self.downshifted_requests else "bf16"
        return requested

    def has_storage_for_request(self, request, num_tokens: int) -> bool:
        existing = len(self.attention_manager.req_to_blocks.get(request.request_id, ()))
        needed = cdiv(num_tokens, self.page_size) - existing
        return needed <= self.arena.free_pages(self.precision(request))

    def allocate_slots(self, request, *args, **kwargs):
        blocks = super().allocate_slots(request, *args, **kwargs)
        if blocks is not None:
            self.arena.allocate(blocks.get_block_ids()[self.attention_group_id], self.precision(request))
        return blocks

    def free(self, request):
        block_ids = self.get_block_ids(request.request_id)[self.attention_group_id]
        self.arena.free(block_ids)
        super().free(request)

    def downshift(self, request) -> None:
        block_ids = self.get_block_ids(request.request_id)[self.attention_group_id]
        self.arena.downshift(block_ids, request.num_computed_tokens, self.page_size)
        self.downshifted_requests.add(request.request_id)


class MixedKVScheduler(Scheduler):
    """Select the format before dispatching each synchronous model step."""

    def __init__(self, vllm_config, *args, **kwargs):
        from vllm_ascend.ascend_config import MixedKVCacheConfig

        self.mixed_kv = MixedKVCacheConfig(**vllm_config.additional_config["mixed_kv_cache_config"])
        if self.mixed_kv.packed_pages:
            self.kv_cache_manager_cls = partial(PackedKVCacheManager, bf16_units=4 if self.mixed_kv.packed_int4 else 2)
        super().__init__(vllm_config, *args, **kwargs)
        self.downshifted_requests: set[str] = set()
        self._same_precision_wait_s = self.mixed_kv.same_precision_wait_ms / 1000.0
        self._schedule_trace_path = os.getenv("VLLM_ASCEND_MIXED_KV_SCHED_TRACE")

    def _request_class(self, request) -> str | None:
        precision = request_precision(request.sampling_params)
        return precision if precision in ("bf16", "int8") else None

    def _reorder_waiting_for_same_precision(self) -> dict:
        """Default-off bounded preference for same-precision waiting requests.

        Only ordering of explicit bf16/int8 WAITING requests is changed. Running
        requests, preemption and per-request precision are untouched. The
        original arrival (fair) order is restored immediately once the oldest
        waiting request reaches the configured wait budget, when the running
        batch is mixed, or when no waiting request shares the preferred
        precision.
        """
        info = {
            "enabled": self._same_precision_wait_s > 0,
            "preferred": None,
            "reordered": False,
            "restored_fair_order": False,
            "oldest_wait_ms": None,
            "budget_ms": round(self._same_precision_wait_s * 1000, 3),
        }
        if self._same_precision_wait_s <= 0:
            return info
        if getattr(self, "policy", None) is not None and getattr(self.policy, "name", str(self.policy)) != "FCFS":
            return info
        if getattr(self, "cache_aware_window", 0):
            return info
        waiting = list(self.waiting)
        if len(waiting) < 2:
            return info
        fair_order = sorted(waiting, key=lambda request: request.arrival_time)
        waiting_precisions = [self._request_class(request) for request in fair_order]
        if any(precision is None for precision in waiting_precisions):
            return info
        running_precisions = [self._request_class(request) for request in self.running]
        if any(precision is None for precision in running_precisions):
            return info
        now = time.time()
        oldest = fair_order[0]
        waited = max(0.0, now - oldest.arrival_time)
        info["oldest_wait_ms"] = round(waited * 1000, 3)
        info["waiting_by_precision"] = {
            precision: {
                "count": waiting_precisions.count(precision),
                "max_wait_ms": round(
                    max(now - request.arrival_time for request, p in zip(fair_order, waiting_precisions) if p == precision)
                    * 1000,
                    3,
                ),
            }
            for precision in sorted(set(waiting_precisions))
        }
        preferred = None
        if not running_precisions:
            preferred = waiting_precisions[0]
        elif len(set(running_precisions)) == 1:
            preferred = running_precisions[0]
        info["preferred"] = preferred
        if (
            preferred is not None
            and preferred in waiting_precisions
            and waited < self._same_precision_wait_s
        ):
            target_order = [
                request
                for request, precision in zip(fair_order, waiting_precisions)
                if precision == preferred
            ] + [
                request
                for request, precision in zip(fair_order, waiting_precisions)
                if precision != preferred
            ]
            info["reordered"] = True
        else:
            target_order = fair_order
        current_ids = [request.request_id for request in waiting]
        target_ids = [request.request_id for request in target_order]
        if current_ids == target_ids:
            info["reordered"] = False
            return info
        self.waiting.remove_requests(waiting)
        self.waiting.prepend_requests(reversed(target_order))
        if not info["reordered"]:
            info["restored_fair_order"] = True
        else:
            info["order_before"] = [
                [request.request_id, precision]
                for request, precision in zip(waiting, [self._request_class(request) for request in waiting])
            ]
            info["order_after"] = [
                [request.request_id, self._request_class(request)] for request in target_order
            ]
        return info

    def _trace_schedule(self, info: dict, output, formats: dict) -> None:
        if not self._schedule_trace_path or not output.num_scheduled_tokens:
            return
        now = time.time()
        entry = dict(info)
        entry["step"] = getattr(self, "current_step", 0) + 1
        entry["running_by_precision"] = {
            precision: sum(
                1 for request in self.running if self._request_class(request) == precision
            )
            for precision in ("bf16", "int8")
        }
        entry["admitted"] = {
            request_id: {
                "precision": formats.get(request_id, [None])[0],
                "wait_ms": round(
                    max(0.0, now - self.requests[request_id].arrival_time) * 1000, 3
                )
                if request_id in self.requests
                else None,
            }
            for request_id in output.num_scheduled_tokens
        }
        try:
            with open(self._schedule_trace_path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def schedule(self, throttle_prefills: bool = False):
        manager = self.kv_cache_manager
        packed = isinstance(manager, PackedKVCacheManager)
        if packed:
            self._reclaim_packed_pages(manager)
            order_info = None
        else:
            order_info = self._reorder_waiting_for_same_precision()
        output = super().schedule(throttle_prefills)
        if packed:
            manager.downshifted_requests.difference_update(output.finished_req_ids)
            if output.num_scheduled_tokens:
                updates = manager.arena.take_updates()
                output.kv_cache_packed_metadata = KVCachePackedMetadata(
                    updates.pages, updates.downshifts, manager.arena.used_units, manager.arena.used_pages
                )
                output.kv_cache_request_formats = {
                    request_id: (manager.precision(self.requests[request_id]), False)
                    for request_id in output.num_scheduled_tokens
                }
            return output

        self.downshifted_requests.difference_update(output.finished_req_ids)
        if not output.num_scheduled_tokens:
            if order_info is not None and self._schedule_trace_path:
                self._trace_schedule(order_info, output, {})
            return output

        formats = {}
        computed = None
        under_pressure = None
        for request_id in output.num_scheduled_tokens:
            requested = request_precision(self.requests[request_id].sampling_params)
            if requested != "auto":
                formats[request_id] = (requested, False)
                continue
            if computed is None:
                computed = {entry.req_id: entry.num_computed_tokens for entry in output.scheduled_new_reqs}
                cached = output.scheduled_cached_reqs
                computed.update(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
                under_pressure = self.kv_cache_manager.usage >= self.mixed_kv.downshift_watermark
            convert = False
            if request_id in self.downshifted_requests:
                effective = "int8"
            elif under_pressure and computed[request_id] >= self.mixed_kv.min_downshift_tokens:
                effective = "int8"
                convert = computed[request_id] > 0
                self.downshifted_requests.add(request_id)
            else:
                effective = "bf16"
            formats[request_id] = (effective, convert)
        output.kv_cache_request_formats = formats
        if order_info is not None and self._schedule_trace_path:
            self._trace_schedule(order_info, output, formats)
        return output

    def _handle_failed_recving(self, failed_req_ids: set[str]) -> set[str]:
        """Recompute running requests whose mixed KV layout was invalidated."""
        affected: set[str] = set()
        remaining: set[str] = set()
        timestamp = time.monotonic()
        for req_id in failed_req_ids:
            request = self.requests.get(req_id)
            if request is None:
                continue
            if request.status == RequestStatus.RUNNING:
                if request in self.running:
                    self.running.remove(request)
                self._preempt_request(request, timestamp)
                affected.add(req_id)
            else:
                remaining.add(req_id)
        if remaining:
            affected.update(super()._handle_failed_recving(remaining))
        return affected

    def _reclaim_packed_pages(self, manager: PackedKVCacheManager) -> None:
        for request in reversed(self.running):
            if manager.usage < self.mixed_kv.downshift_watermark:
                break
            if (
                request.num_computed_tokens >= self.mixed_kv.min_downshift_tokens
                and request_precision(request.sampling_params) == "auto"
                and request.request_id not in manager.downshifted_requests
            ):
                manager.downshift(request)


    def add_request(self, request) -> None:
        if (
            self.vllm_config.scheduler_config.async_scheduling
            and request_precision(request.sampling_params) == "auto"
        ):
            raise VLLMValidationError(
                "kv_cache_precision=auto requires synchronous MixedKV scheduling; "
                "start with --no-async-scheduling for auto downshift",
                parameter=REQUEST_KEY,
                value="auto",
            )
        super().add_request(request)


class AsyncMixedKVScheduler(MixedKVScheduler, AsyncScheduler):
    """Fixed-page explicit-precision MixedKV with native async scheduling.

    Only fixed-page requests with an explicit single precision are accepted
    here; auto downshift/conversion stays on the synchronous scheduler.
    """

def configure_mixed_kv(config, ascend_config) -> None:
    import torch

    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType

    parallel = config.parallel_config
    scheduler = config.scheduler_config
    cache = config.cache_config
    model = config.model_config
    mixed = ascend_config.mixed_kv_cache_config
    requirements = {
        "Ascend 910B/910C": get_ascend_device_type() in (AscendDeviceType.A2, AscendDeviceType.A3),
        "--dtype bfloat16 --kv-cache-dtype auto": model.dtype == torch.bfloat16 and cache.cache_dtype == "auto",
        **({} if mixed.graph_decode else {"--enforce-eager": model.enforce_eager}),
        "fixed-page MixedKV for async scheduling (or --no-async-scheduling)": (
            scheduler.async_scheduling is False or not mixed.packed_pages
        ),
        "--no-enable-prefix-caching": not cache.enable_prefix_caching,
        "standard scheduler": scheduler.scheduler_cls
        in (
            None,
            "vllm_ascend.core.mixed_kv_scheduler.MixedKVScheduler",
            "vllm_ascend.core.mixed_kv_scheduler.AsyncMixedKVScheduler",
        )
        and not ascend_config.scheduler_config.enable_balance_scheduling,
        "TP=PP=DP=PCP=DCP=1 (or TP=2 with graph_decode)": (
            (
                parallel.tensor_parallel_size == 1
                or (parallel.tensor_parallel_size == 2 and mixed.graph_decode)
            )
            and parallel.pipeline_parallel_size
            == parallel.data_parallel_size
            == parallel.prefill_context_parallel_size
            == parallel.decode_context_parallel_size
            == 1
        ),
        "unquantized causal decoder": config.quant_config is None
        and not model.is_encoder_decoder
        and model.runner_type == "generate"
        and not model.use_mla,
        "no speculative decoding, KV transfer/offload, or LoRA": (
            config.speculative_config is None
            and config.kv_transfer_config is None
            and config.lora_config is None
            and not ascend_config.sparse_kv_offload_config.enabled
        ),
        "ND attention cache": not ascend_config.enable_kv_nz,
    }
    if missing := [name for name, passed in requirements.items() if not passed]:
        raise ValueError("Mixed KV configuration requires " + ", ".join(missing) + ".")

    if parallel.tensor_parallel_size > 1 and mixed.packed_pages:
        raise ValueError("Packed KV is only supported on TP=1.")
    if mixed.packed_int4 and not mixed.packed_pages:
        raise ValueError("packed_int4 requires packed_pages.")
    if mixed.packed_pages and (
        cache.enable_extensible_kv_cache
        or model.original_max_model_len == -1
        or config.attention_config.hisparse_config is not None
    ):
        raise ValueError("Packed KV needs an explicit max model length and a fixed device cache budget.")

    additional = config.additional_config["mixed_kv_cache_config"]
    additional["enabled"] = True
    additional["packed_pages"] = mixed.packed_pages
    additional["packed_int4"] = mixed.packed_int4
    additional["graph_decode"] = mixed.graph_decode
    if scheduler.async_scheduling:
        scheduler.scheduler_cls = "vllm_ascend.core.mixed_kv_scheduler.AsyncMixedKVScheduler"
    else:
        scheduler.scheduler_cls = "vllm_ascend.core.mixed_kv_scheduler.MixedKVScheduler"
