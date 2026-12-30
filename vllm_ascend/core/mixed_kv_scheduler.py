# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import time
from functools import partial

from vllm.exceptions import VLLMValidationError
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.output import KVCachePackedMetadata
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

from vllm_ascend.core.mixed_kv_arena import STORAGE_PRECISIONS, MixedKVArena, packed_attention_group_id
from vllm_ascend.core.mixed_kv_page_pool import (
    PoolExhausted,
    SharedLivePagePool,
    shared_subpages_per_manager_block,
    use_shared_page_pool,
)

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


class SharedPageKVCacheManager(KVCacheManager):
    """D1 scheduler-side allocator for a single shared BF16/INT8 page pool."""

    def __init__(self, kv_cache_config, *args, **kwargs):
        super().__init__(kv_cache_config, *args, **kwargs)
        self.attention_group_id = packed_attention_group_id(kv_cache_config.kv_cache_groups)
        self.attention_manager = self.coordinator.single_type_managers[self.attention_group_id]
        self.page_size = self.attention_manager.block_size
        self.subpages = shared_subpages_per_manager_block(self.page_size)
        capacity_units = (kv_cache_config.num_blocks - 1) * self.subpages * 2
        self.pool = SharedLivePagePool(capacity_units, self.subpages)
        self.request_layouts: dict[str, str] = {}
        self.request_requested: dict[str, str] = {}
        self.prefill_pending_release: set[str] = set()
        self.legacy_started: set[str] = set()
        self.fallback_events: list[dict] = []
        max_request_blocks = cdiv(self.max_model_len, self.page_size)
        if self.pool.free_pairs < max_request_blocks * self.subpages:
            raise ValueError(
                "D1 shared page pool needs enough BF16 pairs for one max-length request. Reduce --max-model-len."
            )

    @property
    def usage(self) -> float:
        return self.pool.used_pairs / self.pool.capacity_pairs

    def layout(self, request_id: str) -> str | None:
        return self.request_layouts.get(request_id)

    def requested_precision(self, request) -> str:
        precision = request_precision(request.sampling_params)
        return "bf16" if precision == "auto" else precision

    def _prefill_open(self, request) -> bool:
        return request.num_computed_tokens < request.num_prompt_tokens

    def _choose_layout(self, request, needed_blocks: int) -> str | None:
        request_id = request.request_id
        if request_id in self.request_layouts:
            return self.request_layouts[request_id]
        requested = self.requested_precision(request)
        if requested != "int8":
            layout = "legacy_bf16"
        else:
            prefill_temp = self._prefill_open(request)
            native_pairs = needed_blocks * self.subpages * (2 if prefill_temp else 1)
            if self.pool.free_pairs >= native_pairs:
                layout = "native"
            elif self.pool.free_pairs >= needed_blocks * self.subpages:
                # Reservation for INT8 -> BF16 fallback cannot be guaranteed
                # before the first write: choose the legacy layout up front.
                layout = "legacy_int8"
            else:
                return None
        self.request_layouts[request_id] = layout
        self.request_requested[request_id] = requested
        if layout == "legacy_int8":
            event = {
                "event": "legacy_fallback",
                "request_id": request_id,
                "reason": "insufficient_fallback_reservation",
                "free_pairs": self.pool.free_pairs,
                "needed_blocks": needed_blocks,
            }
            self.fallback_events.append(event)
            logger.info("d1_page_event %s", json.dumps(event))
        return layout

    def has_storage_for_request(self, request, num_tokens: int) -> bool:
        request_id = request.request_id
        existing = len(self.attention_manager.req_to_blocks.get(request_id, ()))
        needed = cdiv(num_tokens, self.page_size) - existing
        if needed <= 0:
            return True
        layout = self._choose_layout(request, needed)
        if layout is None:
            return False
        if layout == "native":
            pairs = needed * self.subpages * (2 if self._prefill_open(request) else 1)
        else:
            pairs = needed * self.subpages
        return self.pool.free_pairs >= pairs

    def allocate_slots(self, request, *args, **kwargs):
        request_id = request.request_id
        blocks = super().allocate_slots(request, *args, **kwargs)
        if blocks is None:
            return None
        block_ids = blocks.get_block_ids()[self.attention_group_id]
        if not block_ids:
            return blocks
        layout = self.request_layouts.get(request_id)
        if layout is None:
            layout = self._choose_layout(request, len(block_ids))
            if layout is None:
                raise PoolExhausted("D1 shared page pool exhausted after scheduler admitted the request.")
        if layout == "native":
            pformat = "int8"
            prefill_temp = self._prefill_open(request)
        else:
            pformat = "bf16"
            prefill_temp = False
        for block_id in block_ids:
            self.pool.allocate_block(
                block_id,
                owner=request_id,
                format=pformat,
                prefill_temp=prefill_temp if pformat == "int8" else False,
            )
            self.pool.release_events.append(
                {
                    "event": "allocate",
                    "request_id": request_id,
                    "block_id": block_id,
                    "format": pformat,
                    "prefill_temp": prefill_temp if pformat == "int8" else False,
                    "mapping": list(self.pool.block_update(block_id)),
                }
            )
        return blocks

    def free(self, request):
        request_id = request.request_id
        self.pool.free_owner(request_id)
        self.request_layouts.pop(request_id, None)
        self.request_requested.pop(request_id, None)
        self.prefill_pending_release.discard(request_id)
        self.legacy_started.discard(request_id)
        super().free(request)

    def mark_prefill_complete(self, request_id: str) -> None:
        if self.request_layouts.get(request_id) == "native":
            self.prefill_pending_release.add(request_id)

    def release_pending_prefills(self) -> None:
        for request_id in list(self.prefill_pending_release):
            self.pool.release_prefill_temp_for_owner(request_id)
            self.prefill_pending_release.discard(request_id)

    def take_updates(self) -> dict[int, tuple[int, ...]]:
        return self.pool.take_updates()

    def drain_events(self) -> None:
        events = self.pool.release_events
        self.pool.release_events = []
        for event in events:
            logger.info("d1_page_event %s", json.dumps(event))


class MixedKVScheduler(Scheduler):
    """Select the format before dispatching each synchronous model step."""

    def __init__(self, vllm_config, *args, **kwargs):
        from vllm_ascend.ascend_config import MixedKVCacheConfig

        self.mixed_kv = MixedKVCacheConfig(**vllm_config.additional_config["mixed_kv_cache_config"])
        if self.mixed_kv.packed_pages:
            self.kv_cache_manager_cls = partial(PackedKVCacheManager, bf16_units=4 if self.mixed_kv.packed_int4 else 2)
        elif self.mixed_kv.shared_page_pool:
            self.kv_cache_manager_cls = SharedPageKVCacheManager
        super().__init__(vllm_config, *args, **kwargs)
        self.downshifted_requests: set[str] = set()

    def schedule(self, throttle_prefills: bool = False):
        manager = self.kv_cache_manager
        shared = isinstance(manager, SharedPageKVCacheManager)
        if shared:
            manager.release_pending_prefills()
        packed = isinstance(manager, PackedKVCacheManager)
        if packed:
            self._reclaim_packed_pages(manager)
        output = super().schedule(throttle_prefills)
        if shared:
            if output.num_scheduled_tokens:
                for request_id, scheduled_tokens in output.num_scheduled_tokens.items():
                    request = self.requests[request_id]
                    prev_computed = request.num_computed_tokens - scheduled_tokens
                    if (
                        manager.layout(request_id) == "native"
                        and prev_computed < request.num_prompt_tokens <= request.num_computed_tokens
                    ):
                        manager.mark_prefill_complete(request_id)
                updates = manager.take_updates()
                output.kv_cache_packed_metadata = KVCachePackedMetadata(
                    updates, [], manager.pool.used_units, manager.pool.capacity_units
                )
                formats = {}
                for request_id in output.num_scheduled_tokens:
                    request = self.requests[request_id]
                    layout = manager.layout(request_id)
                    if layout == "native":
                        formats[request_id] = ("int8", False)
                    elif layout == "legacy_int8":
                        first = request_id not in manager.legacy_started
                        if first:
                            manager.legacy_started.add(request_id)
                        formats[request_id] = ("int8", first)
                    else:
                        requested = manager.requested_precision(request)
                        if requested not in STORAGE_PRECISIONS:
                            requested = "bf16"
                        formats[request_id] = (requested, False)
                output.kv_cache_request_formats = formats
                manager.drain_events()
            return output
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
            return output

        computed = {entry.req_id: entry.num_computed_tokens for entry in output.scheduled_new_reqs}
        cached = output.scheduled_cached_reqs
        computed.update(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
        under_pressure = self.kv_cache_manager.usage >= self.mixed_kv.downshift_watermark
        formats = {}
        for request_id in output.num_scheduled_tokens:
            requested = request_precision(self.requests[request_id].sampling_params)
            convert = False
            effective = requested
            if requested == "auto":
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


def configure_mixed_kv(config, ascend_config) -> None:
    import torch

    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType

    parallel = config.parallel_config
    scheduler = config.scheduler_config
    cache = config.cache_config
    model = config.model_config
    requirements = {
        "Ascend 910B/910C": get_ascend_device_type() in (AscendDeviceType.A2, AscendDeviceType.A3),
        "--dtype bfloat16 --kv-cache-dtype auto": model.dtype == torch.bfloat16 and cache.cache_dtype == "auto",
        "--enforce-eager": model.enforce_eager,
        "--no-async-scheduling": scheduler.async_scheduling is False,
        "--no-enable-prefix-caching": not cache.enable_prefix_caching,
        "standard scheduler": scheduler.scheduler_cls
        in (
            None,
            "vllm_ascend.core.mixed_kv_scheduler.MixedKVScheduler",
        )
        and not ascend_config.scheduler_config.enable_balance_scheduling,
        "TP=PP=DP=PCP=DCP=1": (
            parallel.tensor_parallel_size
            == parallel.pipeline_parallel_size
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

    mixed = ascend_config.mixed_kv_cache_config
    if mixed.packed_int4 and not mixed.packed_pages:
        raise ValueError("packed_int4 requires packed_pages.")
    if (mixed.packed_pages or mixed.shared_page_pool) and (
        cache.enable_extensible_kv_cache
        or model.original_max_model_len == -1
        or config.attention_config.hisparse_config is not None
    ):
        raise ValueError("Mixed KV shared/packed pages need an explicit max model length and a fixed device cache budget.")

    additional = config.additional_config["mixed_kv_cache_config"]
    additional["enabled"] = True
    additional["packed_pages"] = mixed.packed_pages
    additional["packed_int4"] = mixed.packed_int4
    additional["shared_page_pool"] = mixed.shared_page_pool
    scheduler.scheduler_cls = "vllm_ascend.core.mixed_kv_scheduler.MixedKVScheduler"
