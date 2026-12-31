# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Request-scoped BF16, INT8 and INT4 pages for eager dense attention."""

import os
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cached_property
from itertools import accumulate

import torch
from vllm.logger import init_logger

from vllm_ascend.attention.native_c8_calibration import (
    get_calibration_collector,
    load_calibration_document,
    load_calibration_entry,
    model_snapshot_identity,
    shard_layer_entry,
    validate_calibration_document,
)
from vllm_ascend.compilation.updatable_graph import get_active_graph, register_task
from vllm_ascend.core.mixed_kv_arena import STORAGE_PRECISIONS, units_for_precision

logger = init_logger(__name__)

READ_TILE = 16
GATHER_OUTPUT_SENTINEL = 12352.0

# Set by the ACL graph manager during the second (native INT8) capture pass.
# "int8" selects the graph-capturable fixed-page INT8 decode path; None keeps
# the normal eager/BF16 behavior.
mixed_kv_capture_format: ContextVar[str | None] = ContextVar("mixed_kv_capture_format", default=None)


def set_mixed_kv_capture_format(value: str | None):
    return mixed_kv_capture_format.set(value)


def reset_mixed_kv_capture_format(token) -> None:
    mixed_kv_capture_format.reset(token)


def get_mixed_kv_capture_format() -> str | None:
    return mixed_kv_capture_format.get()


@dataclass
class FormatBatch:
    precision: str
    query_rows: torch.Tensor
    read_pages: torch.Tensor
    read_offsets: torch.Tensor
    write_pages: torch.Tensor
    write_offsets: torch.Tensor
    convert_rows: torch.Tensor
    query_ends: list[int]
    kv_ends: list[int]
    identity_rows: bool = False


@dataclass
class PackedKVStep:
    addresses: torch.Tensor
    # Physical source planes and token offsets, before any new cache writes.
    conversions: tuple[torch.Tensor, torch.Tensor] | None
    used_units: int
    used_pages: int
    kernel_block_size: int | None = None


@dataclass
class DecodePlan:
    reordered_rows: torch.Tensor | None
    query_ends: list[int]
    kv_ends: list[int]


@dataclass
class DecodeWriteBatch:
    precision: str
    query_rows: torch.Tensor | None
    pages: torch.Tensor
    offsets: torch.Tensor


@dataclass
class FusedDecodePlan:
    descriptors: torch.Tensor
    request_order: list[int]
    reordered_rows: torch.Tensor | None
    query_ends: list[int]
    kv_ends: list[int]
    precisions: tuple[str, ...]
    writes: list[DecodeWriteBatch]
    tile_size: int


@dataclass
class PagedQDQPlan:
    spans: list[tuple[int, int, str]]
    conversions: list[tuple[torch.Tensor, torch.Tensor, str]]
    row_formats: torch.Tensor | None = None


@dataclass
class NativeC8PrefillPlan:
    prefixed: bool = False
    decode_rows: torch.Tensor | None = None
    decode_block_table: torch.Tensor | None = None
    decode_seq_lens: list[int] = field(default_factory=list)
    prefill_rows: torch.Tensor | None = None
    prefill_block_table: torch.Tensor | None = None
    prefill_q_ends: list[int] = field(default_factory=list)
    prefill_kv_lens: list[int] = field(default_factory=list)
    prefill_identity_rows: bool = False
    prefill_identity_requests: bool = False
    decode_start: int = -1
    decode_contiguous: bool = False
    prefill_start: int = -1
    prefill_contiguous: bool = False


@dataclass
class BF16PagedPart:
    token_rows: torch.Tensor
    block_table: torch.Tensor
    query_ends: list[int]
    kv_lens: list[int]
    decode: bool
    effective_rows: list[int] = field(default_factory=list)


@dataclass
class BF16PagedPlan:
    write_rows: torch.Tensor
    write_slots_i32: torch.Tensor
    parts: list[BF16PagedPart] = field(default_factory=list)


@dataclass
class NativeC8Plan:
    query_rows: torch.Tensor
    query_ends: list[int]
    kv_ends: list[int]
    write_slots: torch.Tensor
    kernel_block_table: torch.Tensor | None
    seq_lens: list[int]
    decode: bool
    identity_rows: bool = False
    query_spans: list[tuple[int, int]] = field(default_factory=list)
    write_slots_i32: torch.Tensor | None = None
    paged_prefill: NativeC8PrefillPlan | None = None
    request_rows: tuple[int, ...] = ()
    request_ids: tuple[str, ...] = ()


@dataclass
class NativeC8Scales:
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    k_inv: torch.Tensor
    v_inv: torch.Tensor
    k_offset: torch.Tensor
    v_offset: torch.Tensor
    k_aq: torch.Tensor
    v_aq: torch.Tensor


class NativeC8LayoutError(RuntimeError):
    """Resident INT8 layout cannot be read safely until the request is recomputed."""


@dataclass
class NativeC8Layouts:
    """Worker-scoped resident layout for each active request.

    ``native`` means each layer's INT8 ND sidecar pages are authoritative;
    ``legacy`` means each layer's BF16-row cache is authoritative.  Requests in
    ``invalid`` had a failed conversion or partial forward and must not be read
    again until the scheduler recomputes them.
    """

    layouts: dict[str, str] = field(default_factory=dict)
    invalid: set[str] = field(default_factory=set)

    def layout(self, request_id: str) -> str | None:
        return self.layouts.get(request_id)

    def is_invalid(self, request_id: str) -> bool:
        return request_id in self.invalid

    def register_new(self, request_id: str) -> None:
        self.layouts.pop(request_id, None)
        self.invalid.discard(request_id)

    def clear(self, request_id: str) -> None:
        self.register_new(request_id)

    def commit(self, request_id: str, layout: str) -> None:
        self.layouts[request_id] = layout
        self.invalid.discard(request_id)

    def mark_invalid(self, request_id: str) -> None:
        self.layouts.pop(request_id, None)
        self.invalid.add(request_id)


@dataclass
class NativeC8StepState:
    """Per-step layout decisions frozen before the first attention layer."""

    master_enabled: bool
    split_enabled: bool
    block_size: int
    mixed_batch: bool
    decisions: dict[str, str]
    resident: dict[str, str | None]
    migrating: tuple[str, ...]
    pending: dict[str, str]
    native_ids: tuple[str, ...]
    legacy_ids: tuple[str, ...]
    native_rows: tuple[int, ...]
    legacy_rows: tuple[int, ...]
    decision_reasons: dict[str, str] = field(default_factory=dict)
    fallback_reasons: list[str] = field(default_factory=list)
    failed: bool = False


@dataclass
class MixedKVStep:
    request_ids: tuple[str, ...]
    formats: dict[str, tuple[str, bool]]
    decode_request_ids: tuple[str, ...] = ()
    plans: dict[tuple, list[FormatBatch]] = field(default_factory=dict)
    attention_layers: int = 0
    packed: PackedKVStep | None = None
    executed_formats: dict[str, int] | None = None
    converted_layers: int = 0
    optimize_decode: bool = False
    decode_plans: dict[tuple, DecodePlan] = field(default_factory=dict)
    fia_calls: int = 0
    fuse_decode_kv: bool = False
    fuse_decode_kv_write: bool = False
    fuse_decode_int8_wide: bool = False
    fused_decode_plans: dict[tuple, FusedDecodePlan | None] = field(default_factory=dict)
    fused_kv_layers: int = 0
    fused_kv_write_layers: int = 0
    fused_kv_int8_wide_layers: int = 0
    verify_fused_decode_kv: bool = False
    verified_fused_kv_layers: int = 0
    paged_qdq: bool = False
    paged_qdq_plans: dict[tuple[int, int], PagedQDQPlan] = field(default_factory=dict)
    paged_qdq_layers: int = 0
    fused_qdq_layers: int = 0
    graph_replayed: bool = False
    graph_fallback_reason: str | None = None
    graph_format: str = "bf16"
    native_c8_graph_layers: int = 0
    native_c8_plans: dict[tuple, "NativeC8Plan | None"] = field(default_factory=dict)
    native_c8_layers: int = 0
    native_c8_decode_layers: int = 0
    native_c8_history_gathers: int = 0
    native_c8_fast: bool = False
    layout_registry: NativeC8Layouts | None = None
    native_step_state: NativeC8StepState | None = None
    native_c8_convert_handled: set[str] = field(default_factory=set)
    expected_attention_layers: int = 0
    native_c8_migrated_layers: int = 0
    native_c8_migration_tokens: int = 0
    native_c8_migration_bytes: int = 0
    native_c8_direct_request_layers: int = 0
    native_c8_total_request_layers: int = 0
    native_c8_native_fia_calls: int = 0
    native_c8_legacy_fia_calls: int = 0
    native_c8_mixed_layers: int = 0
    paged_mixed_decode_layers: int = 0
    paged_mixed_decode_fia_calls: int = 0
    paged_mixed_decode_bf16_tokens: int = 0
    bf16_paged_plans: dict[tuple, "BF16PagedPlan | None"] = field(default_factory=dict)
    native_c8_fallback_reasons: dict[str, int] = field(default_factory=dict)
    native_c8_layer_events: list[dict] = field(default_factory=list)
    native_failed_request_ids: tuple[str, ...] = ()

    @cached_property
    def uses_quantized_kv(self) -> bool:
        return any(precision != "bf16" for precision, _ in self.formats.values())

    @property
    def native_c8_extra_fia_calls(self) -> int:
        return max(0, self.fia_calls - self.attention_layers)

    @property
    def native_c8_direct_coverage(self) -> float:
        total = self.native_c8_total_request_layers
        return self.native_c8_direct_request_layers / total if total else 0.0

    def commit_native_layouts(self) -> None:
        """Commit pending layout changes after every attention layer succeeded."""
        state = self.native_step_state
        if state is None:
            return
        if state.failed:
            raise NativeC8LayoutError("Cannot commit layouts after a failed mixed KV step.")
        if self.expected_attention_layers and self.attention_layers != self.expected_attention_layers:
            raise NativeC8LayoutError(
                "Cannot commit layouts before all attention layers complete: "
                f"executed {self.attention_layers} of {self.expected_attention_layers}."
            )
        if self.layout_registry is not None:
            for request_id, layout in state.pending.items():
                self.layout_registry.commit(request_id, layout)
        state.pending.clear()

    def fail_native_layouts(self) -> None:
        """Invalidate all requests touched by a failed forward so they recompute."""
        state = self.native_step_state
        affected = set(self.request_ids)
        if state is not None:
            state.failed = True
            affected.update(state.pending)
            state.pending.clear()
        if self.layout_registry is not None:
            for request_id in affected:
                self.layout_registry.mark_invalid(request_id)
        self.native_failed_request_ids = tuple(sorted(affected))


active_mixed_kv_step: ContextVar[MixedKVStep | None] = ContextVar("active_mixed_kv_step", default=None)


def _page_views(cache: torch.Tensor, precision: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Alias each BF16 token row as [quantized data | padding | FP32 scale]."""
    width = cache.shape[-1]
    if cache.dtype != torch.bfloat16 or width < 4 or width % 4:
        raise ValueError("Mixed KV requires BF16 cache rows and a head size aligned to four.")
    raw = cache.view(torch.uint8)
    values = raw[..., : width // (2 if precision == "int4" else 1)].view(torch.int8)
    scales = raw[..., width : width + 4].view(torch.float32)
    return values, scales


def _quantize(data: torch.Tensor, precision: str) -> tuple[torch.Tensor, torch.Tensor]:
    limit = 7 if precision == "int4" else 127
    data = data.float()
    # Match the fused kernel and Ascend scalar division's FP32 reciprocal multiply.
    scale = (data.abs().amax(dim=-1, keepdim=True) * (1.0 / limit)).clamp_min(torch.finfo(torch.float32).tiny)
    quantized = (data / scale).round().clamp(-limit, limit)
    if precision == "int4":
        values = quantized.int()
        quantized = (values[..., 0::2] & 15) + values[..., 1::2] * 16
    return quantized.to(torch.int8), scale


def _dequantize(values: torch.Tensor, scales: torch.Tensor, precision: str) -> torch.Tensor:
    if precision == "int4":
        packed = values.int()
        low = packed & 15
        low = torch.where(low > 7, low - 16, low)
        values = torch.stack((low, packed >> 4), dim=-1).flatten(-2)
    return (values.float() * scales).to(torch.bfloat16)


def write_quantized(cache, pages, offsets, data, precision):
    values, scales = _page_views(cache, precision)
    quantized, scale = _quantize(data, precision)
    values[pages, offsets] = quantized
    scales[pages, offsets] = scale


def read_quantized(cache, pages, offsets, precision):
    values, scales = _page_views(cache, precision)
    return _dequantize(values[pages, offsets], scales[pages, offsets], precision)


def _read_quantized_row(cache, pages, offsets, precision):
    width = cache.shape[-1]
    quantized_width = width // (2 if precision == "int4" else 1)
    rows = cache.view(torch.uint8)[..., : width + 4][pages, offsets]
    values = rows[..., :quantized_width].view(torch.int8)
    scales = rows[..., width:].view(torch.float32)
    return _dequantize(values, scales, precision)


def _indices(values: list[int] | list[tuple[int, ...]], like: torch.Tensor) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.long, device="cpu").to(like.device, non_blocking=True)


def prepare_packed_kv_step(addresses: torch.Tensor, metadata, kernel_block_size: int | None = None) -> PackedKVStep:
    if metadata.page_updates:
        logical_ids = _indices(list(metadata.page_updates), addresses)
        width = addresses.shape[1]
        placements = _indices(
            [units + (-1,) * (width - len(units)) for units in metadata.page_updates.values()], addresses
        )
        addresses.index_copy_(0, logical_ids, placements)
    conversions = None
    if metadata.downshifts:
        units, lengths = zip(*metadata.downshifts, strict=True)
        total = sum(lengths)
        runs = _indices(list(lengths), addresses)
        source = torch.repeat_interleave(_indices(list(units), addresses), runs, dim=0, output_size=total)
        starts = _indices([0, *accumulate(lengths[:-1])], addresses)
        offsets = torch.arange(total, device=addresses.device) - torch.repeat_interleave(
            starts, runs, output_size=total
        )
        conversions = (source, offsets)
    return PackedKVStep(addresses, conversions, metadata.used_units, metadata.used_pages, kernel_block_size)


def _packed_views(cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return cache[..., :-4], cache[..., -4:].view(torch.float32)


def _read_packed_bytes(payload, units, offsets):
    chunks = [payload[unit, offsets] for unit in units.unbind(-1)]
    return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-1)


def _write_packed_bytes(payload, units, offsets, data):
    chunks = data.split(payload.shape[-1], dim=-1)
    for unit, chunk in zip(units.unbind(-1), chunks, strict=True):
        payload[..., : chunk.shape[-1]][unit, offsets] = chunk.contiguous()


def read_packed_bf16(cache, units, offsets):
    return _read_packed_bytes(cache[..., :-4], units, offsets).view(torch.bfloat16)


def write_packed_bf16(cache, units, offsets, data):
    _write_packed_bytes(cache[..., :-4], units, offsets, data.contiguous().view(torch.uint8))


def read_packed_quantized(cache, units, offsets, precision, head_size, *, compact=False):
    width = head_size // (2 if precision == "int4" else 1)
    if compact:
        first = cache[units[:, 0], offsets]
        scales = first[..., -4:].view(torch.float32)
        payload = first[..., :-4]
        if units.shape[1] > 1:
            tail = _read_packed_bytes(cache[..., :-4], units[:, 1:], offsets)
            payload = torch.cat((payload, tail), dim=-1)
        packed = payload[..., :width].view(torch.int8)
    else:
        values, scales = _packed_views(cache)
        packed = _read_packed_bytes(values[..., :width], units, offsets).view(torch.int8)
        scales = scales[units[:, 0], offsets]
    return _dequantize(packed, scales, precision)


def write_packed_quantized(cache, units, offsets, data, precision):
    values, scales = _packed_views(cache)
    quantized, scale = _quantize(data, precision)
    _write_packed_bytes(values, units, offsets, quantized.view(torch.uint8))
    scales[units[:, 0], offsets] = scale


def _read_write_packed(key, value, caches, plan: FormatBatch, *, compact=False):
    kv = []
    for cache, data in zip(caches, (key, value), strict=True):
        if plan.precision == "bf16":
            write_packed_bf16(cache, plan.write_pages, plan.write_offsets, data)
            kv.append(read_packed_bf16(cache, plan.read_pages, plan.read_offsets))
        else:
            write_packed_quantized(cache, plan.write_pages, plan.write_offsets, data, plan.precision)
            kv.append(
                read_packed_quantized(
                    cache, plan.read_pages, plan.read_offsets, plan.precision, data.shape[-1], compact=compact
                )
            )
    return kv


def _make_plan(
    step: MixedKVStep,
    metadata,
    block_size: int,
    request_rows: tuple[int, ...] | None = None,
) -> list[FormatBatch]:
    query_ends = metadata.actual_seq_lengths_q
    seq_lens = metadata.seq_lens_list
    if len(query_ends) != len(step.request_ids) or len(seq_lens) != len(step.request_ids):
        raise RuntimeError("Mixed KV requires one unpadded metadata row per request.")
    table = metadata.block_tables
    kernel_size = step.packed.kernel_block_size if step.packed is not None else None
    kernel_size = kernel_size or block_size
    kernel_blocks_per_page = block_size // kernel_size
    query_starts = [0, *query_ends[:-1]]
    selected_rows = range(len(step.request_ids)) if request_rows is None else request_rows
    plans = []
    for precision in STORAGE_PRECISIONS:
        selected_for_precision: list[int] = []
        query_rows: list[int] = []
        conversions: list[int] = []
        query_lens: list[int] = []
        kv_lens: list[int] = []
        kv_start = 0
        for row in selected_rows:
            request_id = step.request_ids[row]
            effective, convert = step.formats[request_id]
            if effective != precision:
                continue
            if request_id in step.native_c8_convert_handled:
                convert = False
            start, end, kv_len = query_starts[row], query_ends[row], seq_lens[row]
            query_len = end - start
            old_len = kv_len - query_len
            if query_len <= 0 or old_len < 0:
                raise RuntimeError("Mixed KV received inconsistent query and context lengths.")
            if convert:
                conversions.extend(range(kv_start, kv_start + old_len))
            query_rows.extend(range(start, end))
            selected_for_precision.append(row)
            query_lens.append(query_len)
            kv_lens.append(kv_len)
            kv_start += kv_len
        if not query_rows:
            continue

        kv_ends = list(accumulate(kv_lens))
        repeats = _indices(kv_lens, table)
        row_ids = torch.repeat_interleave(_indices(selected_for_precision, table), repeats, output_size=kv_start)
        starts = torch.repeat_interleave(_indices([0, *kv_ends[:-1]], table), repeats, output_size=kv_start)
        position_ids = torch.arange(kv_start, device=table.device) - starts
        pages = table[row_ids, position_ids // kernel_size].long()
        offsets = position_ids % kernel_size
        # The metadata table may use virtual kernel blocks. Slot mappings
        # and arena placements still address manager blocks.
        if kernel_blocks_per_page > 1:
            offsets = pages % kernel_blocks_per_page * kernel_size + offsets
            pages = pages // kernel_blocks_per_page
        rows = _indices(query_rows, table)
        slots = metadata.slot_mapping.index_select(0, rows).long()
        write_pages = slots // block_size
        if step.packed is not None:
            addresses = step.packed.addresses
            width = units_for_precision(precision, addresses.shape[1])
            pages = addresses.index_select(0, pages)[:, :width]
            write_pages = addresses.index_select(0, write_pages)[:, :width]
        plans.append(
            FormatBatch(
                precision,
                rows,
                pages,
                offsets,
                write_pages,
                slots % block_size,
                _indices(conversions, table),
                list(accumulate(query_lens)),
                kv_ends,
                query_rows == list(range(len(query_rows))),
            )
        )
    return plans


def _read_write_fixed(key, value, caches, plan: FormatBatch, *, compact=False):
    write_pages, write_offsets = plan.write_pages, plan.write_offsets
    key_cache, value_cache = caches
    if plan.precision == "bf16":
        key_cache[write_pages, write_offsets] = key
        value_cache[write_pages, write_offsets] = value
        keys = key_cache[plan.read_pages, plan.read_offsets]
        values = value_cache[plan.read_pages, plan.read_offsets]
    else:
        if plan.convert_rows.numel():
            old_pages = plan.read_pages.index_select(0, plan.convert_rows)
            old_offsets = plan.read_offsets.index_select(0, plan.convert_rows)
            for cache in caches:
                write_quantized(cache, old_pages, old_offsets, cache[old_pages, old_offsets], plan.precision)
        write_quantized(key_cache, write_pages, write_offsets, key, plan.precision)
        write_quantized(value_cache, write_pages, write_offsets, value, plan.precision)
        read = _read_quantized_row if compact else read_quantized
        keys = read(key_cache, plan.read_pages, plan.read_offsets, plan.precision)
        values = read(value_cache, plan.read_pages, plan.read_offsets, plan.precision)
    return keys, values


def _make_decode_plan(formats: list[FormatBatch]) -> DecodePlan:
    if len(formats) == 1 and formats[0].identity_rows:
        rows = None
    else:
        rows = torch.cat([plan.query_rows for plan in formats])
    kv_ends = []
    for plan in formats:
        start = kv_ends[-1] if kv_ends else 0
        kv_ends.extend(start + end for end in plan.kv_ends)
    return DecodePlan(rows, list(range(1, len(kv_ends) + 1)), kv_ends)


def _attention(impl, query, key, value, query_ends, kv_ends, mask):
    import torch_npu

    decode = query_ends[-1] == len(query_ends)
    result, _ = torch_npu.npu_fused_infer_attention_score(
        query=query,
        key=key,
        value=value,
        num_heads=impl.num_heads,
        num_key_value_heads=impl.num_kv_heads,
        input_layout="TND",
        block_size=128,
        scale=impl.scale,
        actual_seq_lengths=query_ends,
        actual_seq_lengths_kv=kv_ends,
        atten_mask=None if decode else mask,
        sparse_mode=0 if decode else 3,
    )
    return result.reshape_as(query)


def _run_decode(impl, query, key, value, caches, formats, decode, output, read_write):
    rows = decode.reordered_rows
    if rows is None:
        count = len(decode.query_ends)
        q = query[:count].contiguous()
        k, v = read_write(key[:count], value[:count], caches, formats[0], compact=True)
        output[:count].copy_(_attention(impl, q, k, v, decode.query_ends, decode.kv_ends, None))
        return

    q, k, v = (tensor.index_select(0, rows) for tensor in (query, key, value))
    keys = []
    values = []
    start = 0
    for plan in formats:
        end = start + len(plan.query_ends)
        k_part, v_part = read_write(k[start:end], v[start:end], caches, plan, compact=True)
        keys.append(k_part)
        values.append(v_part)
        start = end
    result = _attention(impl, q, torch.cat(keys), torch.cat(values), decode.query_ends, decode.kv_ends, None)
    output.index_copy_(0, rows, result)


def _fused_decode_layout(key, value, caches, metadata):
    from vllm.triton_utils import HAS_TRITON

    table, slots = metadata.block_tables, metadata.slot_mapping
    cache, value_cache = caches
    return (
        HAS_TRITON
        and key.device.type == "npu"
        and key.dtype == value.dtype == cache.dtype == value_cache.dtype == torch.bfloat16
        and key.shape == value.shape
        and key.stride() == value.stride()
        and key.stride(-1) == 1
        and cache.shape == value_cache.shape
        and cache.stride() == value_cache.stride()
        and key.shape[1:] == cache.shape[2:]
        and key.shape[-1] in (64, 128, 256)
        and all(stride % 2 == 0 for stride in cache.stride()[:-1])
        and cache.storage_offset() % 2 == value_cache.storage_offset() % 2 == 0
        and table.ndim == 2
        and table.stride(1) == 1
        and slots.ndim == 1
        and slots.stride(0) == 1
    )


def _make_fused_decode_plan(step, metadata, block_size, tile_size) -> FusedDecodePlan | None:
    count = len(step.request_ids)
    query_ends = list(range(1, count + 1))
    lengths = metadata.seq_lens_list
    if (
        not count
        or block_size % tile_size
        or len(step.decode_request_ids) != count
        or metadata.actual_seq_lengths_q != query_ends
        or len(lengths) != count
        or metadata.block_tables.shape[0] < count
        or metadata.slot_mapping.numel() < count
    ):
        return None
    rows_by_precision: dict[str, list[int]] = {}
    for row, (request, length) in enumerate(zip(step.request_ids, lengths, strict=True)):
        precision, convert = step.formats[request]
        if convert or not 0 < length <= metadata.block_tables.shape[1] * block_size:
            return None
        rows_by_precision.setdefault(precision, []).append(row)

    # Preserve the FIA batch order of the grouped reference. The gather
    # writes each request directly at its destination without a history cat.
    tiles = []
    kv_ends = []
    request_order = []
    slots = metadata.slot_mapping[:count]
    build_writes = not step.fuse_decode_kv_write or step.verify_fused_decode_kv
    writes = []
    precisions = []
    start = 0
    for code, precision in enumerate(STORAGE_PRECISIONS):
        if not (rows := rows_by_precision.get(precision)):
            continue
        precisions.append(precision)
        request_order.extend(rows)
        for row in rows:
            length = lengths[row]
            for pos in range(0, length, tile_size):
                valid = min(length - pos, tile_size)
                current = valid - 1 if pos + valid == length else -1
                tiles.append((row, pos, valid, start + pos, code, current))
            start += length
            kv_ends.append(start)
        if build_writes:
            query_rows = None if len(rows) == count else _indices(rows, slots)
            write_slots = (slots if query_rows is None else slots.index_select(0, query_rows)).long()
            writes.append(DecodeWriteBatch(precision, query_rows, write_slots // block_size, write_slots % block_size))
    # Tile and write indices are shared by all attention layers in the step.
    descriptors = torch.tensor(tiles, dtype=torch.int32, device="cpu").to(
        metadata.block_tables.device, non_blocking=True
    )
    row_order = None if request_order == list(range(count)) else _indices(request_order, slots)
    return FusedDecodePlan(
        descriptors, request_order, row_order, query_ends, kv_ends, tuple(precisions), writes, tile_size
    )


def _fused_decode_tile_size(step: MixedKVStep, block_size: int, head_size: int) -> int:
    if (
        step.fuse_decode_int8_wide
        and len(step.request_ids) >= 8
        and all(step.formats[request] == ("int8", False) for request in step.request_ids)
    ):
        # Bound the work per descriptor while grouping more rows for smaller heads.
        tile_size = min(64, 8192 // head_size)
        if block_size % tile_size == 0:
            return tile_size
    return READ_TILE


def _write_fused_decode(key, value, caches, plan):
    count = len(plan.query_ends)
    for batch in plan.writes:
        rows = batch.query_rows
        current = (
            (key[:count], value[:count]) if rows is None else (key.index_select(0, rows), value.index_select(0, rows))
        )
        if batch.precision == "bf16":
            for cache, data in zip(caches, current, strict=True):
                cache[batch.pages, batch.offsets] = data
        else:
            # Batch the arithmetic for K and V. Leave the actual cache stores
            # on the same typed PyTorch views used by the reference path.
            codes, scales = _quantize(torch.stack(current), batch.precision)
            for cache, data, scale in zip(caches, codes, scales, strict=True):
                payload, scale_page = _page_views(cache, batch.precision)
                payload[batch.pages, batch.offsets] = data
                scale_page[batch.pages, batch.offsets] = scale


def _verify_fused_gather(step, metadata, caches, outputs, block_size, plan):
    start = 0
    for row, end in zip(plan.request_order, plan.kv_ends, strict=True):
        precision = step.formats[step.request_ids[row]][0]
        length = end - start
        positions = torch.arange(length, device=metadata.block_tables.device)
        pages = metadata.block_tables[row, positions // block_size].long()
        offsets = positions % block_size
        for name, cache, output in zip(("K", "V"), caches, outputs, strict=True):
            if precision == "bf16":
                expected = cache[pages, offsets]
            else:
                expected = read_quantized(cache, pages, offsets, precision)
            actual = output[start:end].view(torch.int16)
            expected_bits = expected.view(torch.int16)
            if not torch.equal(actual, expected_bits):
                mismatches = actual != expected_bits
                retained = (mismatches & (output[start:end] == GATHER_OUTPUT_SENTINEL)).sum().item()
                raise RuntimeError(
                    f"Fused MixKV {name} differs from the reference before FIA "
                    f"(request row {row}, {precision}, {length} KV tokens, "
                    f"{retained} mismatched elements equal to the output sentinel)."
                )
        start = end


def _verify_fused_write(key, value, caches, plan):
    """Compare the cache write against the input, independently of the gather."""
    count = len(plan.query_ends)
    for batch in plan.writes:
        rows = batch.query_rows
        for name, data, cache in zip(("K", "V"), (key, value), caches, strict=True):
            data = data[:count] if rows is None else data.index_select(0, rows)
            pages, offsets = batch.pages, batch.offsets
            if batch.precision == "bf16":
                matches = torch.equal(cache[pages, offsets].view(torch.int16), data.view(torch.int16))
            else:
                payload, scale_page = _page_views(cache, batch.precision)
                codes, scales = _quantize(data, batch.precision)
                matches = torch.equal(payload[pages, offsets], codes) and torch.equal(
                    scale_page[pages, offsets].view(torch.int32), scales.view(torch.int32)
                )
            if not matches:
                raise RuntimeError(
                    f"Fused MixKV {name} write differs from the reference before FIA ({batch.precision})."
                )


def _record_attention(
    step,
    precisions,
    fia_calls,
    *,
    converted=False,
    fused=False,
    native_c8=False,
    native_c8_decode=False,
    count_layer=True,
):
    if (counts := step.executed_formats) is not None:
        for precision in precisions:
            counts[precision] = counts.get(precision, 0) + 1
        step.converted_layers += int(converted)
        step.fia_calls += fia_calls
        step.fused_kv_layers += int(fused)
        step.native_c8_layers += int(native_c8)
        step.native_c8_decode_layers += int(native_c8_decode)
    if count_layer:
        step.attention_layers += 1


def _make_paged_qdq_plan(step, metadata, block_size) -> PagedQDQPlan:
    ends = metadata.actual_seq_lengths_q
    if not ends or len(ends) != len(step.request_ids) or ends[-1] != metadata.num_actual_tokens:
        raise RuntimeError("Paged QDQ requires one unpadded query span per request.")
    spans = []
    conversions = []
    start = 0
    for request, end in zip(step.request_ids, ends, strict=True):
        if end <= start:
            raise RuntimeError("Paged QDQ received an empty query span.")
        spans.append((start, end, step.formats[request][0]))
        start = end
    if any(step.formats[request][1] for request in step.request_ids):
        for plan in _make_plan(step, metadata, block_size):
            if plan.convert_rows.numel():
                pages = plan.read_pages.index_select(0, plan.convert_rows)
                offsets = plan.read_offsets.index_select(0, plan.convert_rows)
                conversions.append((pages, offsets, plan.precision))
    return PagedQDQPlan(spans, conversions)


def _qdq(data: torch.Tensor, precision: str) -> torch.Tensor:
    return _dequantize(*_quantize(data, precision), precision)


def prepare_paged_qdq(impl, step, key, value, kv_cache, metadata):
    """Apply the requested quantization once, then let native attention own the pages."""
    if key is None or value is None or len(kv_cache) != 2 or not metadata.causal:
        raise ValueError("Paged QDQ requires causal attention with dedicated K and V.")
    caches = tuple(cache.transpose(1, 2) for cache in kv_cache) if impl.use_bnsd_kv_cache else kv_cache
    block_size = caches[0].shape[1]
    plan_key = (id(metadata), block_size)
    if plan_key not in step.paged_qdq_plans:
        step.paged_qdq_plans[plan_key] = _make_paged_qdq_plan(step, metadata, block_size)
    plan = step.paged_qdq_plans[plan_key]
    for pages, offsets, precision in plan.conversions:
        for cache in caches:
            cache[pages, offsets] = _qdq(cache[pages, offsets], precision)

    from vllm.triton_utils import HAS_TRITON

    fused = (
        HAS_TRITON
        and key.device.type == "npu"
        and key.dtype == value.dtype == torch.bfloat16
        and key.shape == value.shape
        and key.stride() == value.stride()
        and key.stride(-1) == 1
        and key.shape[-1] in (64, 128, 256)
        and key.shape[0] == metadata.num_actual_tokens
    )
    if fused:
        from vllm_ascend.ops.triton.mixed_kv_decode import quantize_dequantize_kv

        if plan.row_formats is None:
            codes = []
            for start, end, precision in plan.spans:
                codes.extend([STORAGE_PRECISIONS.index(precision)] * (end - start))
            plan.row_formats = torch.tensor(codes, dtype=torch.int32, device="cpu").to(key.device, non_blocking=True)
        key, value = quantize_dequantize_kv(key, value, plan.row_formats)
    else:
        key, value = key.clone(), value.clone()
        for start, end, precision in plan.spans:
            if precision != "bf16":
                key[start:end] = _qdq(key[start:end], precision)
                value[start:end] = _qdq(value[start:end], precision)
    if step.executed_formats is not None:
        precisions = dict.fromkeys(precision for _, _, precision in plan.spans)
        _record_attention(step, precisions, 0, converted=bool(plan.conversions))
        step.paged_qdq_layers += 1
        step.fused_qdq_layers += int(fused)
    else:
        step.attention_layers += 1
    return key, value


_NATIVE_C8_KERNEL_WARMED = False


def warmup_native_c8_kernel(kv_heads: int, head_size: int) -> None:
    """Compile the INT8 ND write kernel during model startup."""
    global _NATIVE_C8_KERNEL_WARMED
    if _NATIVE_C8_KERNEL_WARMED:
        return
    try:
        import torch_npu

        if not torch.npu.is_available():
            return
        from vllm_ascend.attention.paged_c8 import C8_KERNEL_BLOCK_SIZE

        device = torch.device("npu", torch.npu.current_device())
        shape = (1, kv_heads, head_size)
        key = torch.zeros(shape, dtype=torch.bfloat16, device=device)
        value = torch.zeros(shape, dtype=torch.bfloat16, device=device)
        pages = torch.zeros((1, C8_KERNEL_BLOCK_SIZE, kv_heads * head_size), dtype=torch.int8, device=device)
        value_pages = torch.zeros_like(pages)
        slots = torch.zeros((1,), dtype=torch.int64, device=device)
        scale = torch.ones((kv_heads, head_size), dtype=torch.bfloat16, device=device)
        offset = torch.zeros_like(scale)
        from vllm_ascend.ops.triton.c8_nd_write import _c8_nd_quant_scatter

        args = (
            key,
            value,
            scale,
            scale,
            offset,
            offset,
            pages,
            value_pages,
            slots,
            1,
            kv_heads,
            head_size,
            C8_KERNEL_BLOCK_SIZE,
            key.stride(0),
            key.stride(1),
            value.stride(0),
            value.stride(1),
            scale.stride(0),
            pages.stride(0),
            pages.stride(1),
        )
        kernel = _c8_nd_quant_scatter[(1,)](*args)
        kernel_key = (
            pages.device.index,
            kv_heads,
            head_size,
            C8_KERNEL_BLOCK_SIZE,
            key.stride(0),
            key.stride(1),
            value.stride(0),
            value.stride(1),
            scale.stride(0),
            pages.stride(0),
            pages.stride(1),
        )
        _NATIVE_C8_KERNEL_CACHE[kernel_key] = kernel
        torch.npu.synchronize()
        _NATIVE_C8_KERNEL_WARMED = True
    except Exception:
        return


def _native_c8_config(impl) -> dict:
    config = getattr(getattr(impl, "vllm_config", None), "additional_config", None) or {}
    return config.get("mixed_kv_cache_config") or {}


def _native_c8_config_enabled(impl) -> bool:
    return bool(_native_c8_config(impl).get("native_int8_decode", False))


def _native_c8_split_enabled(impl) -> bool:
    return bool(_native_c8_config(impl).get("split_mixed_layout", False))


def _paged_mixed_decode_enabled(impl) -> bool:
    return bool(_native_c8_config(impl).get("paged_mixed_decode", False))


def _native_c8_calibration_file(impl) -> str | None:
    value = _native_c8_config(impl).get("native_int8_calibration_file")
    return str(value) if value else None


def _native_c8_capture_file(impl) -> str | None:
    value = _native_c8_config(impl).get("native_int8_capture_file")
    return str(value) if value else None


def _native_c8_model_path(impl) -> str | None:
    model_config = getattr(getattr(impl, "vllm_config", None), "model_config", None)
    model = getattr(model_config, "model", None)
    return str(model) if model else None


def _native_c8_layer_name(impl) -> str | None:
    return (
        getattr(impl, "_layer_name", None)
        or getattr(impl, "layer_name", None)
        or getattr(impl, "_native_c8_layer_name", None)
    )


def _model_snapshot_identity(impl) -> dict[str, str] | None:
    return model_snapshot_identity(_native_c8_model_path(impl))


_NATIVE_C8_CALIBRATION_REASONS = (
    "fixed_calibration_file_missing",
    "fixed_calibration_invalid",
    "fixed_calibration_snapshot_unknown",
    "fixed_calibration_snapshot_mismatch",
    "fixed_calibration_layer_missing",
    "fixed_calibration_shape_mismatch",
    "insufficient_hbm_budget",
)
_NATIVE_C8_REASON_CODES = {reason: index + 1 for index, reason in enumerate(_NATIVE_C8_CALIBRATION_REASONS)}
_NATIVE_C8_CODE_REASONS = {code: reason for reason, code in _NATIVE_C8_REASON_CODES.items()}


def _native_c8_tp_info(impl) -> tuple[int, int]:
    test_rank = getattr(impl, "_native_c8_test_tp_rank", None)
    test_size = getattr(impl, "_native_c8_test_tp_size", None)
    if test_rank is not None and test_size is not None:
        return int(test_rank), int(test_size)
    try:
        from vllm.distributed.parallel_state import get_tp_group

        group = get_tp_group()
        return int(group.rank_in_group), int(group.world_size)
    except Exception:
        pass
    try:
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

        return int(get_tensor_model_parallel_rank()), int(get_tensor_model_parallel_world_size())
    except Exception:
        return 0, 1


def _native_c8_global_kv_heads(impl) -> int:
    model_config = getattr(getattr(impl, "vllm_config", None), "model_config", None)
    getter = getattr(model_config, "get_total_num_kv_heads", None)
    if callable(getter):
        try:
            total = int(getter())
            if total > 0:
                return total
        except Exception:
            pass
    return int(getattr(impl, "num_kv_heads", 0))


def _native_c8_local_fixed_scales(impl, entry: dict | None) -> tuple[torch.Tensor, torch.Tensor] | None:
    global_heads = _native_c8_global_kv_heads(impl)
    local_heads = int(getattr(impl, "num_kv_heads", 0))
    head_size = int(getattr(impl, "head_size", 0))
    tp_rank, tp_size = _native_c8_tp_info(impl)
    sharded = shard_layer_entry(entry, global_heads, local_heads, head_size, tp_rank, tp_size)
    if sharded is None:
        return None
    k_values, v_values = sharded
    return (
        torch.tensor(k_values, dtype=torch.float32).reshape(local_heads, head_size),
        torch.tensor(v_values, dtype=torch.float32).reshape(local_heads, head_size),
    )


def _native_c8_gather_reason_codes(code: int, device, tp_size: int) -> list[int]:
    from vllm.distributed.parallel_state import get_tp_group

    group = get_tp_group()
    if int(group.world_size) <= 1:
        return [int(code)]
    tensor = torch.tensor([float(code)], dtype=torch.float32, device=device)
    gathered = group.all_gather(tensor, dim=0).detach().cpu().tolist()
    return [int(round(value)) for value in gathered[: int(group.world_size)]]


def _native_c8_consensus_reason(local_reason: str | None, device, tp_size: int) -> str | None:
    if tp_size <= 1:
        return local_reason
    code = _NATIVE_C8_REASON_CODES.get(local_reason or "", 0)
    try:
        codes = _native_c8_gather_reason_codes(code, device, tp_size)
    except Exception:
        return local_reason
    for rank_code in codes:
        if rank_code:
            return _NATIVE_C8_CODE_REASONS.get(rank_code, "fixed_calibration_invalid")
    return None


def _native_c8_read_fixed_calibration(impl) -> tuple[dict | None, str | None]:
    path_value = _native_c8_calibration_file(impl)
    if not path_value:
        return None, None
    return load_calibration_entry(
        path_value,
        _native_c8_model_path(impl),
        _native_c8_layer_name(impl),
        _native_c8_global_kv_heads(impl),
        getattr(impl, "head_size", 0),
    )


def flush_native_c8_calibration(vllm_config) -> str | None:
    """Persist frozen calibration scales collected during a capture run."""
    config = (getattr(vllm_config, "additional_config", None) or {}).get("mixed_kv_cache_config") or {}
    path_value = config.get("native_int8_capture_file")
    if not path_value:
        return None
    collector = get_calibration_collector()
    if not collector:
        return None
    model_config = getattr(vllm_config, "model_config", None)
    model_path = getattr(model_config, "model", None)
    return collector.flush(str(path_value), model_path)


def _native_c8_pages(impl, caches, block_size: int, kv_heads: int, head_size: int):
    """Return contiguous INT8 ND kernel pages dedicated to this attention layer.

    The runtime exposes strided BF16 kernel-page views, so a contiguous INT8
    ND page cannot safely alias every BF16 page.  Allocate one real INT8 ND
    page per runtime kernel page instead.  A logical 640-token manager block
    therefore owns five 128-token INT8 kernel pages, matching the kernel block
    table already produced by vLLM.
    """
    from vllm_ascend.attention.paged_c8 import C8_KERNEL_BLOCK_SIZE

    if block_size != C8_KERNEL_BLOCK_SIZE or caches[0].ndim != 4:
        return None
    num_pages = caches[0].shape[0]
    shape = (num_pages, block_size, kv_heads * head_size)
    pages = getattr(impl, "_native_c8_pages_cache", None)
    if pages is None or pages[0].shape != shape or pages[0].device != caches[0].device:
        pages = tuple(
            torch.empty(shape, dtype=torch.int8, device=caches[0].device) for _ in range(2)
        )
        impl._native_c8_pages_cache = pages
    return pages, C8_KERNEL_BLOCK_SIZE


def _native_c8_budget_decision(required_bytes: int, free_bytes: int, reserve_bytes: int) -> bool:
    return int(required_bytes) + int(reserve_bytes) <= int(free_bytes)


def prewarm_native_c8_layers(
    layers,
    max_num_reqs: int = 1,
    max_num_tokens: int = 2048,
    reserve_bytes: int = 2 * 1024 * 1024 * 1024,
) -> dict | None:
    """Allocate sidecar INT8 pages and warm one-time native path kernels."""
    warmed_calibration = False
    warmed_decode = False
    warmed_prefill = False
    mixed_impls: dict[str, object] = {}
    for name, layer in layers.items():
        impl = getattr(layer, "impl", None)
        if impl is None or not getattr(impl, "mixed_kv_enabled", False):
            continue
        if not _native_c8_config_enabled(impl):
            continue
        impl._native_c8_layer_name = getattr(layer, "layer_name", None) or name
        mixed_impls[str(impl._native_c8_layer_name)] = impl
    budget_info: dict | None = None
    if mixed_impls:
        first = next(iter(mixed_impls.values()))
        device = None
        for layer in layers.values():
            kv_cache = getattr(layer, "kv_cache", None)
            if isinstance(kv_cache, (tuple, list)) and len(kv_cache) == 2 and torch.is_tensor(kv_cache[0]):
                device = kv_cache[0].device
                break
        if device is None and torch.npu.is_available():
            device = torch.device("npu", torch.npu.current_device())
        required_bytes = 0
        counted_layers = 0
        for impl in mixed_impls.values():
            if getattr(impl, "_native_c8_pages_cache", None) is not None:
                continue
            layer_kv = None
            for layer in layers.values():
                if getattr(layer, "impl", None) is impl:
                    layer_kv = getattr(layer, "kv_cache", None)
                    break
            if not (isinstance(layer_kv, (tuple, list)) and len(layer_kv) == 2 and torch.is_tensor(layer_kv[0])):
                continue
            caches = tuple(layer_kv)
            if caches[0].ndim != 4 or caches[0].dtype != torch.bfloat16:
                continue
            required_bytes += (
                2
                * int(caches[0].shape[0])
                * int(caches[0].shape[1])
                * int(impl.num_kv_heads)
                * int(impl.head_size)
            )
            counted_layers += 1
        if counted_layers and device is not None and getattr(device, "type", "") == "npu":
            mem_get_info = getattr(torch.npu, "mem_get_info", None)
            if mem_get_info is not None:
                try:
                    device_index = device.index if device.index is not None else torch.npu.current_device()
                    free_bytes, total_bytes = mem_get_info(device_index)
                except Exception:
                    free_bytes = total_bytes = None
                if free_bytes is not None:
                    local_budget_reason = (
                        None
                        if _native_c8_budget_decision(required_bytes, free_bytes, reserve_bytes)
                        else "insufficient_hbm_budget"
                    )
                    _, tp_size = _native_c8_tp_info(first)
                    budget_reason = _native_c8_consensus_reason(local_budget_reason, device, tp_size)
                    budget_info = {
                        "layers": counted_layers,
                        "required_bytes": int(required_bytes),
                        "reserve_bytes": int(reserve_bytes),
                        "free_bytes": int(free_bytes),
                        "total_bytes": int(total_bytes),
                        "decision": "disabled" if budget_reason else "ok",
                        "reason": budget_reason,
                    }
                    logger.info("Native INT8 sidecar HBM budget: %s", budget_info)
                    for impl in mixed_impls.values():
                        impl._native_c8_budget_info = budget_info
                    if budget_reason is not None:
                        for impl in mixed_impls.values():
                            impl._native_c8_calibration_unavailable_reason = budget_reason
                            impl._native_c8_fixed_scales_cpu = None
                            impl._native_c8_graph_ready = False
                        logger.warning(
                            "Native INT8 sidecar disabled before allocation: %s (required=%d reserve=%d free=%d)",
                            budget_reason,
                            required_bytes,
                            reserve_bytes,
                            free_bytes,
                        )
                        return budget_info
        calibration_path = _native_c8_calibration_file(first)
        if calibration_path:
            local_reason: str | None = None
            local_scales: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            document, local_reason = load_calibration_document(calibration_path)
            if document is not None:
                local_reason = validate_calibration_document(
                    document,
                    _native_c8_model_path(first),
                    {name: (_native_c8_global_kv_heads(impl), impl.head_size) for name, impl in mixed_impls.items()},
                )
            if local_reason is None and document is not None:
                entries = document.get("layers") or {}
                for name, impl in mixed_impls.items():
                    scales = _native_c8_local_fixed_scales(impl, entries.get(name))
                    if scales is None:
                        local_reason = "fixed_calibration_shape_mismatch"
                        break
                    local_scales[name] = scales
            simulated_rank = os.getenv("VLLM_ASCEND_TEST_MISSING_CALIBRATION_TP_RANK")
            if simulated_rank is not None:
                tp_rank, _ = _native_c8_tp_info(first)
                if tp_rank == int(simulated_rank):
                    local_reason = "fixed_calibration_file_missing"
            device = None
            for layer in layers.values():
                kv_cache = getattr(layer, "kv_cache", None)
                if isinstance(kv_cache, (tuple, list)) and len(kv_cache) == 2 and torch.is_tensor(kv_cache[0]):
                    device = kv_cache[0].device
                    break
            if device is None and torch.npu.is_available():
                device = torch.device("npu", torch.npu.current_device())
            _, tp_size = _native_c8_tp_info(first)
            reason = _native_c8_consensus_reason(local_reason, device, tp_size)
            if reason is not None:
                for impl in mixed_impls.values():
                    impl._native_c8_calibration_unavailable_reason = reason
                    impl._native_c8_fixed_scales_cpu = None
            else:
                for name, impl in mixed_impls.items():
                    if hasattr(impl, "_native_c8_calibration_unavailable_reason"):
                        delattr(impl, "_native_c8_calibration_unavailable_reason")
                    impl._native_c8_fixed_scales_cpu = local_scales.get(name)
    for layer in layers.values():
        impl = getattr(layer, "impl", None)
        if impl is None or not getattr(impl, "mixed_kv_enabled", False):
            continue
        if not _native_c8_config_enabled(impl):
            continue
        kv_cache = getattr(layer, "kv_cache", None)
        if not isinstance(kv_cache, (tuple, list)) or len(kv_cache) != 2:
            continue
        caches = tuple(kv_cache)
        if any(cache.ndim != 4 or cache.dtype != torch.bfloat16 for cache in caches):
            continue
        block_size = caches[0].shape[1]
        info = _native_c8_pages(impl, caches, block_size, impl.num_kv_heads, impl.head_size)
        if info is None:
            continue
        pages, kernel_block_size = info
        device = caches[0].device
        impl._native_c8_kernel_block_size = kernel_block_size
        calibration_path = _native_c8_calibration_file(impl)
        fixed_available = (
            calibration_path is not None and getattr(impl, "_native_c8_fixed_scales_cpu", None) is not None
        )
        if fixed_available and getattr(impl, "_native_c8_calibration_unavailable_reason", None) is None:
            if getattr(impl, "_native_c8_scales", None) is None:
                try:
                    dummy = torch.empty(
                        (0, impl.num_kv_heads, impl.head_size), dtype=torch.bfloat16, device=device
                    )
                    _native_c8_scales(impl, dummy, dummy)
                except Exception:
                    impl._native_c8_calibration_unavailable_reason = "fixed_calibration_invalid"
        impl._native_c8_graph_ready = bool(
            fixed_available
            and getattr(impl, "_native_c8_scales", None) is not None
            and getattr(impl, "_native_c8_calibration_unavailable_reason", None) is None
            and getattr(impl, "_native_c8_pages_cache", None) is not None
        )
        if not warmed_calibration:
            try:
                dummy = torch.zeros(
                    (1, impl.num_kv_heads, impl.head_size), dtype=torch.bfloat16, device=device
                )
                _ = (dummy.float().abs().amax(dim=0, keepdim=True) * (1.25 / 127.0)).clamp_min(
                    torch.finfo(torch.float32).tiny
                )
                torch.npu.synchronize()
                warmed_calibration = True
            except Exception:
                pass
        if not warmed_decode:
            try:
                from vllm_ascend.attention.paged_c8 import decode_paged_c8

                max_batch = max(1, min(int(max_num_reqs), 16))
                page_count = pages[0].shape[0]
                for batch in sorted({1, max_batch}):
                    query = torch.zeros(
                        (batch, impl.num_heads, impl.head_size), dtype=torch.bfloat16, device=device
                    )
                    if page_count >= 2:
                        table = torch.tensor([[0, 1]], dtype=torch.int32, device=device).repeat(batch, 1)
                        seq_lens = [253] * batch
                    else:
                        table = torch.zeros((batch, 1), dtype=torch.int32, device=device)
                        seq_lens = [1] * batch
                    scale = torch.ones(
                        (1, impl.num_kv_heads, 1, impl.head_size), dtype=torch.bfloat16, device=device
                    )
                    decode_paged_c8(
                        query,
                        pages[0],
                        pages[1],
                        scale,
                        scale,
                        table,
                        seq_lens,
                        num_heads=impl.num_heads,
                        num_kv_heads=impl.num_kv_heads,
                        block_size=kernel_block_size,
                        softmax_scale=impl.scale,
                    )
                torch.npu.synchronize()
                warmed_decode = True
            except Exception:
                pass
        if not warmed_prefill:
            try:
                import torch_npu
                from vllm_ascend.attention.attention_mask import AttentionMaskBuilder

                tokens = max(1, min(int(max_num_tokens), 2048))
                query = torch.zeros(
                    (tokens, impl.num_heads, impl.head_size), dtype=torch.bfloat16, device=device
                )
                key = torch.zeros(
                    (tokens, impl.num_kv_heads, impl.head_size), dtype=torch.bfloat16, device=device
                )
                value = torch.zeros_like(key)
                mask = AttentionMaskBuilder(device).get_splitfuse_attn_mask()
                torch_npu.npu_fused_infer_attention_score(
                    query=query,
                    key=key,
                    value=value,
                    num_heads=impl.num_heads,
                    num_key_value_heads=impl.num_kv_heads,
                    input_layout="TND",
                    scale=impl.scale,
                    actual_seq_lengths=[tokens],
                    actual_seq_lengths_kv=[tokens],
                    atten_mask=mask,
                    sparse_mode=3,
                )
                views = _bf16_paged_views(caches, block_size, impl.num_kv_heads, impl.head_size)
                if views is not None:
                    warm_reqs = max(1, min(int(max_num_reqs), 8))
                    seq_len = min(253, max(1, tokens // warm_reqs))
                    warm_query = torch.zeros(
                        (warm_reqs * seq_len, impl.num_heads, impl.head_size),
                        dtype=torch.bfloat16,
                        device=device,
                    )
                    warm_table = torch.zeros(
                        (warm_reqs, (seq_len + kernel_block_size - 1) // kernel_block_size),
                        dtype=torch.int32,
                        device=device,
                    )
                    _paged_bf16_attention(
                        impl,
                        warm_query,
                        views[0],
                        views[1],
                        warm_table,
                        list(accumulate([seq_len] * warm_reqs)),
                        [seq_len] * warm_reqs,
                        mask,
                        kernel_block_size,
                    )
                warm_tokens = min(16, max_num_reqs)
                warm_key = torch.zeros(
                    (warm_tokens, impl.num_kv_heads, impl.head_size), dtype=torch.bfloat16, device=device
                )
                torch_npu.npu_scatter_pa_kv_cache(
                    key=warm_key,
                    value=warm_key,
                    key_cache=caches[0],
                    value_cache=caches[1],
                    slot_mapping=torch.arange(warm_tokens, dtype=torch.int32, device=device),
                    cache_mode="Norm",
                )
                torch.npu.synchronize()
                warmed_prefill = True
            except Exception:
                pass


def native_c8_graph_availability(layers) -> tuple[bool, str | None, int]:
    """Return whether every native INT8 attention layer can capture replay graphs."""
    ready = 0
    reasons: list[str] = []
    for layer in layers.values():
        impl = getattr(layer, "impl", None)
        if impl is None or not getattr(impl, "mixed_kv_enabled", False):
            continue
        if not _native_c8_config_enabled(impl):
            continue
        if not _native_c8_calibration_file(impl):
            reasons.append("native_c8_graph_fixed_calibration_required")
            continue
        unavailable = getattr(impl, "_native_c8_calibration_unavailable_reason", None)
        if unavailable:
            reasons.append(str(unavailable))
            continue
        if (
            not getattr(impl, "_native_c8_graph_ready", False)
            or getattr(impl, "_native_c8_pages_cache", None) is None
            or getattr(impl, "_native_c8_scales", None) is None
        ):
            reasons.append("native_c8_graph_pages_or_scales_unavailable")
            continue
        ready += 1
    if reasons:
        return False, sorted(set(reasons))[0], ready
    if ready == 0:
        return False, "native_c8_graph_no_native_layers", 0
    return True, None, ready


def _native_c8_build_scales(k_scale: torch.Tensor, v_scale: torch.Tensor) -> NativeC8Scales:
    heads = k_scale.shape[-2]
    head_size = k_scale.shape[-1]
    device = k_scale.device

    def finish(scale):
        scale = scale.reshape(1, heads, head_size).contiguous()
        inv = scale.reciprocal().reshape(heads, head_size).contiguous()
        offset = torch.zeros((heads, head_size), dtype=torch.bfloat16, device=device)
        antiquant = scale.view(1, heads, 1, head_size).contiguous()
        return scale, inv, offset, antiquant

    k_s, k_inv, k_off, k_aq = finish(k_scale)
    v_s, v_inv, v_off, v_aq = finish(v_scale)
    return NativeC8Scales(k_s, v_s, k_inv, v_inv, k_off, v_off, k_aq, v_aq)


def _native_c8_scales(impl, key_rows: torch.Tensor, value_rows: torch.Tensor) -> NativeC8Scales | None:
    scales = getattr(impl, "_native_c8_scales", None)
    if scales is not None:
        # Resident pages keep the scales they were written with.
        return scales
    heads = impl.num_kv_heads
    head_size = impl.head_size
    if _native_c8_calibration_file(impl):
        unavailable = getattr(impl, "_native_c8_calibration_unavailable_reason", None)
        if unavailable:
            impl._native_c8_calibration_missing_reason = unavailable
            return None
        fixed_cpu = getattr(impl, "_native_c8_fixed_scales_cpu", None)
        if fixed_cpu is None:
            entry, reason = _native_c8_read_fixed_calibration(impl)
            if entry is None:
                impl._native_c8_calibration_missing_reason = reason
                return None
            fixed_cpu = _native_c8_local_fixed_scales(impl, entry)
            if fixed_cpu is None:
                impl._native_c8_calibration_missing_reason = "fixed_calibration_shape_mismatch"
                return None
            impl._native_c8_fixed_scales_cpu = fixed_cpu
        try:
            k_cpu, v_cpu = fixed_cpu
            k_scale = torch.as_tensor(
                k_cpu, dtype=torch.float32, device=key_rows.device
            ).reshape(1, heads, head_size)
            v_scale = torch.as_tensor(
                v_cpu, dtype=torch.float32, device=key_rows.device
            ).reshape(1, heads, head_size)
            if not (
                torch.isfinite(k_scale).all()
                and torch.isfinite(v_scale).all()
                and (k_scale > 0).all()
                and (v_scale > 0).all()
            ):
                raise ValueError("fixed calibration scales must be positive finite")
            scales = _native_c8_build_scales(k_scale.to(torch.bfloat16), v_scale.to(torch.bfloat16))
        except Exception:
            impl._native_c8_calibration_missing_reason = "fixed_calibration_invalid"
            return None
        impl._native_c8_scales = scales
        return scales
    if key_rows.ndim != 3 or tuple(key_rows.shape[1:]) != (heads, head_size):
        return None
    if value_rows.shape != key_rows.shape:
        return None

    def calibrate(data: torch.Tensor):
        amax = data.reshape(-1, heads, head_size).float().abs().amax(dim=0, keepdim=True)
        return (amax * (1.25 / 127.0)).clamp_min(torch.finfo(torch.float32).tiny).to(torch.bfloat16).contiguous()

    scales = _native_c8_build_scales(calibrate(key_rows), calibrate(value_rows))
    impl._native_c8_scales = scales
    return scales


def _native_c8_plan(
    step,
    metadata,
    block_size: int,
    kernel_block_size: int,
    request_rows: tuple[int, ...] | None = None,
) -> NativeC8Plan | None:
    """Build the native INT8 query, write and kernel-page plan for a sub-batch."""
    count = len(step.request_ids)
    query_ends_all = metadata.actual_seq_lengths_q
    seq_lens_all = metadata.seq_lens_list
    if len(query_ends_all) != count or len(seq_lens_all) != count or not count:
        return None
    query_starts_all = [0, *query_ends_all[:-1]]
    selected_rows = tuple(range(count)) if request_rows is None else tuple(request_rows)
    if not selected_rows:
        return None
    decode_ids = set(step.decode_request_ids)
    query_rows: list[int] = []
    query_lens: list[int] = []
    query_spans: list[tuple[int, int]] = []
    seq_lens: list[int] = []
    request_ids: list[str] = []
    for row in selected_rows:
        request_id = step.request_ids[row]
        precision, convert = step.formats[request_id]
        if precision != "int8" or convert:
            return None
        start, end = query_starts_all[row], query_ends_all[row]
        query_len = end - start
        kv_len = int(seq_lens_all[row])
        if query_len <= 0 or kv_len < query_len:
            return None
        query_rows.extend(range(start, end))
        query_lens.append(query_len)
        query_spans.append((start, end))
        seq_lens.append(kv_len)
        request_ids.append(request_id)
    if not query_rows:
        return None
    table = metadata.block_tables
    row_ids = _indices(query_rows, table)
    write_slots = metadata.slot_mapping.index_select(0, row_ids).long()
    decode = all(length == 1 for length in query_lens) and all(rid in decode_ids for rid in request_ids)
    kernel_table = None
    if decode:
        max_kernel = max((length + kernel_block_size - 1) // kernel_block_size for length in seq_lens)
        table_rows = _indices(list(selected_rows), table)
        kernel_table = table.index_select(0, table_rows)[:, :max_kernel].to(dtype=torch.int32).contiguous()
    return NativeC8Plan(
        row_ids,
        list(accumulate(query_lens)),
        list(accumulate(seq_lens)),
        write_slots,
        kernel_table,
        seq_lens,
        decode,
        query_rows == list(range(len(query_rows))),
        query_spans,
        None,
        None,
        selected_rows,
        tuple(request_ids),
    )


_NATIVE_C8_KERNEL_CACHE: dict[tuple, object] = {}
_NATIVE_C8_VECTOR_CORES: int | None = None


def _native_c8_write(impl, plan: NativeC8Plan, key_rows: torch.Tensor, value_rows: torch.Tensor, raw_caches, scales: NativeC8Scales):
    if plan.write_slots.numel() < key_rows.shape[0]:
        raise RuntimeError("Native C8 write needs one slot per current token.")
    if key_rows.device.type != "npu":
        from vllm_ascend.ops.triton.c8_nd_write import quantize_write_c8_nd_pages

        quantize_write_c8_nd_pages(
            key_rows,
            value_rows,
            raw_caches[0],
            raw_caches[1],
            plan.write_slots,
            scales.k_inv,
            scales.v_inv,
            scales.k_offset,
            scales.v_offset,
        )
        return
    global _NATIVE_C8_VECTOR_CORES
    if _NATIVE_C8_VECTOR_CORES is None:
        from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

        init_device_properties_triton()
        _NATIVE_C8_VECTOR_CORES = get_vectorcore_num()
    tasks = key_rows.shape[0]
    heads = scales.k_inv.shape[0]
    head_size = scales.k_inv.shape[1]
    k0, k1 = key_rows.stride(0), key_rows.stride(1)
    v0, v1 = value_rows.stride(0), value_rows.stride(1)
    inv0 = scales.k_inv.stride(0)
    p0, p1 = raw_caches[0].stride(0), raw_caches[0].stride(1)
    block_size = raw_caches[0].shape[1]
    device_index = raw_caches[0].device.index
    strides_key = (k0, k1, v0, v1, inv0, p0, p1)
    writer = getattr(impl, "_native_c8_writer", None)
    if (
        writer is None
        or writer[1] != heads
        or writer[2] != head_size
        or writer[3] != block_size
        or writer[4] != strides_key
        or writer[5] != device_index
    ):
        from triton.runtime import driver as triton_driver

        kernel_key = (device_index, heads, head_size, block_size, *strides_key)
        kernel = _NATIVE_C8_KERNEL_CACHE.get(kernel_key)
        if kernel is None:
            from vllm_ascend.ops.triton.c8_nd_write import _c8_nd_quant_scatter

            grid = min(_NATIVE_C8_VECTOR_CORES, max(tasks, 1))
            kernel = _c8_nd_quant_scatter[(grid,)](
                key_rows,
                value_rows,
                scales.k_inv,
                scales.v_inv,
                scales.k_offset,
                scales.v_offset,
                raw_caches[0],
                raw_caches[1],
                plan.write_slots,
                tasks,
                heads,
                head_size,
                block_size,
                k0,
                k1,
                v0,
                v1,
                inv0,
                p0,
                p1,
            )
            _NATIVE_C8_KERNEL_CACHE[kernel_key] = kernel
        writer = (kernel, heads, head_size, block_size, strides_key, device_index, triton_driver)
        impl._native_c8_writer = writer
    kernel = writer[0]
    triton_driver = writer[6]
    grid = min(_NATIVE_C8_VECTOR_CORES, max(tasks, 1))
    stream = triton_driver.active.get_current_stream(triton_driver.active.get_current_device())
    kernel.run(
        grid,
        1,
        1,
        stream,
        kernel.function,
        kernel.packed_metadata,
        None,
        None,
        None,
        key_rows,
        value_rows,
        scales.k_inv,
        scales.v_inv,
        scales.k_offset,
        scales.v_offset,
        raw_caches[0],
        raw_caches[1],
        plan.write_slots,
        tasks,
        heads,
        head_size,
        block_size,
        k0,
        k1,
        v0,
        v1,
        inv0,
        p0,
        p1,
    )

def _native_c8_graph_write(
    slots: torch.Tensor,
    key_rows: torch.Tensor,
    value_rows: torch.Tensor,
    pages,
    scales: NativeC8Scales,
) -> None:
    """Graph-capturable static-scale INT8 quantize and ND page scatter.

    Uses only fixed-shape PyTorch ops on persistent pages and a persistent
    slot-mapping pointer. Padding rows use PAD_SLOT_ID (-1) and are redirected
    to reserved null page 0, whose output is never consumed.
    """
    tokens = key_rows.shape[0]
    heads = int(scales.k_inv.shape[0])
    head_size = int(scales.k_inv.shape[1])
    width = heads * head_size
    key_scale = scales.k_inv.reshape(heads, head_size)
    key_offset = scales.k_offset.reshape(heads, head_size)
    value_scale = scales.v_inv.reshape(heads, head_size)
    value_offset = scales.v_offset.reshape(heads, head_size)
    key_q = torch.clamp(torch.round(key_rows.float() * key_scale + key_offset), -128.0, 127.0).to(torch.int8)
    value_q = torch.clamp(torch.round(value_rows.float() * value_scale + value_offset), -128.0, 127.0).to(torch.int8)
    safe_slots = slots.clamp_min(0).to(torch.int64)
    pages[0].reshape(-1, width).index_copy_(0, safe_slots, key_q.reshape(tokens, width))
    pages[1].reshape(-1, width).index_copy_(0, safe_slots, value_q.reshape(tokens, width))


@dataclass(frozen=True)
class NativeC8GraphParamProvider:
    """Resolve dynamic BNSD FIA operands from the current step metadata."""

    layer_name: str | None
    batch_size: int

    def resolve(self, attn_metadata) -> dict:
        meta = attn_metadata[self.layer_name]
        seq_lens = list(meta.seq_lens_list)
        if len(seq_lens) < self.batch_size:
            seq_lens = seq_lens + [1] * (self.batch_size - len(seq_lens))
        elif len(seq_lens) > self.batch_size:
            seq_lens = seq_lens[: self.batch_size]
        block_table = meta.block_tables
        if block_table is not None and block_table.shape[0] > self.batch_size:
            block_table = block_table[: self.batch_size]
        return {"actual_seq_lengths_kv": seq_lens, "block_table": block_table}


class MixedGraphParamProvider:
    """Resolve 4-row precision subset seq_lens from current step metadata."""

    def __init__(self, layer_name: str | None, precision: str, batch_size: int = 4):
        self.layer_name = layer_name
        self.precision = precision
        self.batch_size = batch_size

    def resolve(self, attn_metadata) -> dict:
        meta = attn_metadata[self.layer_name]
        seq_lens = list(meta.seq_lens_list)
        step = active_mixed_kv_step.get()
        rows: list[int] | None = None
        if step is not None:
            candidate = [
                index
                for index, request_id in enumerate(step.request_ids)
                if step.formats.get(request_id, ("bf16", False))[0] == self.precision
            ]
            if len(candidate) == self.batch_size:
                rows = candidate
        if rows is None:
            rows = list(range(self.batch_size))
        values = [int(seq_lens[row]) if row < len(seq_lens) else 1 for row in rows]
        return {"actual_seq_lengths_kv": values}


def make_mixed_graph_capture_step(metadata, batch_size: int = 8) -> MixedKVStep:
    if batch_size % 2:
        raise ValueError("Mixed graph capture requires an even batch size.")
    half = batch_size // 2
    request_ids = tuple(f"mixed-graph-capture-{index}" for index in range(batch_size))
    formats = {
        request_id: ("bf16" if index < half else "int8", False)
        for index, request_id in enumerate(request_ids)
    }
    return MixedKVStep(
        request_ids,
        formats,
        request_ids,
        optimize_decode=False,
        fuse_decode_kv=False,
        fuse_decode_kv_write=False,
        fuse_decode_int8_wide=False,
        verify_fused_decode_kv=False,
        paged_qdq=False,
        layout_registry=NativeC8Layouts(),
    )


def _bf16_graph_write(views, slots: torch.Tensor, key_rows: torch.Tensor, value_rows: torch.Tensor) -> None:
    width = int(key_rows.shape[1]) * int(key_rows.shape[2])
    tokens = int(key_rows.shape[0])
    safe_slots = slots.clamp_min(0).to(torch.int64)
    block_size = int(views[0].shape[1])
    pages = safe_slots // block_size
    offsets = safe_slots % block_size
    for view, data in ((views[0], key_rows), (views[1], value_rows)):
        view.index_put_(
            (pages, offsets),
            data.reshape(tokens, width).contiguous(),
            accumulate=False,
        )


_MIXED_GRAPH_PREPARED: ContextVar[dict | None] = ContextVar("mixed_graph_prepared", default=None)


def set_mixed_graph_prepared(prepared: dict):
    return _MIXED_GRAPH_PREPARED.set(prepared)


def reset_mixed_graph_prepared(token) -> None:
    _MIXED_GRAPH_PREPARED.reset(token)


def prepare_mixed_graph_state(layers, block_tables, kv_cache_config, attn_groups=None) -> dict:
    """Allocate persistent mixed-graph buffers outside ACL graph capture.

    Allocations and initializers created inside capture would otherwise become
    graph nodes that reset host-updated indices and tables on every replay.
    """
    manager_widths: dict[str, int] = {}
    tables = getattr(block_tables, "block_tables", ())
    for gi, group in enumerate(getattr(kv_cache_config, "kv_cache_groups", ())):
        if gi >= len(tables):
            continue
        width = int(tables[gi].gpu.shape[1])
        for name in getattr(group, "layer_names", ()):
            manager_widths[str(name)] = width
    width_by_layer: dict[str, int] = {}
    for groups in attn_groups or ():
        for group in groups:
            table = getattr(group, "kernel_block_table", None)
            layer_names = [str(name) for name in getattr(group, "layer_names", ())]
            if table is not None:
                width = int(table.shape[-1])
            else:
                manager_width = next((manager_widths[n] for n in layer_names if n in manager_widths), 0)
                kernel_block_size = getattr(group, "kernel_block_size", None)
                spec = getattr(group, "kv_cache_spec", None)
                spec_block_size = int(getattr(spec, "block_size", 0) or 0)
                if kernel_block_size and spec_block_size:
                    width = manager_width * (spec_block_size // int(kernel_block_size))
                else:
                    width = manager_width
            if width <= 0:
                continue
            for name in layer_names:
                width_by_layer[name] = int(width)
    default_width = max(width_by_layer.values(), default=0)
    if default_width <= 0:
        default_width = max(manager_widths.values(), default=0)
    states: dict[str, dict] = {}
    device = None
    for name, layer in layers.items():
        impl = getattr(layer, "impl", None)
        if impl is None or not getattr(impl, "mixed_kv_enabled", False):
            continue
        kv_cache = getattr(layer, "kv_cache", None)
        if not (
            isinstance(kv_cache, (tuple, list))
            and len(kv_cache) == 2
            and torch.is_tensor(kv_cache[0])
            and kv_cache[0].ndim == 4
            and kv_cache[0].dtype == torch.bfloat16
        ):
            continue
        device = kv_cache[0].device
        layer_name = str(getattr(impl, "_layer_name", None) or getattr(layer, "layer_name", None) or name)
        width = width_by_layer.get(str(name), width_by_layer.get(layer_name, default_width))
        if width <= 0:
            raise RuntimeError("Mixed graph capture requires block-table width.")
        states[layer_name] = {
            "bf_slots": torch.zeros(4, dtype=torch.int32, device=device),
            "i8_slots": torch.zeros(4, dtype=torch.int32, device=device),
            "bf_table": torch.zeros((4, width), dtype=torch.int32, device=device),
            "i8_table": torch.zeros((4, width), dtype=torch.int32, device=device),
            "bf_lse": torch.empty(1, dtype=torch.bfloat16, device=device),
            "i8_lse": torch.empty(1, dtype=torch.bfloat16, device=device),
            "bf_out": torch.empty((4, int(impl.num_heads), int(impl.head_size)), dtype=torch.bfloat16, device=device),
            "i8_out": torch.empty((4, int(impl.num_heads), int(impl.head_size)), dtype=torch.bfloat16, device=device),
        }
    if device is None or not states:
        raise RuntimeError("Mixed graph capture found no mixed attention layers.")
    buffers = {
        "bf_rows": torch.tensor([0, 1, 2, 3], dtype=torch.long, device=device),
        "i8_rows": torch.tensor([4, 5, 6, 7], dtype=torch.long, device=device),
    }
    return {"buffers": buffers, "layers": states}


def _mixed_graph_layer_state(graph, impl, metadata, query, pages, kernel_block_size: int, views):
    layer_name = str(getattr(impl, "_layer_name", None) or getattr(impl, "layer_name", None))
    prepared = _MIXED_GRAPH_PREPARED.get()
    if prepared is None:
        raise RuntimeError("Mixed graph capture requires preallocated persistent buffers.")
    buffers = prepared["buffers"]
    graph.mixed_graph_buffers = buffers
    graph.mixed_graph_layers = prepared["layers"]
    state = graph.mixed_graph_layers.get(layer_name)
    if state is None:
        raise RuntimeError(f"Mixed graph state missing for layer {layer_name!r}.")
    table = metadata.block_tables
    if table is None or state["bf_table"].shape[1] != int(table.shape[1]):
        raise RuntimeError("Mixed graph block-table width mismatch during capture.")
    return layer_name, buffers, state


def forward_mixed_graph_capture(impl, query, key, value, kv_cache, metadata, output):
    """Capture one 4 BF16 + 4 INT8 decode layer into an ACL graph."""
    if key is None or value is None:
        raise RuntimeError("Mixed graph decode requires current K/V rows.")
    caches = tuple(kv_cache)
    if len(caches) != 2 or any(cache.ndim != 4 or cache.stride(-1) != 1 for cache in caches):
        raise RuntimeError("Mixed graph decode requires four-dimensional ND caches.")
    block_size = caches[0].shape[1]
    if tuple(query.shape[:1]) != (8,) or key.shape[0] < 8 or value.shape[0] < 8:
        raise RuntimeError("Mixed graph decode capture requires exactly 8 single-token rows.")
    pages, kernel_block_size = _native_c8_layer_pages(impl, caches, block_size)
    if pages is None or kernel_block_size != 128:
        raise RuntimeError("Mixed graph decode requires 128-token native INT8 pages.")
    views = _get_bf16_paged_views(impl, caches, block_size)
    if views is None:
        raise RuntimeError("Mixed graph decode requires paged BF16 cache views.")
    scales = getattr(impl, "_native_c8_scales", None)
    if scales is None:
        raise RuntimeError("Mixed graph decode requires prepared fixed calibration scales.")
    graph = get_active_graph()
    if graph is None:
        raise RuntimeError("Mixed graph capture requires an active UpdatableGraph.")
    layer_name, buffers, state = _mixed_graph_layer_state(
        graph, impl, metadata, query, pages, kernel_block_size, views
    )
    if not hasattr(graph, "mixed_graph_capture_info"):
        graph.mixed_graph_capture_info = {
            "format": "mixed",
            "layers": set(),
            "bf16_tasks": 0,
            "int8_tasks": 0,
            "write_calls": 0,
        }
    import torch_npu

    bf_rows, i8_rows = buffers["bf_rows"], buffers["i8_rows"]
    # BF16 subset: direct paged write + TND paged FIA.
    q_bf = query.index_select(0, bf_rows)
    k_bf = key.index_select(0, bf_rows)
    v_bf = value.index_select(0, bf_rows)
    _bf16_graph_write(views, state["bf_slots"], k_bf, v_bf)
    out_bf = state["bf_out"]
    bf_seq_lens = [int(metadata.seq_lens_list[row]) for row in range(4)]
    bf_kwargs = {
        "query": q_bf,
        "key": views[0],
        "value": views[1],
        "num_heads": impl.num_heads,
        "num_key_value_heads": impl.num_kv_heads,
        "input_layout": "TND",
        "block_size": kernel_block_size,
        "scale": impl.scale,
        "actual_seq_lengths": [1, 2, 3, 4],
        "actual_seq_lengths_kv": bf_seq_lens,
        "block_table": state["bf_table"],
        "atten_mask": None,
        "sparse_mode": 0,
        "out": [out_bf, state["bf_lse"]],
    }
    register_task(
        torch_npu.npu_fused_infer_attention_score.out,
        bf_kwargs,
        MixedGraphParamProvider(layer_name, "bf16", 4),
    )
    # INT8 subset: native graph write + BNSD antiquant FIA.
    q_i8 = query.index_select(0, i8_rows)
    k_i8 = key.index_select(0, i8_rows)
    v_i8 = value.index_select(0, i8_rows)
    _native_c8_graph_write(state["i8_slots"], k_i8, v_i8, pages, scales)
    out_i8 = state["i8_out"]
    i8_seq_lens = [int(metadata.seq_lens_list[row]) for row in range(4, 8)]
    i8_kwargs = {
        "query": q_i8.unsqueeze(2),
        "key": pages[0],
        "value": pages[1],
        "key_antiquant_scale": scales.k_aq,
        "value_antiquant_scale": scales.v_aq,
        "block_table": state["i8_table"],
        "actual_seq_lengths_kv": i8_seq_lens,
        "num_heads": impl.num_heads,
        "num_key_value_heads": impl.num_kv_heads,
        "input_layout": "BNSD",
        "scale": impl.scale,
        "block_size": kernel_block_size,
        "antiquant_mode": 0,
        "key_antiquant_mode": 0,
        "value_antiquant_mode": 0,
        "inner_precise": 1,
        "sparse_mode": 0,
        "out": [out_i8.unsqueeze(2), state["i8_lse"]],
    }
    register_task(
        torch_npu.npu_fused_infer_attention_score.out,
        i8_kwargs,
        MixedGraphParamProvider(layer_name, "int8", 4),
    )
    output.index_copy_(0, bf_rows, out_bf)
    output.index_copy_(0, i8_rows, out_i8)
    info = graph.mixed_graph_capture_info
    info["layers"].add(layer_name)
    info["bf16_tasks"] += 1
    info["int8_tasks"] += 1
    info["write_calls"] += 2
    return output


def make_native_c8_capture_step(metadata) -> MixedKVStep:
    """Build a temporary native INT8 step for graph-capture warmup forwards."""
    query_ends = list(getattr(metadata, "actual_seq_lengths_q", None) or ())
    count = len(query_ends) or len(getattr(metadata, "seq_lens_list", None) or ())
    request_ids = tuple(f"native-c8-capture-{index}" for index in range(max(count, 1)))
    formats = {request_id: ("int8", False) for request_id in request_ids}
    return MixedKVStep(
        request_ids,
        formats,
        request_ids,
        optimize_decode=False,
        fuse_decode_kv=False,
        fuse_decode_kv_write=False,
        fuse_decode_int8_wide=False,
        verify_fused_decode_kv=False,
        paged_qdq=False,
        layout_registry=NativeC8Layouts(),
    )


def forward_native_c8_graph_capture(impl, query, key, value, kv_cache, metadata, output):
    """Capture one native INT8 decode attention layer into an ACL graph.

    The quantized write reads the persistent slot-mapping buffer in place, and
    the BNSD FIA operand updates are registered with UpdatableGraph so later
    replays see current sequence lengths and kernel page tables.
    """
    if key is None or value is None:
        raise RuntimeError("Native INT8 graph decode requires current K/V rows.")
    caches = tuple(kv_cache)
    if impl.use_bnsd_kv_cache or len(caches) != 2:
        raise RuntimeError("Native INT8 graph decode requires two ND cache tensors.")
    if any(cache.ndim != 4 or cache.stride(-1) != 1 for cache in caches):
        raise RuntimeError("Native INT8 graph decode requires four-dimensional ND caches.")
    block_size = caches[0].shape[1]
    pages, kernel_block_size = _native_c8_layer_pages(impl, caches, block_size)
    if pages is None or kernel_block_size != 128:
        raise RuntimeError("Native INT8 graph decode requires 128-token INT8 ND pages.")
    scales = getattr(impl, "_native_c8_scales", None)
    if scales is None:
        raise RuntimeError("Native INT8 graph decode requires prepared fixed calibration scales.")
    token_count = int(query.shape[0])
    if token_count <= 0 or key.shape[0] < token_count or value.shape[0] < token_count:
        raise RuntimeError("Native INT8 graph capture received an empty or mismatched batch.")
    if output.shape[0] < token_count:
        raise RuntimeError("Native INT8 graph capture output is shorter than the batch.")
    slots = metadata.slot_mapping
    if slots is None or slots.numel() < token_count:
        raise RuntimeError("Native INT8 graph capture requires persistent slot mappings.")
    key_rows = key[:token_count]
    value_rows = value[:token_count]
    query_rows = query[:token_count]
    output_rows = output[:token_count]
    if not key_rows.is_contiguous():
        key_rows = key_rows.contiguous()
    if not value_rows.is_contiguous():
        value_rows = value_rows.contiguous()
    if not query_rows.is_contiguous():
        query_rows = query_rows.contiguous()
    _native_c8_graph_write(slots[:token_count], key_rows, value_rows, pages, scales)
    import torch_npu

    seq_lens = list(metadata.seq_lens_list)
    if len(seq_lens) < token_count:
        seq_lens = seq_lens + [1] * (token_count - len(seq_lens))
    elif len(seq_lens) > token_count:
        seq_lens = seq_lens[:token_count]
    block_table = metadata.block_tables
    if block_table is not None and block_table.shape[0] > token_count:
        block_table = block_table[:token_count]
    softmax_lse = torch.empty(1, dtype=query_rows.dtype, device=query_rows.device)
    kwargs = {
        "query": query_rows.unsqueeze(2),
        "key": pages[0],
        "value": pages[1],
        "key_antiquant_scale": scales.k_aq,
        "value_antiquant_scale": scales.v_aq,
        "block_table": block_table,
        "actual_seq_lengths_kv": seq_lens,
        "num_heads": impl.num_heads,
        "num_key_value_heads": impl.num_kv_heads,
        "input_layout": "BNSD",
        "scale": impl.scale,
        "block_size": kernel_block_size,
        "antiquant_mode": 0,
        "key_antiquant_mode": 0,
        "value_antiquant_mode": 0,
        "inner_precise": 1,
        "sparse_mode": 0,
        "out": [output_rows.unsqueeze(2), softmax_lse],
    }
    register_task(
        torch_npu.npu_fused_infer_attention_score.out,
        kwargs,
        NativeC8GraphParamProvider(impl._layer_name, token_count),
    )
    graph = get_active_graph()
    if graph is not None:
        info = getattr(graph, "native_c8_capture_info", None)
        if info is None:
            info = {
                "format": "int8",
                "layers": set(),
                "write_calls": 0,
                "fia_tasks": 0,
            }
            graph.native_c8_capture_info = info
        info["layers"].add(str(impl._layer_name))
        info["write_calls"] += 1
        info["fia_tasks"] += 1
    return output


def _native_c8_dequant_decode_kv(
    plan: NativeC8Plan,
    pages,
    metadata,
    block_size: int,
    scales: NativeC8Scales,
):
    """Expand native INT8 ND pages to BF16 TND only for prefill/chunked steps."""
    table = metadata.block_tables
    request_rows = plan.request_rows or tuple(range(len(plan.seq_lens)))
    rows = []
    for table_row, length in zip(request_rows, plan.seq_lens, strict=True):
        positions = torch.arange(int(length), device=table.device)
        logical_pages = table[table_row, positions // block_size].long()
        offsets = positions % block_size
        rows.append(logical_pages * block_size + offsets)
    if not rows:
        return None
    all_rows = torch.cat(rows)
    heads = scales.k_scale.shape[1]
    head_size = scales.k_scale.shape[2]
    raw_rows = pages[0].reshape(-1, heads * head_size)
    value_raw_rows = pages[1].reshape(-1, heads * head_size)
    keys = raw_rows.index_select(0, all_rows).reshape(-1, heads, head_size).float()
    values = value_raw_rows.index_select(0, all_rows).reshape(-1, heads, head_size).float()
    keys = (keys * scales.k_scale).to(torch.bfloat16)
    values = (values * scales.v_scale).to(torch.bfloat16)
    return keys.contiguous(), values.contiguous()


def _bf16_paged_views(caches, block_size: int, kv_heads: int, head_size: int):
    """Expose the existing BF16 cache pages as FIA TND paged K/V views."""
    if any(cache.ndim != 4 or cache.dtype != torch.bfloat16 for cache in caches):
        return None
    width = kv_heads * head_size
    views = []
    for cache in caches:
        if cache.shape[1] != block_size or cache.shape[2] * cache.shape[3] != width:
            return None
        if cache.stride(-1) != 1 or cache.stride(2) != head_size or cache.stride(1) != width:
            return None
        views.append(
            cache.as_strided(
                (cache.shape[0], block_size, width),
                (cache.stride(0), cache.stride(1), 1),
                cache.storage_offset(),
            )
        )
    return tuple(views)


def _get_bf16_paged_views(impl, caches, block_size: int):
    views = getattr(impl, "_native_c8_bf16_views_cache", None)
    if views is not None:
        return views
    views = _bf16_paged_views(caches, block_size, impl.num_kv_heads, impl.head_size)
    if views is not None:
        impl._native_c8_bf16_views_cache = views
    return views


def _write_bf16_cache_slots(caches, key_rows: torch.Tensor, value_rows: torch.Tensor, slots_i32: torch.Tensor) -> None:
    import torch_npu

    torch_npu.npu_scatter_pa_kv_cache(
        key=key_rows,
        value=value_rows,
        key_cache=caches[0],
        value_cache=caches[1],
        slot_mapping=slots_i32,
        cache_mode="Norm",
    )


def _write_bf16_prefill_cache(caches, plan: NativeC8Plan, key_rows: torch.Tensor, value_rows: torch.Tensor) -> None:
    if plan.write_slots_i32 is None:
        plan.write_slots_i32 = plan.write_slots.to(torch.int32).contiguous()
    _write_bf16_cache_slots(caches, key_rows, value_rows, plan.write_slots_i32)

def _paged_bf16_attention(
    impl,
    query,
    key_view,
    value_view,
    block_table,
    query_ends,
    kv_lens,
    mask,
    block_size: int,
    *,
    decode: bool = False,
):
    import torch_npu

    result, _ = torch_npu.npu_fused_infer_attention_score(
        query=query,
        key=key_view,
        value=value_view,
        num_heads=impl.num_heads,
        num_key_value_heads=impl.num_kv_heads,
        input_layout="TND",
        block_size=block_size,
        scale=impl.scale,
        actual_seq_lengths=query_ends,
        actual_seq_lengths_kv=kv_lens,
        block_table=block_table,
        atten_mask=None if decode else mask,
        sparse_mode=0 if decode else 3,
    )
    return result


def _make_c8_prefill_plan(plan: NativeC8Plan, metadata) -> NativeC8PrefillPlan:
    count = len(plan.query_spans)
    request_rows = plan.request_rows or tuple(range(count))
    table_rows = _indices(list(request_rows), metadata.block_tables)
    table = metadata.block_tables.index_select(0, table_rows).to(dtype=torch.int32).contiguous()
    decode_requests = [i for i, (start, end) in enumerate(plan.query_spans) if end - start == 1]
    prefill_requests = [i for i, (start, end) in enumerate(plan.query_spans) if end - start > 1]
    prefill = NativeC8PrefillPlan(prefixed=True)
    if decode_requests:
        decode_row_ids = [plan.query_spans[i][0] for i in decode_requests]
        prefill.decode_rows = _indices(decode_row_ids, table)
        request_rows = _indices(decode_requests, table)
        prefill.decode_block_table = table.index_select(0, request_rows)
        prefill.decode_seq_lens = [plan.seq_lens[i] for i in decode_requests]
        prefill.decode_start = decode_row_ids[0] if decode_row_ids else -1
        prefill.decode_contiguous = bool(decode_row_ids) and decode_row_ids == list(
            range(prefill.decode_start, prefill.decode_start + len(decode_row_ids))
        )
    if prefill_requests:
        row_ids: list[int] = []
        query_lens: list[int] = []
        for index in prefill_requests:
            start, end = plan.query_spans[index]
            row_ids.extend(range(start, end))
            query_lens.append(end - start)
        prefill.prefill_rows = _indices(row_ids, table)
        request_rows = _indices(prefill_requests, table)
        prefill.prefill_block_table = table.index_select(0, request_rows)
        prefill.prefill_q_ends = list(accumulate(query_lens))
        prefill.prefill_kv_lens = [plan.seq_lens[i] for i in prefill_requests]
        prefill.prefill_start = row_ids[0] if row_ids else -1
        prefill.prefill_contiguous = bool(row_ids) and row_ids == list(
            range(prefill.prefill_start, prefill.prefill_start + len(row_ids))
        )
    return prefill


def _native_c8_prefill_paged(
    impl,
    query,
    query_rows,
    key_rows,
    value_rows,
    caches,
    metadata,
    output,
    plan: NativeC8Plan,
    scales: NativeC8Scales,
    pages,
    block_size: int,
    kernel_block_size: int,
):
    """Run prefill without BF16 TND expansion using paged BF16 and INT8 pages.

    Prefill writes the same new tokens to both the runtime BF16 cache (used by
    the BF16 TND-paged FIA, which supports arbitrary query lengths) and the real
    INT8 ND sidecar pages (used by decode).  Mixed decode/prefill batches split
    into a direct INT8 BNSD decode FIA and a BF16 TND-paged prefill FIA, mirroring
    the standard chunked-prefill split.
    """
    if metadata.attn_mask is None:
        return None
    views = _get_bf16_paged_views(impl, caches, block_size)
    if views is None:
        return None
    if plan.paged_prefill is None:
        plan.paged_prefill = _make_c8_prefill_plan(plan, metadata)
    prefill = plan.paged_prefill
    _write_bf16_prefill_cache(caches, plan, key_rows, value_rows)
    calls = 0
    if prefill.decode_rows is not None:
        from vllm_ascend.attention.paged_c8 import decode_paged_c8

        decode_count = len(prefill.decode_seq_lens)
        if prefill.decode_contiguous:
            decode_query = query[prefill.decode_start : prefill.decode_start + decode_count]
        else:
            decode_query = query.index_select(0, prefill.decode_rows)
        result = decode_paged_c8(
            decode_query.unsqueeze(2),
            pages[0],
            pages[1],
            scales.k_aq,
            scales.v_aq,
            prefill.decode_block_table,
            prefill.decode_seq_lens,
            num_heads=impl.num_heads,
            num_kv_heads=impl.num_kv_heads,
            block_size=kernel_block_size,
            softmax_scale=impl.scale,
        )
        if prefill.decode_contiguous:
            output[prefill.decode_start : prefill.decode_start + decode_count].copy_(result)
        else:
            output.index_copy_(0, prefill.decode_rows, result)
        calls += 1
    if prefill.prefill_rows is not None:
        row_count = prefill.prefill_rows.numel()
        if prefill.prefill_contiguous:
            prefill_query = query[prefill.prefill_start : prefill.prefill_start + row_count]
        else:
            prefill_query = query.index_select(0, prefill.prefill_rows)
        result = _paged_bf16_attention(
            impl,
            prefill_query,
            views[0],
            views[1],
            prefill.prefill_block_table,
            prefill.prefill_q_ends,
            prefill.prefill_kv_lens,
            metadata.attn_mask,
            kernel_block_size,
        )
        if prefill.prefill_contiguous:
            output[prefill.prefill_start : prefill.prefill_start + row_count].copy_(result)
        else:
            output.index_copy_(0, prefill.prefill_rows, result)
        calls += 1
    return calls

def _native_c8_layer_pages(impl, caches, block_size: int):
    pages = getattr(impl, "_native_c8_pages_cache", None)
    kernel_block_size = getattr(impl, "_native_c8_kernel_block_size", None)
    if pages is None or kernel_block_size is None:
        pages_info = _native_c8_pages(impl, caches, block_size, impl.num_kv_heads, impl.head_size)
        if pages_info is None:
            return None, None
        pages, kernel_block_size = pages_info
        impl._native_c8_kernel_block_size = kernel_block_size
    return pages, kernel_block_size


def _forward_native_c8(
    impl,
    step,
    query,
    key,
    value,
    caches,
    metadata,
    output,
    plan_key,
    block_size: int,
    *,
    request_rows: tuple[int, ...] | None = None,
    count_layer: bool = True,
):
    pages, kernel_block_size = _native_c8_layer_pages(impl, caches, block_size)
    if pages is None:
        return None
    plan_cache_key = (plan_key, request_rows)
    if plan_cache_key not in step.native_c8_plans:
        step.native_c8_plans[plan_cache_key] = _native_c8_plan(
            step, metadata, block_size, kernel_block_size, request_rows
        )
    plan = step.native_c8_plans[plan_cache_key]
    if plan is None:
        return None
    token_count = len(plan.query_rows)
    if plan.identity_rows:
        key_rows = key[:token_count]
        value_rows = value[:token_count]
        query_rows = query[:token_count]
    else:
        key_rows = key.index_select(0, plan.query_rows)
        value_rows = value.index_select(0, plan.query_rows)
        query_rows = query.index_select(0, plan.query_rows)
    if not key_rows.is_contiguous():
        key_rows = key_rows.contiguous()
    if not value_rows.is_contiguous():
        value_rows = value_rows.contiguous()
    scales = getattr(impl, "_native_c8_scales", None)
    if scales is None:
        scales = _native_c8_scales(impl, key_rows, value_rows)
    if scales is None:
        return None
    if _native_c8_capture_file(impl):
        get_calibration_collector().observe(_native_c8_layer_name(impl), key_rows, value_rows)
    _native_c8_write(impl, plan, key_rows, value_rows, pages, scales)
    impl._native_c8_pages_ready = True
    if plan.decode:
        from vllm_ascend.attention.paged_c8 import decode_paged_c8

        result = decode_paged_c8(
            query_rows,
            pages[0],
            pages[1],
            scales.k_aq,
            scales.v_aq,
            plan.kernel_block_table,
            plan.seq_lens,
            num_heads=impl.num_heads,
            num_kv_heads=impl.num_kv_heads,
            block_size=kernel_block_size,
            softmax_scale=impl.scale,
        )
        if plan.identity_rows:
            output[:token_count].copy_(result)
        else:
            output.index_copy_(0, plan.query_rows, result)
        step.native_c8_native_fia_calls += 1
        _record_attention(
            step, ("int8",), 1, native_c8=True, native_c8_decode=True, count_layer=count_layer
        )
        return output

    calls = _native_c8_prefill_paged(
        impl,
        query,
        query_rows,
        key_rows,
        value_rows,
        caches,
        metadata,
        output,
        plan,
        scales,
        pages,
        block_size,
        kernel_block_size,
    )
    if calls is not None:
        step.native_c8_native_fia_calls += calls
        _record_attention(step, ("int8",), calls, native_c8=True, count_layer=count_layer)
        return output
    query_lens = [end - start for start, end in zip([0, *plan.query_ends[:-1]], plan.query_ends, strict=True)]
    if all(seq_len == query_len for seq_len, query_len in zip(plan.seq_lens, query_lens, strict=True)):
        keys = key_rows
        values = value_rows
    else:
        dense = _native_c8_dequant_decode_kv(plan, pages, metadata, block_size, scales)
        if dense is None:
            return None
        keys, values = dense
        step.native_c8_history_gathers += int((step.executed_formats is not None))
    result = _attention(impl, query_rows, keys, values, plan.query_ends, plan.kv_ends, metadata.attn_mask)
    if plan.identity_rows:
        output[:token_count].copy_(result)
    else:
        output.index_copy_(0, plan.query_rows, result)
    step.native_c8_native_fia_calls += 1
    _record_attention(step, ["int8"], 1, native_c8=True, count_layer=count_layer)
    return output


def _native_c8_conversion_bytes(history_len: int, heads: int, head_size: int, precision: str) -> int:
    if precision == "bf16":
        return history_len * 2 * heads * head_size * 2
    payload = head_size // 2 if precision == "int4" else head_size
    return history_len * 2 * heads * payload + history_len * 2 * heads * 4


def _native_c8_convert_history_layer(
    impl,
    step,
    caches,
    metadata,
    block_size: int,
    migrating: tuple[str, ...],
) -> tuple[tuple[str, ...], int, int]:
    """Convert one layer's resident native history rows to the legacy row layout.

    All positions are validated before the first cache write so a failure cannot
    leave a request half-converted within this layer; the caller still marks the
    whole step invalid if any later write raises.
    """
    migrating_set = set(migrating)
    if not migrating_set:
        return (), 0, 0
    injected_layer = os.getenv("VLLM_ASCEND_TEST_FAIL_MIGRATION_LAYER")
    injected_rank = os.getenv("VLLM_ASCEND_TEST_FAIL_MIGRATION_TP_RANK")
    layer_name = str(getattr(impl, "layer_name", None) or getattr(impl, "_layer_name", None) or "")
    tp_rank, _ = _native_c8_tp_info(impl)
    rank_matches = injected_rank is None or int(injected_rank) == tp_rank
    if (
        injected_layer
        and rank_matches
        and injected_layer in layer_name
        and getattr(impl, "_native_c8_test_failed_layer", None) != layer_name
    ):
        impl._native_c8_test_failed_layer = layer_name
        raise NativeC8LayoutError(f"injected mid-layer migration failure at {layer_name} on tp_rank {tp_rank}")
    pages_info = _native_c8_pages(impl, caches, block_size, impl.num_kv_heads, impl.head_size)
    scales = getattr(impl, "_native_c8_scales", None)
    if pages_info is None or scales is None or not getattr(impl, "_native_c8_pages_ready", False):
        raise NativeC8LayoutError(
            "Native INT8 request cannot migrate to the legacy layout without calibrated pages and scales."
        )
    pages, _ = pages_info
    query_ends = metadata.actual_seq_lengths_q
    seq_lens = metadata.seq_lens_list
    if len(query_ends) != len(step.request_ids) or len(seq_lens) != len(step.request_ids):
        raise NativeC8LayoutError("Cannot migrate native history with mismatched request metadata.")
    query_starts = [0, *query_ends[:-1]]
    table = metadata.block_tables
    heads = impl.num_kv_heads
    head_size = impl.head_size
    raw_keys = pages[0].reshape(-1, heads * head_size)
    raw_values = pages[1].reshape(-1, heads * head_size)

    planned: list[tuple[str, str, torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
    total_tokens = 0
    total_bytes = 0
    converted_ids: list[str] = []
    for row, request_id in enumerate(step.request_ids):
        if request_id not in migrating_set:
            continue
        converted_ids.append(request_id)
        precision, _ = step.formats[request_id]
        if precision not in STORAGE_PRECISIONS:
            raise NativeC8LayoutError(f"Unknown legacy precision {precision!r} for request {request_id!r}.")
        query_len = query_ends[row] - query_starts[row]
        history_len = int(seq_lens[row]) - query_len
        if history_len <= 0:
            continue
        if history_len > seq_lens[row] or row >= table.shape[0]:
            raise NativeC8LayoutError(f"Invalid native history length for request {request_id!r}.")
        positions = torch.arange(history_len, device=table.device)
        logical_pages = table[row, positions // block_size].long()
        offsets = positions % block_size
        flat_rows = logical_pages * block_size + offsets
        if flat_rows.numel() and int(flat_rows.max().item()) >= raw_keys.shape[0]:
            raise NativeC8LayoutError(f"Native history page out of range for request {request_id!r}.")
        if int(logical_pages.max().item()) >= caches[0].shape[0] if logical_pages.numel() else False:
            raise NativeC8LayoutError(f"Legacy cache page out of range for request {request_id!r}.")
        planned.append((request_id, precision, logical_pages, offsets, flat_rows, history_len))
        total_tokens += history_len
        total_bytes += _native_c8_conversion_bytes(history_len, heads, head_size, precision)

    for request_id, precision, logical_pages, offsets, flat_rows, _ in planned:
        keys = raw_keys.index_select(0, flat_rows).reshape(-1, heads, head_size).float()
        values = raw_values.index_select(0, flat_rows).reshape(-1, heads, head_size).float()
        keys = (keys * scales.k_scale).to(torch.bfloat16)
        values = (values * scales.v_scale).to(torch.bfloat16)
        if precision == "bf16":
            caches[0][logical_pages, offsets] = keys
            caches[1][logical_pages, offsets] = values
        else:
            write_quantized(caches[0], logical_pages, offsets, keys, precision)
            write_quantized(caches[1], logical_pages, offsets, values, precision)
    step.native_c8_convert_handled.update(converted_ids)
    return tuple(converted_ids), total_tokens, total_bytes


def _native_c8_capable(impl, step, key, value, caches, block_size: int) -> bool:
    return (
        step.packed is None
        and not impl.use_bnsd_kv_cache
        and block_size == 128
        and caches[0].ndim == 4
        and caches[0].dtype == torch.bfloat16
        and key is not None
        and value is not None
        and key.ndim == 3
        and value.ndim == 3
        and tuple(key.shape[1:]) == (impl.num_kv_heads, impl.head_size)
        and value.shape == key.shape
    )


def _native_c8_freeze_state(impl, step, key, value, caches, metadata, block_size: int) -> NativeC8StepState:
    base_capable = _native_c8_capable(impl, step, key, value, caches, block_size)
    state = step.native_step_state
    if state is not None:
        if state.failed:
            raise NativeC8LayoutError("Mixed KV layout state is invalid; request must be recomputed.")
        if state.block_size != block_size:
            raise NativeC8LayoutError(
                f"Mixed KV attention layers disagree on block size within a step: {state.block_size} vs {block_size}."
            )
        if state.native_rows:
            if not base_capable:
                raise NativeC8LayoutError(
                    "A later mixed KV attention layer lost the native INT8 layout capability."
                )
            if _native_c8_calibration_file(impl) and getattr(impl, "_native_c8_scales", None) is None:
                entry, reason = _native_c8_read_fixed_calibration(impl)
                if entry is None:
                    raise NativeC8LayoutError(
                        f"A later mixed KV attention layer cannot load fixed calibration: {reason}."
                    )
        if state.migrating and (
            not getattr(impl, "_native_c8_pages_ready", False)
            or getattr(impl, "_native_c8_scales", None) is None
        ):
            raise NativeC8LayoutError(
                "A later mixed KV attention layer cannot migrate resident native pages."
            )
        return state

    registry = step.layout_registry
    if registry is None:
        registry = NativeC8Layouts()
        step.layout_registry = registry
    master = _native_c8_config_enabled(impl)
    split = _native_c8_split_enabled(impl)
    scales = getattr(impl, "_native_c8_scales", None)
    fixed_calibration = bool(_native_c8_calibration_file(impl))
    resident: dict[str, str | None] = {}
    decisions: dict[str, str] = {}
    reasons: dict[str, str] = {}
    fallback_reasons: list[str] = []

    for request_id in step.request_ids:
        if registry.is_invalid(request_id):
            raise NativeC8LayoutError(
                f"Request {request_id!r} has invalid mixed KV layout state and must be recomputed."
            )
        res = registry.layout(request_id)
        resident[request_id] = res
        precision, convert = step.formats[request_id]
        if res == "native":
            if scales is None:
                raise NativeC8LayoutError(
                    f"Request {request_id!r} has native pages but this layer has no calibration scales."
                )
            if not base_capable:
                raise NativeC8LayoutError(
                    f"Request {request_id!r} has native pages but the current mixed KV layout cannot read them."
                )
            if not getattr(impl, "_native_c8_pages_ready", False):
                raise NativeC8LayoutError(
                    f"Request {request_id!r} has native pages but this layer never wrote them."
                )
            if precision == "int8" and not convert:
                decisions[request_id] = "native"
                reasons[request_id] = "resident_native" if master else "resident_native_draining_master_off"
            else:
                decisions[request_id] = "legacy"
                reasons[request_id] = (
                    f"native_migrate_convert_{precision}" if convert else f"native_migrate_format_{precision}"
                )
                fallback_reasons.append(reasons[request_id])
        elif res == "legacy":
            decisions[request_id] = "legacy"
            reasons[request_id] = "resident_legacy"
        else:
            if precision != "int8":
                decisions[request_id] = "legacy"
                reasons[request_id] = f"precision_{precision}"
            elif convert:
                decisions[request_id] = "legacy"
                reasons[request_id] = "convert_flag"
                fallback_reasons.append(reasons[request_id])
            elif not base_capable:
                decisions[request_id] = "legacy"
                reasons[request_id] = "native_capability_unavailable"
                fallback_reasons.append(reasons[request_id])
            elif not master:
                decisions[request_id] = "legacy"
                reasons[request_id] = "master_disabled"
                fallback_reasons.append(reasons[request_id])
            else:
                decisions[request_id] = "native"
                reasons[request_id] = "new_int8_fixed_calibration" if fixed_calibration else "new_int8"

    if not split and any(decisions[r] == "legacy" for r in step.request_ids):
        for request_id in step.request_ids:
            if decisions[request_id] != "native":
                continue
            decisions[request_id] = "legacy"
            if resident[request_id] == "native":
                reasons[request_id] = "native_migrate_mixed_batch_without_split"
                fallback_reasons.append(reasons[request_id])
            else:
                reasons[request_id] = "new_legacy_mixed_batch_without_split"

    native_rows = tuple(i for i, r in enumerate(step.request_ids) if decisions[r] == "native")
    if native_rows:
        from vllm_ascend.attention.paged_c8 import C8_KERNEL_BLOCK_SIZE

        def downgrade_native(reason: str) -> None:
            nonlocal native_rows
            for row in native_rows:
                request_id = step.request_ids[row]
                if resident[request_id] == "native":
                    raise NativeC8LayoutError(
                        f"Resident native request {request_id!r} cannot continue: {reason}."
                    )
                decisions[request_id] = "legacy"
                reasons[request_id] = reason
                fallback_reasons.append(reason)
            native_rows = ()

        plan = _native_c8_plan(step, metadata, block_size, C8_KERNEL_BLOCK_SIZE, native_rows)
        if plan is None:
            downgrade_native("native_plan_unavailable")
        else:
            if scales is None:
                token_count = len(plan.query_rows)
                if plan.identity_rows:
                    key_rows = key[:token_count]
                    value_rows = value[:token_count]
                else:
                    key_rows = key.index_select(0, plan.query_rows)
                    value_rows = value.index_select(0, plan.query_rows)
                scales = _native_c8_scales(impl, key_rows, value_rows)
                if scales is None:
                    reason = getattr(impl, "_native_c8_calibration_missing_reason", None) or "missing_calibration"
                    downgrade_native(reason)
            if native_rows:
                pages, kernel_block_size = _native_c8_layer_pages(impl, caches, block_size)
                if pages is None:
                    downgrade_native("native_pages_unavailable")
                else:
                    impl._native_c8_kernel_block_size = kernel_block_size

    native_ids = tuple(r for r in step.request_ids if decisions[r] == "native")
    legacy_ids = tuple(r for r in step.request_ids if decisions[r] == "legacy")
    native_rows = tuple(i for i, r in enumerate(step.request_ids) if decisions[r] == "native")
    legacy_rows = tuple(i for i, r in enumerate(step.request_ids) if decisions[r] == "legacy")
    migrating = tuple(
        r for r in step.request_ids if resident.get(r) == "native" and decisions[r] == "legacy"
    )
    state = NativeC8StepState(
        master_enabled=master,
        split_enabled=split,
        block_size=block_size,
        mixed_batch=bool(native_ids and legacy_ids),
        decisions=decisions,
        resident=resident,
        migrating=migrating,
        pending=dict(decisions),
        native_ids=native_ids,
        legacy_ids=legacy_ids,
        native_rows=native_rows,
        legacy_rows=legacy_rows,
        decision_reasons=reasons,
        fallback_reasons=fallback_reasons,
    )
    step.native_step_state = state
    for reason in fallback_reasons:
        step.native_c8_fallback_reasons[reason] = step.native_c8_fallback_reasons.get(reason, 0) + 1
    return state


def _native_c8_coordinate_migration_failure(failed: bool, device, tp_size: int) -> bool:
    """Share migration failure across TP ranks before any rank enters attention collectives."""
    if tp_size <= 1:
        return failed
    try:
        from vllm.distributed.parallel_state import get_tp_group

        group = get_tp_group()
        if int(group.world_size) <= 1:
            return failed
        flag = torch.tensor([1.0 if failed else 0.0], dtype=torch.float32, device=device)
        gathered = group.all_reduce(flag)
        return bool(float(gathered.item()) > 0.0)
    except Exception:
        return failed


def _native_c8_prepare_layer(
    impl, step, key, value, caches, metadata, block_size: int
) -> tuple[NativeC8StepState, dict]:
    state = _native_c8_freeze_state(impl, step, key, value, caches, metadata, block_size)
    conversion = {"converted_ids": (), "tokens": 0, "bytes": 0}
    if state.migrating:
        tp_rank, tp_size = _native_c8_tp_info(impl)
        local_error: Exception | None = None
        try:
            converted_ids, tokens, nbytes = _native_c8_convert_history_layer(
                impl, step, caches, metadata, block_size, state.migrating
            )
        except Exception as exc:
            local_error = exc
        if tp_size > 1:
            any_failed = _native_c8_coordinate_migration_failure(
                local_error is not None, caches[0].device, tp_size
            )
            if any_failed:
                if local_error is not None:
                    if isinstance(local_error, NativeC8LayoutError):
                        raise local_error
                    raise NativeC8LayoutError(
                        f"tp_rank {tp_rank} failed native INT8 migration: {local_error}"
                    ) from local_error
                raise NativeC8LayoutError(
                    "Peer TP rank failed native INT8 migration; aborting whole batch before attention."
                )
        elif local_error is not None:
            raise local_error
        if local_error is not None:
            raise local_error
        conversion = {"converted_ids": converted_ids, "tokens": tokens, "bytes": nbytes}
        if tokens > 0:
            step.native_c8_migrated_layers += 1
        step.native_c8_migration_tokens += tokens
        step.native_c8_migration_bytes += nbytes
    return state, conversion


def _native_c8_record_layer_event(
    step,
    impl,
    state: NativeC8StepState,
    conversion: dict,
    native_fia_calls: int,
    legacy_fia_calls: int,
    block_size: int,
) -> None:
    if step.executed_formats is None:
        return
    step.native_c8_layer_events.append(
        {
            "layer": getattr(impl, "_layer_name", None) or getattr(impl, "layer_name", None) or id(impl),
            "block_size": block_size,
            "decisions": dict(state.decisions),
            "resident": dict(state.resident),
            "migrating": list(state.migrating),
            "converted": list(conversion["converted_ids"]),
            "migration_tokens": conversion["tokens"],
            "migration_bytes": conversion["bytes"],
            "native_request_ids": list(state.native_ids),
            "legacy_request_ids": list(state.legacy_ids),
            "native_fia_calls": native_fia_calls,
            "legacy_fia_calls": legacy_fia_calls,
            "fallback_reasons": list(state.fallback_reasons),
            "reasons": dict(state.decision_reasons),
        }
    )


def _make_bf16_paged_plan(step, metadata, block_size: int, request_rows: tuple[int, ...] | None) -> BF16PagedPlan | None:
    """Build once-per-step BF16 subset row/table/write plan for paged direct reads."""
    count = len(step.request_ids)
    query_ends_all = metadata.actual_seq_lengths_q
    seq_lens_all = metadata.seq_lens_list
    if not count or len(query_ends_all) != count or len(seq_lens_all) != count:
        return None
    selected = tuple(range(count)) if request_rows is None else tuple(request_rows)
    if not selected:
        return None
    query_starts = [0, *query_ends_all[:-1]]
    table = metadata.block_tables
    if table is None or table.shape[0] < count or metadata.slot_mapping is None:
        return None
    write_rows: list[int] = []
    decode_entries: list[tuple[list[int], int, int, int]] = []
    prefill_entries: list[tuple[list[int], int, int, int]] = []
    for row in selected:
        request_id = step.request_ids[row]
        precision, convert = step.formats[request_id]
        if precision != "bf16" or convert:
            return None
        start, end = query_starts[row], query_ends_all[row]
        query_len = end - start
        kv_len = int(seq_lens_all[row])
        if query_len <= 0 or kv_len < query_len:
            return None
        rows = list(range(start, end))
        write_rows.extend(rows)
        if query_len == 1:
            decode_entries.append((rows, row, 1, kv_len))
        else:
            prefill_entries.append((rows, row, query_len, kv_len))
    if not write_rows:
        return None
    write_row_tensor = _indices(write_rows, metadata.slot_mapping)
    slots = metadata.slot_mapping.index_select(0, write_row_tensor).to(torch.int32).contiguous()
    parts: list[BF16PagedPart] = []
    for entries, decode in ((decode_entries, True), (prefill_entries, False)):
        if not entries:
            continue
        rows_concat: list[int] = []
        effective: list[int] = []
        query_ends: list[int] = []
        kv_lens: list[int] = []
        for rows, row, query_len, kv_len in entries:
            rows_concat.extend(rows)
            effective.append(row)
            query_ends.append((query_ends[-1] if query_ends else 0) + query_len)
            kv_lens.append(kv_len)
        block_table = table.index_select(0, _indices(effective, table)).to(torch.int32).contiguous()
        parts.append(
            BF16PagedPart(
                _indices(rows_concat, metadata.slot_mapping),
                block_table,
                query_ends,
                kv_lens,
                decode,
                effective,
            )
        )
    return BF16PagedPlan(write_row_tensor, slots, parts)


def _forward_bf16_paged_subset(
    impl,
    step,
    query,
    key,
    value,
    caches,
    metadata,
    output,
    block_size: int,
    plan_key,
    request_rows: tuple[int, ...] | None,
) -> int | None:
    """Direct paged BF16 read/write for the BF16 subset of a mixed step."""
    if step.packed is not None or not _paged_mixed_decode_enabled(impl):
        return None
    views = _get_bf16_paged_views(impl, caches, block_size)
    if views is None:
        return None
    cache_key = (plan_key, request_rows)
    if cache_key not in step.bf16_paged_plans:
        step.bf16_paged_plans[cache_key] = _make_bf16_paged_plan(step, metadata, block_size, request_rows)
    plan = step.bf16_paged_plans[cache_key]
    if plan is None:
        return None
    key_rows = key.index_select(0, plan.write_rows)
    value_rows = value.index_select(0, plan.write_rows)
    if not key_rows.is_contiguous():
        key_rows = key_rows.contiguous()
    if not value_rows.is_contiguous():
        value_rows = value_rows.contiguous()
    _write_bf16_cache_slots(caches, key_rows, value_rows, plan.write_slots_i32)
    fia_calls = 0
    total_tokens = 0
    for part in plan.parts:
        part_query = query.index_select(0, part.token_rows)
        if not part_query.is_contiguous():
            part_query = part_query.contiguous()
        if part.query_ends[-1] != part_query.shape[0]:
            return None
        result = _paged_bf16_attention(
            impl,
            part_query,
            views[0],
            views[1],
            part.block_table,
            part.query_ends,
            part.kv_lens,
            None if part.decode else metadata.attn_mask,
            block_size,
            decode=part.decode,
        )
        output.index_copy_(0, part.token_rows, result)
        fia_calls += 1
        total_tokens += int(part.token_rows.numel())
    step.paged_mixed_decode_layers += 1
    step.paged_mixed_decode_fia_calls += fia_calls
    step.paged_mixed_decode_bf16_tokens += total_tokens
    return fia_calls


def _forward_legacy_subset(
    impl,
    step,
    query,
    key,
    value,
    caches,
    metadata,
    output,
    block_size: int,
    plan_key,
    request_rows: tuple[int, ...] | None,
    *,
    allow_fused: bool,
    converted_hint: bool = False,
) -> int:
    if _paged_mixed_decode_enabled(impl):
        paged_fia = _forward_bf16_paged_subset(
            impl,
            step,
            query,
            key,
            value,
            caches,
            metadata,
            output,
            block_size,
            plan_key,
            request_rows,
        )
        if paged_fia is not None:
            _record_attention(step, ("bf16",), paged_fia)
            return paged_fia
    if (
        allow_fused
        and step.fuse_decode_kv
        and step.packed is None
        and len(step.decode_request_ids) == len(step.request_ids)
        and _fused_decode_layout(key, value, caches, metadata)
    ):
        from types import SimpleNamespace

        from vllm_ascend.ops.triton.mixed_kv_decode import gather_decode_kv

        selected_rows = None if request_rows is None else tuple(request_rows)
        if selected_rows is None:
            fused_step, fused_metadata = step, metadata
            fused_query, fused_key, fused_value = query, key, value
            output_rows = None
        else:
            row_indices = _indices(list(selected_rows), metadata.slot_mapping)
            fused_metadata = SimpleNamespace(
                seq_lens_list=[metadata.seq_lens_list[row] for row in selected_rows],
                actual_seq_lengths_q=list(range(1, len(selected_rows) + 1)),
                block_tables=metadata.block_tables.index_select(0, row_indices),
                slot_mapping=metadata.slot_mapping.index_select(0, row_indices),
            )
            subset_ids = tuple(step.request_ids[row] for row in selected_rows)
            fused_step = SimpleNamespace(
                request_ids=subset_ids,
                formats={request_id: step.formats[request_id] for request_id in subset_ids},
                decode_request_ids=subset_ids,
                fuse_decode_kv_write=step.fuse_decode_kv_write,
                fuse_decode_int8_wide=step.fuse_decode_int8_wide,
                verify_fused_decode_kv=step.verify_fused_decode_kv,
            )
            fused_query = query.index_select(0, row_indices)
            fused_key = key.index_select(0, row_indices)
            fused_value = value.index_select(0, row_indices)
            output_rows = row_indices
        tile_size = _fused_decode_tile_size(fused_step, block_size, fused_key.shape[-1])
        fused_key_id = (plan_key, selected_rows, tile_size)
        if fused_key_id not in step.fused_decode_plans:
            step.fused_decode_plans[fused_key_id] = _make_fused_decode_plan(
                fused_step, fused_metadata, block_size, tile_size
            )
        if (fused := step.fused_decode_plans[fused_key_id]) is not None:
            count = len(fused.query_ends)
            if not step.fuse_decode_kv_write:
                _write_fused_decode(fused_key, fused_value, caches, fused)
            keys, values = gather_decode_kv(
                caches,
                tuple(_page_views(cache, "int8") for cache in caches),
                fused_metadata.block_tables,
                fused.descriptors,
                fused.kv_ends[-1],
                current_kv=(fused_key, fused_value) if step.fuse_decode_kv_write else None,
                slots=fused_metadata.slot_mapping if step.fuse_decode_kv_write else None,
                tile_size=fused.tile_size,
                poison_output=step.verify_fused_decode_kv,
            )
            if step.verify_fused_decode_kv:
                if step.fuse_decode_kv_write:
                    _verify_fused_write(fused_key, fused_value, caches, fused)
                _verify_fused_gather(fused_step, fused_metadata, caches, (keys, values), block_size, fused)
                step.verified_fused_kv_layers += 1
            rows = fused.reordered_rows
            if rows is None:
                q = fused_query[:count].contiguous()
                destination = output_rows
            else:
                q = fused_query.index_select(0, rows)
                destination = rows if output_rows is None else output_rows.index_select(0, rows)
            result = _attention(impl, q, keys, values, fused.query_ends, fused.kv_ends, None)
            if destination is None:
                output[:count].copy_(result)
            else:
                output.index_copy_(0, destination, result)
            if step.executed_formats is not None:
                step.fused_kv_write_layers += int(step.fuse_decode_kv_write)
                step.fused_kv_int8_wide_layers += int(fused.tile_size > READ_TILE)
            _record_attention(step, fused.precisions, 1, fused=True)
            return 1

    cache_key = (plan_key, request_rows)
    if cache_key not in step.plans:
        plans = _make_plan(step, metadata, block_size, request_rows)
        step.plans[cache_key] = plans
        selected_ids = (
            step.request_ids
            if request_rows is None
            else tuple(step.request_ids[row] for row in request_rows)
        )
        decode_ids = set(step.decode_request_ids)
        if (
            step.optimize_decode
            and plans
            and all(request_id in decode_ids for request_id in selected_ids)
            and all(plan.query_ends[-1] == len(plan.query_ends) for plan in plans)
        ):
            step.decode_plans[cache_key] = _make_decode_plan(plans)
    plans = step.plans[cache_key]
    packed_conversions = step.packed.conversions if step.packed is not None else None
    if packed_conversions is not None:
        units, offsets = packed_conversions
        target = units[:, : units_for_precision("int8", units.shape[1])]
        for cache in caches:
            write_packed_quantized(cache, target, offsets, read_packed_bf16(cache, units, offsets), "int8")
    read_write = _read_write_fixed if step.packed is None else _read_write_packed
    if (decode := step.decode_plans.get(cache_key)) is not None:
        _run_decode(impl, query, key, value, caches, plans, decode, output, read_write)
        fia_calls = 1
    else:
        for plan in plans:
            rows = plan.query_rows
            q, k, v = (tensor.index_select(0, rows) for tensor in (query, key, value))
            keys, values = read_write(k, v, caches, plan)
            result = _attention(impl, q, keys, values, plan.query_ends, plan.kv_ends, metadata.attn_mask)
            output.index_copy_(0, rows, result)
        fia_calls = len(plans)
    converted = converted_hint or packed_conversions is not None or (
        step.packed is None and any(plan.convert_rows.numel() for plan in plans)
    )
    _record_attention(step, (plan.precision for plan in plans), fia_calls, converted=converted)
    return fia_calls


def forward_mixed_kv(impl, step, query, key, value, kv_cache, metadata, output):
    """Run mixed attention with the cache path supported by the current batch."""
    if key is None or value is None or len(kv_cache) != 2 or not metadata.causal:
        raise ValueError("Mixed KV requires causal attention with dedicated K and V.")
    caches = tuple(kv_cache)
    if step.packed is None and impl.use_bnsd_kv_cache:
        caches = tuple(cache.transpose(1, 2) for cache in caches)
    if any(cache.ndim != 4 or cache.stride(-1) != 1 for cache in caches):
        raise ValueError("Mixed KV requires four-dimensional ND cache tensors.")
    block_size = caches[0].shape[1]
    plan_key = (id(metadata), block_size)
    state: NativeC8StepState | None = None
    conversion = {"converted_ids": (), "tokens": 0, "bytes": 0}
    native_fia_before = step.native_c8_native_fia_calls
    legacy_fia_before = step.native_c8_legacy_fia_calls
    total_requests = len(step.request_ids)
    try:
        state, conversion = _native_c8_prepare_layer(
            impl, step, key, value, caches, metadata, block_size
        )
        step.native_c8_total_request_layers += total_requests
        native_rows = state.native_rows
        legacy_rows = state.legacy_rows
        if native_rows:
            request_rows_arg = None if native_rows == tuple(range(total_requests)) else native_rows
            native_result = _forward_native_c8(
                impl,
                step,
                query,
                key,
                value,
                caches,
                metadata,
                output,
                plan_key,
                block_size,
                request_rows=request_rows_arg,
                count_layer=not bool(legacy_rows),
            )
            if native_result is None:
                raise NativeC8LayoutError("Native INT8 dispatch failed after layout freeze.")
            step.native_c8_direct_request_layers += len(native_rows)
        if legacy_rows:
            subset = None if (len(legacy_rows) == total_requests and not native_rows) else legacy_rows
            legacy_fia = _forward_legacy_subset(
                impl,
                step,
                query,
                key,
                value,
                caches,
                metadata,
                output,
                block_size,
                plan_key,
                subset,
                allow_fused=True,
                converted_hint=conversion["tokens"] > 0,
            )
            step.native_c8_legacy_fia_calls += legacy_fia
        if native_rows and legacy_rows:
            step.native_c8_mixed_layers += 1
        elif not native_rows and not legacy_rows:
            raise NativeC8LayoutError("Mixed KV step has no attention requests.")
        step.native_c8_fast = bool(native_rows and not legacy_rows)
    except Exception:
        step.fail_native_layouts()
        if state is not None:
            _native_c8_record_layer_event(
                step,
                impl,
                state,
                conversion,
                step.native_c8_native_fia_calls - native_fia_before,
                step.native_c8_legacy_fia_calls - legacy_fia_before,
                block_size,
            )
        raise
    _native_c8_record_layer_event(
        step,
        impl,
        state,
        conversion,
        step.native_c8_native_fia_calls - native_fia_before,
        step.native_c8_legacy_fia_calls - legacy_fia_before,
        block_size,
    )
    return output


def forward_packed_warmup(impl, query, key, value, metadata, output):
    import torch_npu

    ends = metadata.actual_seq_lengths_q
    if not ends:
        return output.zero_()
    count = ends[-1]
    result, _ = torch_npu.npu_fused_infer_attention_score(
        query=query[:count].contiguous(),
        key=key[:count].contiguous(),
        value=value[:count].contiguous(),
        num_heads=impl.num_heads,
        num_key_value_heads=impl.num_kv_heads,
        input_layout="TND",
        scale=impl.scale,
        actual_seq_lengths=ends,
        actual_seq_lengths_kv=ends,
        atten_mask=metadata.attn_mask,
        sparse_mode=3,
    )
    output[:count].copy_(result.reshape_as(query[:count]))
    output[count:].zero_()
    return output
