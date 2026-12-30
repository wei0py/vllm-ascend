# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Request-scoped BF16, INT8 and INT4 pages for eager dense attention."""

from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cached_property
from itertools import accumulate

import torch

from vllm_ascend.core.mixed_kv_arena import STORAGE_PRECISIONS, units_for_precision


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


@dataclass
class MixedKVStep:
    request_ids: tuple[str, ...]
    formats: dict[str, tuple[str, bool]]
    decode_request_ids: tuple[str, ...] = ()
    plans: dict[tuple[int, int], list[FormatBatch]] = field(default_factory=dict)
    attention_layers: int = 0
    packed: PackedKVStep | None = None
    executed_formats: dict[str, int] | None = None
    converted_layers: int = 0
    optimize_decode: bool = False
    decode_plans: dict[tuple[int, int], DecodePlan] = field(default_factory=dict)
    fia_calls: int = 0
    fuse_decode_kv: bool = False
    fuse_decode_kv_write: bool = False
    fused_decode_plans: dict[tuple[int, int], FusedDecodePlan | None] = field(default_factory=dict)
    fused_kv_layers: int = 0
    fused_kv_write_layers: int = 0
    verify_fused_decode_kv: bool = False
    verified_fused_kv_layers: int = 0
    paged_qdq: bool = False
    paged_qdq_plans: dict[tuple[int, int], PagedQDQPlan] = field(default_factory=dict)
    paged_qdq_layers: int = 0
    fused_qdq_layers: int = 0
    native_c8_plans: dict[tuple[int, int], "NativeC8Plan | None"] = field(default_factory=dict)
    native_c8_layers: int = 0
    native_c8_decode_layers: int = 0
    native_c8_history_gathers: int = 0
    native_c8_fast: bool = False

    @cached_property
    def uses_quantized_kv(self) -> bool:
        return any(precision != "bf16" for precision, _ in self.formats.values())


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
    scale = (data.abs().amax(dim=-1, keepdim=True) / limit).clamp_min(torch.finfo(torch.float32).tiny)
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


def _make_plan(step: MixedKVStep, metadata, block_size: int) -> list[FormatBatch]:
    query_ends = metadata.actual_seq_lengths_q
    seq_lens = metadata.seq_lens_list
    if len(query_ends) != len(step.request_ids) or len(seq_lens) != len(step.request_ids):
        raise RuntimeError("Mixed KV requires one unpadded metadata row per request.")
    table = metadata.block_tables
    kernel_size = step.packed.kernel_block_size if step.packed is not None else None
    kernel_size = kernel_size or block_size
    kernel_blocks_per_page = block_size // kernel_size
    query_starts = [0, *query_ends[:-1]]
    plans = []
    for precision in STORAGE_PRECISIONS:
        request_rows = []
        query_rows = []
        conversions = []
        query_lens = []
        kv_lens = []
        kv_start = 0
        for row, request_id in enumerate(step.request_ids):
            effective, convert = step.formats[request_id]
            if effective != precision:
                continue
            start, end, kv_len = query_starts[row], query_ends[row], seq_lens[row]
            query_len = end - start
            old_len = kv_len - query_len
            if query_len <= 0 or old_len < 0:
                raise RuntimeError("Mixed KV received inconsistent query and context lengths.")
            if convert:
                conversions.extend(range(kv_start, kv_start + old_len))
            query_rows.extend(range(start, end))
            request_rows.append(row)
            query_lens.append(query_len)
            kv_lens.append(kv_len)
            kv_start += kv_len
        if not query_rows:
            continue

        kv_ends = list(accumulate(kv_lens))
        repeats = _indices(kv_lens, table)
        row_ids = torch.repeat_interleave(_indices(request_rows, table), repeats, output_size=kv_start)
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
    rows = torch.cat([plan.query_rows for plan in formats]) if len(formats) > 1 else None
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
    return FusedDecodePlan(descriptors, request_order, row_order, query_ends, kv_ends, tuple(precisions), writes)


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
            if not torch.equal(output[start:end].view(torch.int16), expected.view(torch.int16)):
                raise RuntimeError(
                    f"Fused MixKV {name} differs from the reference before FIA "
                    f"(request row {row}, {precision}, {length} KV tokens)."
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
):
    if (counts := step.executed_formats) is not None:
        for precision in precisions:
            counts[precision] = counts.get(precision, 0) + 1
        step.converted_layers += int(converted)
        step.fia_calls += fia_calls
        step.fused_kv_layers += int(fused)
        step.native_c8_layers += int(native_c8)
        step.native_c8_decode_layers += int(native_c8_decode)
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


_NATIVE_C8_LAYOUTS: dict[str, str] = {}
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


def _native_c8_config_enabled(impl) -> bool:
    config = getattr(getattr(impl, "vllm_config", None), "additional_config", None) or {}
    mixed = config.get("mixed_kv_cache_config") or {}
    return bool(mixed.get("native_int8_decode", False))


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


def prewarm_native_c8_layers(layers, max_num_reqs: int = 1, max_num_tokens: int = 2048) -> None:
    """Allocate sidecar INT8 pages and warm one-time native path kernels."""
    warmed_calibration = False
    warmed_decode = False
    warmed_prefill = False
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


def _native_c8_scales(impl, key_rows: torch.Tensor, value_rows: torch.Tensor) -> NativeC8Scales | None:
    scales = getattr(impl, "_native_c8_scales", None)
    if scales is not None:
        return scales
    heads = impl.num_kv_heads
    head_size = impl.head_size
    if key_rows.ndim != 3 or tuple(key_rows.shape[1:]) != (heads, head_size):
        return None
    if value_rows.shape != key_rows.shape:
        return None

    def calibrate(data: torch.Tensor):
        amax = data.reshape(-1, heads, head_size).float().abs().amax(dim=0, keepdim=True)
        scale = (amax * (1.25 / 127.0)).clamp_min(torch.finfo(torch.float32).tiny).to(torch.bfloat16)
        scale = scale.contiguous()
        inv = scale.reciprocal().reshape(heads, head_size).contiguous()
        offset = torch.zeros((heads, head_size), dtype=torch.bfloat16, device=data.device)
        antiquant = scale.view(1, heads, 1, head_size).contiguous()
        return scale, inv, offset, antiquant

    k_scale, k_inv, k_offset, k_aq = calibrate(key_rows)
    v_scale, v_inv, v_offset, v_aq = calibrate(value_rows)
    scales = NativeC8Scales(k_scale, v_scale, k_inv, v_inv, k_offset, v_offset, k_aq, v_aq)
    impl._native_c8_scales = scales
    return scales


def _native_c8_plan(step, metadata, block_size: int, kernel_block_size: int):
    """Build the pure-INT8 query, write and kernel-page plan for one step."""
    count = len(step.request_ids)
    query_ends = metadata.actual_seq_lengths_q
    seq_lens = metadata.seq_lens_list
    if len(query_ends) != count or len(seq_lens) != count or not count:
        return None
    query_starts = [0, *query_ends[:-1]]
    rows: list[int] = []
    query_lens: list[int] = []
    query_spans: list[tuple[int, int]] = []
    for row, request_id in enumerate(step.request_ids):
        precision, convert = step.formats[request_id]
        if precision != "int8" or convert:
            return None
        start, end = query_starts[row], query_ends[row]
        query_len = end - start
        kv_len = seq_lens[row]
        if query_len <= 0 or kv_len < query_len:
            return None
        rows.extend(range(start, end))
        query_lens.append(query_len)
        query_spans.append((start, end))
    if not rows:
        return None
    table = metadata.block_tables
    row_ids = _indices(rows, table)
    write_slots = metadata.slot_mapping.index_select(0, row_ids).long()
    decode = all(length == 1 for length in query_lens) and len(step.decode_request_ids) == count
    kernel_table = None
    if decode:
        max_kernel = max((int(length) + kernel_block_size - 1) // kernel_block_size for length in seq_lens)
        kernel_table = table[:count, :max_kernel].to(dtype=torch.int32).contiguous()
    return NativeC8Plan(
        row_ids,
        list(accumulate(query_lens)),
        list(accumulate(seq_lens)),
        write_slots,
        kernel_table,
        list(seq_lens),
        decode,
        rows == list(range(len(rows))),
        query_spans,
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

def _native_c8_dequant_decode_kv(
    plan: NativeC8Plan,
    pages,
    metadata,
    block_size: int,
    scales: NativeC8Scales,
):
    """Expand native INT8 ND pages to BF16 TND only for prefill/chunked steps."""
    table = metadata.block_tables
    rows = []
    for row, length in enumerate(plan.seq_lens):
        positions = torch.arange(int(length), device=table.device)
        logical_pages = table[row, positions // block_size].long()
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


def _write_bf16_prefill_cache(caches, plan: NativeC8Plan, key_rows: torch.Tensor, value_rows: torch.Tensor) -> None:
    import torch_npu

    if plan.write_slots_i32 is None:
        plan.write_slots_i32 = plan.write_slots.to(torch.int32).contiguous()
    torch_npu.npu_scatter_pa_kv_cache(
        key=key_rows,
        value=value_rows,
        key_cache=caches[0],
        value_cache=caches[1],
        slot_mapping=plan.write_slots_i32,
        cache_mode="Norm",
    )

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
        atten_mask=mask,
        sparse_mode=3,
    )
    return result


def _make_c8_prefill_plan(plan: NativeC8Plan, metadata) -> NativeC8PrefillPlan:
    count = len(plan.query_spans)
    table = metadata.block_tables[:count].to(dtype=torch.int32).contiguous()
    decode_requests = [i for i, (start, end) in enumerate(plan.query_spans) if end - start == 1]
    prefill_requests = [i for i, (start, end) in enumerate(plan.query_spans) if end - start > 1]
    prefill = NativeC8PrefillPlan(prefixed=True)
    if decode_requests:
        decode_row_ids = [plan.query_spans[i][0] for i in decode_requests]
        prefill.decode_rows = _indices(decode_row_ids, table)
        request_rows = _indices(decode_requests, table)
        prefill.decode_block_table = table.index_select(0, request_rows)
        prefill.decode_seq_lens = [plan.seq_lens[i] for i in decode_requests]
        prefill.decode_start = decode_row_ids[0]
        prefill.decode_contiguous = decode_row_ids == list(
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
        prefill.prefill_identity_rows = row_ids == list(range(len(row_ids)))
        prefill.prefill_start = row_ids[0]
        prefill.prefill_contiguous = row_ids == list(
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
        elif prefill.prefill_identity_rows:
            prefill_query = query_rows[:row_count] if plan.identity_rows else query[:row_count]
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
        elif prefill.prefill_identity_rows and plan.identity_rows:
            output[:row_count].copy_(result)
        else:
            output.index_copy_(0, prefill.prefill_rows, result)
        calls += 1
    return calls

def _forward_native_c8(impl, step, query, key, value, caches, metadata, output, plan_key, block_size):
    pages = getattr(impl, "_native_c8_pages_cache", None)
    kernel_block_size = getattr(impl, "_native_c8_kernel_block_size", None)
    if pages is None or kernel_block_size is None:
        pages_info = _native_c8_pages(impl, caches, block_size, impl.num_kv_heads, impl.head_size)
        if pages_info is None:
            return None
        pages, kernel_block_size = pages_info
        impl._native_c8_kernel_block_size = kernel_block_size
    if plan_key not in step.native_c8_plans:
        step.native_c8_plans[plan_key] = _native_c8_plan(
            step, metadata, block_size, kernel_block_size
        )
    plan = step.native_c8_plans[plan_key]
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
    _native_c8_write(impl, plan, key_rows, value_rows, pages, scales)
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
        _record_attention(step, ("int8",), 1, native_c8=True, native_c8_decode=True)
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
        _record_attention(step, ("int8",), calls, native_c8=True)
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
    _record_attention(step, ("int8",), 1, native_c8=True)
    return output


def _native_c8_to_legacy(impl, step, caches, metadata, block_size: int) -> None:
    """Convert resident native INT8 pages back to the legacy BF16-row layout.

    This is only used if a request first cached as native INT8 later shares a
    batch with another format.  The legacy path can then run unchanged.
    """
    pages_info = _native_c8_pages(impl, caches, block_size, impl.num_kv_heads, impl.head_size)
    scales = getattr(impl, "_native_c8_scales", None)
    if pages_info is None or scales is None:
        raise RuntimeError("Native INT8 request cannot fall back to the legacy layout without calibrated pages.")
    pages, _ = pages_info
    query_ends = metadata.actual_seq_lengths_q
    seq_lens = metadata.seq_lens_list
    query_starts = [0, *query_ends[:-1]]
    table = metadata.block_tables
    heads = impl.num_kv_heads
    head_size = impl.head_size
    raw_keys = pages[0].reshape(-1, heads * head_size)
    raw_values = pages[1].reshape(-1, heads * head_size)
    for row, request_id in enumerate(step.request_ids):
        if _NATIVE_C8_LAYOUTS.get(request_id) != "native":
            continue
        query_len = query_ends[row] - query_starts[row]
        history_len = int(seq_lens[row]) - query_len
        if history_len > 0:
            positions = torch.arange(history_len, device=table.device)
            logical_pages = table[row, positions // block_size].long()
            offsets = positions % block_size
            flat_rows = logical_pages * block_size + offsets
            keys = raw_keys.index_select(0, flat_rows).reshape(-1, heads, head_size).float()
            values = raw_values.index_select(0, flat_rows).reshape(-1, heads, head_size).float()
            keys = (keys * scales.k_scale).to(torch.bfloat16)
            values = (values * scales.v_scale).to(torch.bfloat16)
            write_quantized(caches[0], logical_pages, offsets, keys, "int8")
            write_quantized(caches[1], logical_pages, offsets, values, "int8")
        _NATIVE_C8_LAYOUTS[request_id] = "legacy"


def _native_c8_try_dispatch(impl, step, query, key, value, caches, metadata, output, block_size, plan_key):
    """Route pure-INT8 batches to calibrated native ND pages before legacy gather."""
    if step.native_c8_fast:
        return _forward_native_c8(impl, step, query, key, value, caches, metadata, output, plan_key, block_size)
    if not _native_c8_config_enabled(impl) or step.packed is not None or impl.use_bnsd_kv_cache:
        return None
    if key is None or value is None:
        # Calibration is required before the first write.  A step without K/V
        # cannot initialize scales, so keep the legacy path.
        return None
    int8_requests = [request_id for request_id in step.request_ids if step.formats[request_id][0] == "int8"]
    if not int8_requests:
        return None
    pure_native = len(int8_requests) == len(step.request_ids) and all(
        not step.formats[request_id][1] for request_id in int8_requests
    )
    if not pure_native:
        if any(_NATIVE_C8_LAYOUTS.get(request_id) == "native" for request_id in int8_requests):
            _native_c8_to_legacy(impl, step, caches, metadata, block_size)
        for request_id in int8_requests:
            _NATIVE_C8_LAYOUTS.setdefault(request_id, "legacy")
        return None
    if any(_NATIVE_C8_LAYOUTS.get(request_id) == "legacy" for request_id in int8_requests):
        return None
    if block_size != 128:
        return None
    result = _forward_native_c8(impl, step, query, key, value, caches, metadata, output, plan_key, block_size)
    if result is not None:
        for request_id in int8_requests:
            _NATIVE_C8_LAYOUTS[request_id] = "native"
        step.native_c8_fast = True
    elif any(_NATIVE_C8_LAYOUTS.get(request_id) == "native" for request_id in int8_requests):
        _native_c8_to_legacy(impl, step, caches, metadata, block_size)
    return result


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
    native_result = _native_c8_try_dispatch(
        impl, step, query, key, value, caches, metadata, output, block_size, plan_key
    )
    if native_result is not None:
        return native_result
    if (
        step.fuse_decode_kv
        and step.packed is None
        and len(step.decode_request_ids) == len(step.request_ids)
        and _fused_decode_layout(key, value, caches, metadata)
    ):
        from vllm_ascend.ops.triton.mixed_kv_decode import READ_TILE, gather_decode_kv

        if plan_key not in step.fused_decode_plans:
            step.fused_decode_plans[plan_key] = _make_fused_decode_plan(step, metadata, block_size, READ_TILE)
        if (fused := step.fused_decode_plans[plan_key]) is not None:
            count = len(fused.query_ends)
            if not step.fuse_decode_kv_write:
                _write_fused_decode(key, value, caches, fused)
            keys, values = gather_decode_kv(
                caches,
                tuple(_page_views(cache, "int8") for cache in caches),
                metadata.block_tables,
                fused.descriptors,
                fused.kv_ends[-1],
                current_kv=(key, value) if step.fuse_decode_kv_write else None,
                slots=metadata.slot_mapping if step.fuse_decode_kv_write else None,
            )
            if step.verify_fused_decode_kv:
                if step.fuse_decode_kv_write:
                    _verify_fused_write(key, value, caches, fused)
                _verify_fused_gather(step, metadata, caches, (keys, values), block_size, fused)
                step.verified_fused_kv_layers += 1
            rows = fused.reordered_rows
            q = query[:count].contiguous() if rows is None else query.index_select(0, rows)
            result = _attention(impl, q, keys, values, fused.query_ends, fused.kv_ends, None)
            if rows is None:
                output[:count].copy_(result)
            else:
                output.index_copy_(0, rows, result)
            if step.executed_formats is not None:
                step.fused_kv_write_layers += int(step.fuse_decode_kv_write)
            _record_attention(step, fused.precisions, 1, fused=True)
            return output
    if plan_key not in step.plans:
        plans = _make_plan(step, metadata, block_size)
        step.plans[plan_key] = plans
        if (
            step.optimize_decode
            and plans
            and len(step.decode_request_ids) == len(step.request_ids)
            and all(plan.query_ends[-1] == len(plan.query_ends) for plan in plans)
        ):
            step.decode_plans[plan_key] = _make_decode_plan(plans)
    plans = step.plans[plan_key]
    packed_conversions = step.packed.conversions if step.packed is not None else None
    if packed_conversions is not None:
        units, offsets = packed_conversions
        target = units[:, : units_for_precision("int8", units.shape[1])]
        for cache in caches:
            write_packed_quantized(cache, target, offsets, read_packed_bf16(cache, units, offsets), "int8")
    read_write = _read_write_fixed if step.packed is None else _read_write_packed
    if (decode := step.decode_plans.get(plan_key)) is not None:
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
    converted = packed_conversions is not None or (
        step.packed is None and any(plan.convert_rows.numel() for plan in plans)
    )
    _record_attention(step, (plan.precision for plan in plans), fia_calls, converted=converted)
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
