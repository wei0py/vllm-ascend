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


WRITE_CODE_TOLERANCE = 1
WRITE_MISMATCH_RATIO = 0.001
WRITE_SCALE_ULPS = 8


def _scale_ulp_limit(expected):
    scale = expected.float().abs().clamp_min(torch.finfo(torch.float32).tiny)
    return WRITE_SCALE_ULPS * torch.finfo(torch.float32).eps * scale


def _unpacked_codes(codes, precision):
    if precision != "int4":
        return codes.to(torch.int16)
    packed = codes.to(torch.int16)
    low = packed & 15
    high = (packed >> 4) & 15
    low = torch.where(low > 7, low - 16, low)
    high = torch.where(high > 7, high - 16, high)
    return torch.stack((low, high), dim=-1).flatten(-2)


def quantized_write_stats(actual_codes, expected_codes, actual_scales, expected_scales, precision="int8"):
    """Score one quantized write. A one-code tie and a few scale ULPs stay inside the gate."""
    actual_codes = _unpacked_codes(actual_codes, precision)
    expected_codes = _unpacked_codes(expected_codes, precision)
    code_delta = (actual_codes - expected_codes).abs()
    mismatch = code_delta > 0
    scale_delta = (actual_scales.float() - expected_scales.float()).abs()
    scale_bad = scale_delta > _scale_ulp_limit(expected_scales)
    numel = max(int(code_delta.numel()), 1)
    stats = {
        "max_code_delta": int(code_delta.max().item()) if code_delta.numel() else 0,
        "code_mismatch": int(mismatch.sum().item()),
        "code_mismatch_ratio": float(mismatch.sum().item()) / numel,
        "scale_mismatch": int(scale_bad.sum().item()),
        "max_scale_delta": float(scale_delta.max().item()) if scale_delta.numel() else 0.0,
    }
    stats["within_tolerance"] = (
        stats["max_code_delta"] <= WRITE_CODE_TOLERANCE
        and stats["code_mismatch_ratio"] <= WRITE_MISMATCH_RATIO
        and stats["scale_mismatch"] == 0
    )
    return stats


def _verify_fused_write(key, value, caches, plan):
    """Compare every write batch, then fail once with the collected mismatches."""
    count = len(plan.query_ends)
    failures = []
    for batch in plan.writes:
        rows = batch.query_rows
        for name, data, cache in zip(("K", "V"), (key, value), caches, strict=True):
            data = data[:count] if rows is None else data.index_select(0, rows)
            pages, offsets = batch.pages, batch.offsets
            if batch.precision == "bf16":
                if not torch.equal(cache[pages, offsets].view(torch.int16), data.view(torch.int16)):
                    failures.append(f"{name} {batch.precision}")
                continue
            payload, scale_page = _page_views(cache, batch.precision)
            codes, scales = _quantize(data, batch.precision)
            stats = quantized_write_stats(
                payload[pages, offsets], codes, scale_page[pages, offsets], scales, batch.precision
            )
            if not stats["within_tolerance"]:
                actual = _unpacked_codes(payload[pages, offsets], batch.precision)
                expected = _unpacked_codes(codes, batch.precision)
                mismatch = actual != expected
                first = int(mismatch.reshape(-1).nonzero()[0].item()) if bool(mismatch.any()) else -1
                scaled = data.float() / scales.float().clamp_min(torch.finfo(torch.float32).tiny)
                # Measure distance to the nearest half-integer only at code mismatches.
                # A matching code elsewhere in the batch may also be a perfect tie.
                distance = (0.5 - (scaled - scaled.round()).abs()).abs()
                max_distance = torch.where(mismatch, distance, 0.0).max().item() if first >= 0 else None
                failures.append(
                    f"{name} {batch.precision}, max_code_delta={stats['max_code_delta']}, "
                    f"code_mismatch={stats['code_mismatch']}, "
                    f"code_mismatch_ratio={stats['code_mismatch_ratio']:.6f}, "
                    f"scale_mismatch={stats['scale_mismatch']}, first_mismatch={first}, "
                    f"max_mismatch_distance_to_half={max_distance}, max_scale_delta={stats['max_scale_delta']}"
                )
    if failures:
        raise RuntimeError("Fused MixKV write differs from the reference before FIA (" + "; ".join(failures) + ").")


def _record_attention(step, precisions, fia_calls, *, converted=False, fused=False):
    if (counts := step.executed_formats) is not None:
        for precision in precisions:
            counts[precision] = counts.get(precision, 0) + 1
        step.converted_layers += int(converted)
        step.fia_calls += fia_calls
        step.fused_kv_layers += int(fused)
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
    if (
        step.fuse_decode_kv
        and step.packed is None
        and len(step.decode_request_ids) == len(step.request_ids)
        and _fused_decode_layout(key, value, caches, metadata)
    ):
        from vllm_ascend.ops.triton.mixed_kv_decode import decode_read_tile, gather_decode_kv

        if plan_key not in step.fused_decode_plans:
            step.fused_decode_plans[plan_key] = _make_fused_decode_plan(
                step, metadata, block_size, decode_read_tile(block_size)
            )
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
