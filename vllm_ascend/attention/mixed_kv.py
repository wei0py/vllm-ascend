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
class MixedKVStep:
    request_ids: tuple[str, ...]
    formats: dict[str, tuple[str, bool]]
    decode_request_ids: tuple[str, ...] = ()
    plans: dict[tuple[int, int], list[FormatBatch]] = field(default_factory=dict)
    attention_layers: int = 0
    packed: PackedKVStep | None = None
    executed_formats: dict[str, int] | None = None
    converted_layers: int = 0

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


def read_packed_quantized(cache, units, offsets, precision, head_size):
    values, scales = _packed_views(cache)
    width = head_size // (2 if precision == "int4" else 1)
    packed = _read_packed_bytes(values[..., :width], units, offsets).view(torch.int8)
    return _dequantize(packed, scales[units[:, 0], offsets], precision)


def write_packed_quantized(cache, units, offsets, data, precision):
    values, scales = _packed_views(cache)
    quantized, scale = _quantize(data, precision)
    _write_packed_bytes(values, units, offsets, quantized.view(torch.uint8))
    scales[units[:, 0], offsets] = scale


def _run_packed_format(query, key, value, caches, plan: FormatBatch):
    kv = []
    for cache, activation in zip(caches, (key, value), strict=True):
        data = activation.index_select(0, plan.query_rows)
        if plan.precision == "bf16":
            write_packed_bf16(cache, plan.write_pages, plan.write_offsets, data)
            kv.append(read_packed_bf16(cache, plan.read_pages, plan.read_offsets))
        else:
            write_packed_quantized(cache, plan.write_pages, plan.write_offsets, data, plan.precision)
            kv.append(read_packed_quantized(cache, plan.read_pages, plan.read_offsets, plan.precision, data.shape[-1]))
    return query.index_select(0, plan.query_rows), *kv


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


def _run_format(query, key, value, caches, plan: FormatBatch):
    write_pages, write_offsets = plan.write_pages, plan.write_offsets
    new_keys = key.index_select(0, plan.query_rows)
    new_values = value.index_select(0, plan.query_rows)
    key_cache, value_cache = caches
    if plan.precision == "bf16":
        key_cache[write_pages, write_offsets] = new_keys
        value_cache[write_pages, write_offsets] = new_values
        keys = key_cache[plan.read_pages, plan.read_offsets]
        values = value_cache[plan.read_pages, plan.read_offsets]
    else:
        if plan.convert_rows.numel():
            old_pages = plan.read_pages.index_select(0, plan.convert_rows)
            old_offsets = plan.read_offsets.index_select(0, plan.convert_rows)
            for cache in caches:
                write_quantized(cache, old_pages, old_offsets, cache[old_pages, old_offsets], plan.precision)
        write_quantized(key_cache, write_pages, write_offsets, new_keys, plan.precision)
        write_quantized(value_cache, write_pages, write_offsets, new_values, plan.precision)
        keys = read_quantized(key_cache, plan.read_pages, plan.read_offsets, plan.precision)
        values = read_quantized(value_cache, plan.read_pages, plan.read_offsets, plan.precision)
    return query.index_select(0, plan.query_rows), keys, values


def forward_mixed_kv(impl, step, query, key, value, kv_cache, metadata, output):
    import torch_npu

    if key is None or value is None or len(kv_cache) != 2 or not metadata.causal:
        raise ValueError("Mixed KV requires causal attention with dedicated K and V.")
    caches = tuple(kv_cache)
    if step.packed is None and impl.use_bnsd_kv_cache:
        caches = tuple(cache.transpose(1, 2) for cache in caches)
    if any(cache.ndim != 4 or cache.stride(-1) != 1 for cache in caches):
        raise ValueError("Mixed KV requires four-dimensional ND cache tensors.")
    block_size = caches[0].shape[1]
    plan_key = (id(metadata), block_size)
    if plan_key not in step.plans:
        step.plans[plan_key] = _make_plan(step, metadata, block_size)
    packed_conversions = step.packed.conversions if step.packed is not None else None
    if packed_conversions is not None:
        units, offsets = packed_conversions
        target = units[:, : units_for_precision("int8", units.shape[1])]
        for cache in caches:
            write_packed_quantized(cache, target, offsets, read_packed_bf16(cache, units, offsets), "int8")
    converted = packed_conversions is not None
    for plan in step.plans[plan_key]:
        args = (query, key, value, caches, plan)
        if step.packed is None:
            q, k, v = _run_format(*args)
        else:
            q, k, v = _run_packed_format(*args)
        decode = plan.query_ends[-1] == len(plan.query_ends)
        result, _ = torch_npu.npu_fused_infer_attention_score(
            query=q,
            key=k,
            value=v,
            num_heads=impl.num_heads,
            num_key_value_heads=impl.num_kv_heads,
            input_layout="TND",
            scale=impl.scale,
            actual_seq_lengths=plan.query_ends,
            actual_seq_lengths_kv=plan.kv_ends,
            atten_mask=None if decode else metadata.attn_mask,
            sparse_mode=0 if decode else 3,
        )
        output.index_copy_(0, plan.query_rows, result.reshape_as(q))
        if step.executed_formats is not None:
            counts = step.executed_formats
            counts[plan.precision] = counts.get(plan.precision, 0) + 1
            converted |= step.packed is None and plan.convert_rows.numel() > 0
    if step.executed_formats is not None and converted:
        step.converted_layers += 1
    step.attention_layers += 1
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
