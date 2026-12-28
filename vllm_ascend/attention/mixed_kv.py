# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Request-scoped BF16 and INT8 pages for eager dense attention."""

from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cached_property
from itertools import accumulate

import torch


@dataclass
class FormatBatch:
    precision: str
    query_rows: torch.Tensor
    read_pages: torch.Tensor
    read_offsets: torch.Tensor
    convert_rows: torch.Tensor
    query_ends: list[int]
    kv_ends: list[int]


@dataclass
class PackedKVStep:
    addresses: torch.Tensor
    # Physical source planes and token offsets, before any new cache writes.
    conversions: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
    used_units: int
    used_pages: int
    kernel_block_size: int | None = None


@dataclass
class FixedDecodePlan:
    reordered_rows: torch.Tensor | None
    query_ends: list[int]
    kv_ends: list[int]
    write_positions: list[tuple[torch.Tensor, torch.Tensor]]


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
    decode_plans: dict[tuple[int, int], FixedDecodePlan] = field(default_factory=dict)
    fia_calls: int = 0

    @cached_property
    def uses_int8(self) -> bool:
        return any(precision == "int8" for precision, _ in self.formats.values())


active_mixed_kv_step: ContextVar[MixedKVStep | None] = ContextVar("active_mixed_kv_step", default=None)


def _page_views(cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Alias each BF16 token row as [INT8 data | FP32 scale | padding]."""
    width = cache.shape[-1]
    if cache.dtype != torch.bfloat16 or width < 4 or width % 4:
        raise ValueError("Mixed KV requires BF16 cache rows and a head size aligned to four.")
    raw = cache.view(torch.uint8)
    values = raw[..., :width].view(torch.int8)
    scales = raw[..., width : width + 4].view(torch.float32)
    return values, scales


def _quantize_int8(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    data = data.float()
    scale = (data.abs().amax(dim=-1, keepdim=True) / 127).clamp_min(torch.finfo(torch.float32).tiny)
    return (data / scale).round().clamp(-127, 127).to(torch.int8), scale


def write_int8(cache: torch.Tensor, pages: torch.Tensor, offsets: torch.Tensor, data: torch.Tensor) -> None:
    values, scales = _page_views(cache)
    quantized, scale = _quantize_int8(data)
    values[pages, offsets] = quantized
    scales[pages, offsets] = scale


def read_int8(cache: torch.Tensor, pages: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    values, scales = _page_views(cache)
    return (values[pages, offsets].float() * scales[pages, offsets]).to(cache.dtype)


def _read_int8_row(cache: torch.Tensor, pages: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    width = cache.shape[-1]
    rows = cache.view(torch.uint8)[..., : width + 4][pages, offsets]
    values = rows[..., :width].view(torch.int8)
    scales = rows[..., width:].view(torch.float32)
    return (values.float() * scales).to(cache.dtype)


def _indices(values: list[int] | list[tuple[int, int]], like: torch.Tensor) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.long, device="cpu").to(like.device, non_blocking=True)


def prepare_packed_kv_step(addresses: torch.Tensor, metadata, kernel_block_size: int | None = None) -> PackedKVStep:
    if metadata.page_updates:
        logical_ids = _indices(list(metadata.page_updates), addresses)
        placements = _indices(list(metadata.page_updates.values()), addresses)
        addresses.index_copy_(0, logical_ids, placements)
    conversions = None
    if metadata.downshifts:
        base, extra, lengths = zip(*metadata.downshifts, strict=True)
        total = sum(lengths)
        runs = _indices(list(lengths), addresses)
        base_units = torch.repeat_interleave(_indices(list(base), addresses), runs, output_size=total)
        extra_units = torch.repeat_interleave(_indices(list(extra), addresses), runs, output_size=total)
        starts = _indices([0, *accumulate(lengths[:-1])], addresses)
        offsets = torch.arange(total, device=addresses.device) - torch.repeat_interleave(
            starts, runs, output_size=total
        )
        conversions = (base_units, extra_units, offsets)
    return PackedKVStep(addresses, conversions, metadata.used_units, metadata.used_pages, kernel_block_size)


def _packed_views(cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return cache[..., :-4], cache[..., -4:].view(torch.float32)


def read_packed_bf16(cache, base, extra, offsets):
    payload, _ = _packed_views(cache)
    planes = torch.stack((payload[base, offsets], payload[extra, offsets]), dim=-1)
    return planes.view(torch.bfloat16).squeeze(-1)


def write_packed_bf16(cache, base, extra, offsets, data):
    payload, _ = _packed_views(cache)
    planes = data.contiguous().view(torch.uint8).reshape(*data.shape, 2)
    payload[base, offsets] = planes[..., 0].contiguous()
    payload[extra, offsets] = planes[..., 1].contiguous()


def read_packed_int8(cache, base, offsets):
    values, scales = _packed_views(cache)
    return (values.view(torch.int8)[base, offsets].float() * scales[base, offsets]).to(torch.bfloat16)


def write_packed_int8(cache, base, offsets, data):
    values, scales = _packed_views(cache)
    quantized, scale = _quantize_int8(data)
    values.view(torch.int8)[base, offsets] = quantized
    scales[base, offsets] = scale


def _run_packed_format(query, key, value, caches, slots, plan: FormatBatch, block_size: int, step: PackedKVStep):
    token_slots = slots.index_select(0, plan.query_rows).long()
    write_base, write_extra = step.addresses.index_select(0, token_slots // block_size).unbind(-1)
    read_base, read_extra = step.addresses.index_select(0, plan.read_pages).unbind(-1)
    write_offsets = token_slots % block_size

    kv = []
    for cache, activation in zip(caches, (key, value), strict=True):
        data = activation.index_select(0, plan.query_rows)
        if plan.precision == "bf16":
            write_packed_bf16(cache, write_base, write_extra, write_offsets, data)
            kv.append(read_packed_bf16(cache, read_base, read_extra, plan.read_offsets))
        else:
            write_packed_int8(cache, write_base, write_offsets, data)
            kv.append(read_packed_int8(cache, read_base, plan.read_offsets))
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
    for precision in ("bf16", "int8"):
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
        plans.append(
            FormatBatch(
                precision,
                _indices(query_rows, table),
                pages,
                offsets,
                _indices(conversions, table),
                list(accumulate(query_lens)),
                kv_ends,
            )
        )
    return plans


def _read_write_fixed(key, value, caches, plan: FormatBatch, write_pages, write_offsets, *, compact=False):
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
                write_int8(cache, old_pages, old_offsets, cache[old_pages, old_offsets])
        write_int8(key_cache, write_pages, write_offsets, key)
        write_int8(value_cache, write_pages, write_offsets, value)
        read = _read_int8_row if compact else read_int8
        keys = read(key_cache, plan.read_pages, plan.read_offsets)
        values = read(value_cache, plan.read_pages, plan.read_offsets)
    return keys, values


def _run_format(query, key, value, caches, slots, plan: FormatBatch, block_size: int):
    token_slots = slots.index_select(0, plan.query_rows).long()
    keys, values = _read_write_fixed(
        key.index_select(0, plan.query_rows),
        value.index_select(0, plan.query_rows),
        caches,
        plan,
        token_slots // block_size,
        token_slots % block_size,
    )
    return query.index_select(0, plan.query_rows), keys, values


def _make_fixed_decode_plan(formats: list[FormatBatch], slots: torch.Tensor, block_size: int) -> FixedDecodePlan:
    rows = torch.cat([plan.query_rows for plan in formats]) if len(formats) > 1 else None
    kv_ends = []
    positions = []
    for plan in formats:
        start = kv_ends[-1] if kv_ends else 0
        kv_ends.extend(start + end for end in plan.kv_ends)
        token_slots = slots.index_select(0, plan.query_rows).long()
        positions.append((token_slots // block_size, token_slots % block_size))
    return FixedDecodePlan(rows, list(range(1, len(kv_ends) + 1)), kv_ends, positions)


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


def _run_fixed_decode(impl, query, key, value, caches, formats, decode, output):
    rows = decode.reordered_rows
    count = len(decode.query_ends)
    if rows is None:
        q, k, v = (tensor[:count].contiguous() for tensor in (query, key, value))
    else:
        q, k, v = (tensor.index_select(0, rows) for tensor in (query, key, value))
    keys = []
    values = []
    start = 0
    for plan, (pages, offsets) in zip(formats, decode.write_positions, strict=True):
        end = start + len(plan.query_ends)
        k_part, v_part = _read_write_fixed(k[start:end], v[start:end], caches, plan, pages, offsets, compact=True)
        keys.append(k_part)
        values.append(v_part)
        start = end
    if rows is None:
        output[:count].copy_(_attention(impl, q, keys[0], values[0], decode.query_ends, decode.kv_ends, None))
    else:
        result = _attention(impl, q, torch.cat(keys), torch.cat(values), decode.query_ends, decode.kv_ends, None)
        output.index_copy_(0, rows, result)


def forward_mixed_kv(impl, step, query, key, value, kv_cache, metadata, output):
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
        plans = _make_plan(step, metadata, block_size)
        step.plans[plan_key] = plans
        if (
            step.optimize_decode
            and step.packed is None
            and plans
            and len(step.decode_request_ids) == len(step.request_ids)
            and all(plan.query_ends[-1] == len(plan.query_ends) for plan in plans)
        ):
            step.decode_plans[plan_key] = _make_fixed_decode_plan(plans, metadata.slot_mapping, block_size)
    plans = step.plans[plan_key]
    packed_conversions = step.packed.conversions if step.packed is not None else None
    if packed_conversions is not None:
        base, extra, offsets = packed_conversions
        for cache in caches:
            write_packed_int8(cache, base, offsets, read_packed_bf16(cache, base, extra, offsets))
    if (decode := step.decode_plans.get(plan_key)) is not None:
        _run_fixed_decode(impl, query, key, value, caches, plans, decode, output)
        fia_calls = 1
    else:
        for plan in plans:
            args = (query, key, value, caches, metadata.slot_mapping, plan, block_size)
            if step.packed is None:
                q, k, v = _run_format(*args)
            else:
                q, k, v = _run_packed_format(*args, step.packed)
            result = _attention(impl, q, k, v, plan.query_ends, plan.kv_ends, metadata.attn_mask)
            output.index_copy_(0, plan.query_rows, result)
        fia_calls = len(plans)
    if (counts := step.executed_formats) is not None:
        for plan in plans:
            counts[plan.precision] = counts.get(plan.precision, 0) + 1
        if packed_conversions is not None or (step.packed is None and any(plan.convert_rows.numel() for plan in plans)):
            step.converted_layers += 1
        step.fia_calls += fia_calls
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
