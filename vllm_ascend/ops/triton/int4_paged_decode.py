# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""INT4 paged decode attention with on-chip nibble unpack.

The CPU reference reads MixKV INT4 pages and computes GQA decode attention in
FP32. The Triton-Ascend kernel unpacks the same pages on chip and never writes
a restored BF16 history back to HBM.
"""

from __future__ import annotations

import torch

INT4_QMAX = 7
INT4_GROUP = 32
READ_TILE = 16
SUPPORTED_HEAD_SIZES = (64, 128, 256)
_FP32_TINY = 1.1754943508222875e-38

try:
    from vllm.triton_utils import HAS_TRITON, tl, triton
except ImportError:
    HAS_TRITON = False
    tl = None
    triton = None


def int4_page_views(cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Alias each BF16 token row as INT4 payload bytes and an FP32 scale."""
    width = cache.shape[-1]
    if cache.dtype != torch.bfloat16 or width < 4 or width % 4:
        raise ValueError("INT4 MixKV pages require BF16 rows and a head size aligned to four.")
    if cache.stride(-1) != 1:
        raise ValueError("INT4 MixKV pages require a contiguous head dimension.")
    raw = cache.view(torch.uint8)
    values = raw[..., : width // 2].view(torch.int8)
    scales = raw[..., width : width + 4].view(torch.float32)
    return values, scales


def pack_int4_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack signed INT4 codes. Even dim is the low nibble, odd dim is the high nibble."""
    if codes.shape[-1] % 2:
        raise ValueError("INT4 packing requires an even head size.")
    values = codes.to(torch.int32)
    packed = (values[..., 0::2] & 15) | ((values[..., 1::2] & 15) << 4)
    return packed.to(torch.int8)


def unpack_int4_codes(packed: torch.Tensor) -> torch.Tensor:
    """Decode packed INT4 bytes with the MixKV signed-nibble contract."""
    payload = packed.to(torch.int32)
    low = payload & 15
    low = torch.where(low > 7, low - 16, low)
    high = payload >> 4
    high = torch.where(high > 7, high - 16, high)
    return torch.stack((low, high), dim=-1).flatten(-2)


def dequantize_int4_rows(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Restore BF16 rows as ``bf16(fp32(code) * scale)``."""
    codes = unpack_int4_codes(packed).to(torch.float32)
    return (codes * scales.to(torch.float32)).to(torch.bfloat16)


def quantize_int4_rows(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-token per-head INT4 quantization used by MixKV."""
    values = data.float()
    scale = (values.abs().amax(dim=-1, keepdim=True) / INT4_QMAX).clamp_min(_FP32_TINY)
    quantized = (values / scale).round().clamp(-INT4_QMAX, INT4_QMAX)
    return pack_int4_codes(quantized), scale


def quantize_int4_group_rows(data: torch.Tensor, group_size: int = INT4_GROUP) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric INT4 with one scale per group along the head dimension."""
    if data.shape[-1] % group_size:
        raise ValueError("INT4 group quantization needs a head size divisible by the group size.")
    grouped = data.float().reshape(*data.shape[:-1], -1, group_size)
    scale = (grouped.abs().amax(dim=-1, keepdim=True) / INT4_QMAX).clamp_min(_FP32_TINY)
    quantized = (grouped / scale).round().clamp(-INT4_QMAX, INT4_QMAX)
    return pack_int4_codes(quantized.flatten(-2)), scale.squeeze(-1)


def quantize_int4_k_per_channel(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """K INT4 with one scale per KV head and channel, shared across tokens."""
    values = data.float()
    scale = (values.abs().amax(dim=0, keepdim=True) / INT4_QMAX).clamp_min(_FP32_TINY)
    quantized = (values / scale).round().clamp(-INT4_QMAX, INT4_QMAX)
    return pack_int4_codes(quantized), scale.squeeze(0)


def dequantize_int4_k_per_channel(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    codes = unpack_int4_codes(packed).to(torch.float32)
    return (codes * scales.to(torch.float32)).to(torch.bfloat16)


def dequantize_int4_group_rows(packed: torch.Tensor, scales: torch.Tensor, group_size: int = INT4_GROUP) -> torch.Tensor:
    """Restore BF16 rows from group-scaled INT4 codes."""
    codes = unpack_int4_codes(packed).to(torch.float32).reshape(*packed.shape[:-1], -1, group_size)
    return (codes * scales.to(torch.float32).unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


def write_int4_pages(
    cache: torch.Tensor,
    pages: torch.Tensor,
    offsets: torch.Tensor,
    data: torch.Tensor,
) -> None:
    """Write quantized INT4 payload and scales into BF16-allocated MixKV rows."""
    packed, scale = quantize_int4_rows(data)
    payload, scale_page = int4_page_views(cache)
    payload[pages, offsets] = packed
    scale_page[pages, offsets] = scale


def read_int4_pages(cache: torch.Tensor, pages: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Gather and restore INT4 pages to BF16 without changing the packed cache."""
    payload, scale_page = int4_page_views(cache)
    return dequantize_int4_rows(payload[pages, offsets], scale_page[pages, offsets])


def _as_long_cpu(values: torch.Tensor) -> torch.Tensor:
    return values.detach().to(device="cpu", dtype=torch.long)


def int4_paged_decode_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """CPU oracle: unpack INT4 pages and compute GQA decode attention in FP32.

    Args:
        query: BF16 or FP32 ``[batch, q_heads, dim]``.
        key_cache / value_cache: BF16 allocations ``[pages, block, kv_heads, dim]``
            whose rows store MixKV INT4 payload and FP32 scales.
        block_table: page IDs ``[batch, max_pages]``.
        seq_lens: visible KV length per request.
        softmax_scale: defaults to ``dim ** -0.5``.

    Returns:
        BF16 attention output with the same shape as ``query``.
    """
    if query.ndim != 3 or key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError("INT4 paged decode expects query [B, Hq, D] and caches [P, Block, Hkv, D].")
    batch, q_heads, dim = query.shape
    kv_heads = key_cache.shape[2]
    block_size = key_cache.shape[1]
    if q_heads % kv_heads:
        raise ValueError("Query heads must be a multiple of KV heads.")
    if key_cache.shape != value_cache.shape or key_cache.shape[-1] != dim:
        raise ValueError("Key and value caches must share the MixKV INT4 page shape.")
    if block_table.shape[0] < batch or seq_lens.numel() < batch:
        raise ValueError("Block table and sequence lengths must cover every query row.")

    scale = dim**-0.5 if softmax_scale is None else float(softmax_scale)
    group = q_heads // kv_heads
    table = _as_long_cpu(block_table)
    lengths = _as_long_cpu(seq_lens)
    outputs = []
    for row in range(batch):
        length = int(lengths[row])
        if length <= 0:
            raise ValueError("INT4 paged decode requires a positive KV length.")
        positions = torch.arange(length)
        pages = table[row, positions // block_size]
        offsets = positions % block_size
        key = read_int4_pages(key_cache, pages, offsets).float()
        value = read_int4_pages(value_cache, pages, offsets).float()
        grouped_query = query[row].float().reshape(kv_heads, group, dim)
        logits = torch.einsum("hgd,thd->hgt", grouped_query, key) * scale
        restored = torch.einsum("hgt,thd->hgd", logits.softmax(-1), value)
        outputs.append(restored.reshape(q_heads, dim))
    return torch.stack(outputs).to(dtype=torch.bfloat16)


def _kernel_available(query: torch.Tensor) -> bool:
    return bool(HAS_TRITON) and query.device.type == "npu"


def _validate_launch_inputs(query, key_cache, value_cache, block_table, seq_lens) -> tuple[int, int, int, int, int]:
    if query.dtype != torch.bfloat16:
        raise ValueError("Fused INT4 decode expects BF16 queries.")
    batch, q_heads, dim = query.shape
    pages, block_size, kv_heads, cache_dim = key_cache.shape
    if dim not in SUPPORTED_HEAD_SIZES or cache_dim != dim:
        raise ValueError("Fused INT4 decode supports head sizes 64, 128 and 256.")
    if block_size % READ_TILE:
        raise ValueError("Fused INT4 decode requires a page size divisible by 16.")
    if q_heads % kv_heads:
        raise ValueError("Query heads must be a multiple of KV heads.")
    if q_heads // kv_heads > 16:
        raise ValueError("Fused INT4 decode supports a GQA group of at most 16.")
    if value_cache.shape != key_cache.shape:
        raise ValueError("Key and value caches must share one page layout.")
    if query.stride(-1) != 1 or key_cache.stride(-1) != 1 or value_cache.stride(-1) != 1:
        raise ValueError("Fused INT4 decode requires a contiguous head dimension.")
    if block_table.ndim != 2 or block_table.stride(-1) != 1:
        raise ValueError("Block tables must be rank-2 with a contiguous inner axis.")
    if seq_lens.ndim != 1 or seq_lens.numel() < batch:
        raise ValueError("Sequence lengths must be a rank-1 tensor covering the batch.")
    return batch, q_heads, kv_heads, dim, block_size


if HAS_TRITON:

    @triton.jit
    def _restore_int4_tile(
        bytes_ptr,
        scale_ptr,
        rows,
        valid,
        HEAD_SIZE: tl.constexpr,
    ):
        cols = tl.arange(0, HEAD_SIZE)
        # Scale view starts at the first FP32 scale; BF16 row indices map with // 2.
        scale = tl.load(scale_ptr + rows // 2, valid, other=0)
        payload = bytes_ptr + rows[:, None] * 2
        packed = tl.load(payload + (cols // 2)[None, :], valid[:, None], other=0).to(tl.int32)
        shift = (cols % 2)[None, :] * 4
        nibble = (packed >> shift) & 15
        codes = ((nibble ^ 8) - 8).to(tl.float32)
        return codes * scale[:, None]

    @triton.jit(do_not_specialize=["batch"])
    def _int4_paged_decode_kernel(
        query_ptr,
        key_bytes_ptr,
        key_scale_ptr,
        value_bytes_ptr,
        value_scale_ptr,
        table_ptr,
        seq_lens_ptr,
        output_ptr,
        batch,
        softmax_scale,
        Q_HEADS: tl.constexpr,
        KV_HEADS: tl.constexpr,
        HEAD_SIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        TABLE_STRIDE: tl.constexpr,
        CACHE_PAGE_STRIDE: tl.constexpr,
        CACHE_TOKEN_STRIDE: tl.constexpr,
        CACHE_HEAD_STRIDE: tl.constexpr,
        QUERY_BATCH_STRIDE: tl.constexpr,
        QUERY_HEAD_STRIDE: tl.constexpr,
        OUTPUT_BATCH_STRIDE: tl.constexpr,
        OUTPUT_HEAD_STRIDE: tl.constexpr,
        TILE: tl.constexpr,
        GROUP: tl.constexpr,
    ):
        """Unpack each INT4 KV tile once and score the GQA group with tl.dot."""
        cols = tl.arange(0, HEAD_SIZE)
        token = tl.arange(0, TILE)
        # Cube tl.dot needs a 16-row query tile. Qwen3.5 GQA uses 4 rows.
        group = tl.arange(0, 16)
        live = group < GROUP
        tasks = batch * KV_HEADS
        for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
            req = task // KV_HEADS
            kv_head = task % KV_HEADS
            seq_len = tl.load(seq_lens_ptr + req)
            query = tl.load(
                query_ptr
                + req * QUERY_BATCH_STRIDE
                + (kv_head * GROUP + group)[:, None] * QUERY_HEAD_STRIDE
                + cols[None, :],
                mask=live[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            max_score = tl.full((16,), -float("inf"), dtype=tl.float32)
            denom = tl.zeros((16,), dtype=tl.float32)
            acc = tl.zeros((16, HEAD_SIZE), dtype=tl.float32)
            for start in range(0, seq_len, TILE):
                positions = start + token
                valid = positions < seq_len
                page = tl.load(
                    table_ptr + req * TABLE_STRIDE + positions // BLOCK_SIZE,
                    valid,
                    other=0,
                ).to(tl.int64)
                rows = page * CACHE_PAGE_STRIDE + (positions % BLOCK_SIZE) * CACHE_TOKEN_STRIDE
                rows += kv_head * CACHE_HEAD_STRIDE
                keys = _restore_int4_tile(key_bytes_ptr, key_scale_ptr, rows, valid, HEAD_SIZE).to(tl.bfloat16)
                scores = tl.dot(query, tl.trans(keys), out_dtype=tl.float32) * softmax_scale
                scores = tl.where(valid[None, :] & live[:, None], scores, -float("inf"))
                tile_max = tl.max(scores, axis=1)
                new_max = tl.maximum(max_score, tile_max)
                alpha = tl.exp(max_score - new_max)
                weights = tl.exp(scores - new_max[:, None])
                weights = tl.where(valid[None, :] & live[:, None], weights, 0.0)
                values = _restore_int4_tile(value_bytes_ptr, value_scale_ptr, rows, valid, HEAD_SIZE).to(tl.bfloat16)
                acc = acc * alpha[:, None] + tl.dot(weights.to(tl.bfloat16), values, out_dtype=tl.float32)
                denom = denom * alpha + tl.sum(weights, axis=1)
                max_score = new_max
            output = acc / denom[:, None]
            tl.store(
                output_ptr
                + req * OUTPUT_BATCH_STRIDE
                + (kv_head * GROUP + group)[:, None] * OUTPUT_HEAD_STRIDE
                + cols[None, :],
                output.to(tl.bfloat16),
                mask=live[:, None],
            )


def _launch_int4_kernel(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    batch, q_heads, kv_heads, dim, block_size = _validate_launch_inputs(
        query, key_cache, value_cache, block_table, seq_lens
    )
    key_bytes, key_scale = int4_page_views(key_cache)
    value_bytes, value_scale = int4_page_views(value_cache)
    output = query.new_empty(query.shape)
    init_device_properties_triton()
    tasks = batch * kv_heads
    _int4_paged_decode_kernel[(min(get_vectorcore_num(), tasks),)](
        query,
        key_bytes,
        key_scale,
        value_bytes,
        value_scale,
        block_table,
        seq_lens,
        output,
        batch,
        softmax_scale,
        q_heads,
        kv_heads,
        dim,
        block_size,
        block_table.stride(0),
        *key_cache.stride()[:3],
        *query.stride()[:2],
        *output.stride()[:2],
        READ_TILE,
        q_heads // kv_heads,
    )
    return output


def fused_int4_paged_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Host wrapper for fused INT4 paged decode.

    On NPU with Triton-Ascend the kernel unpacks INT4 tiles on chip. CPU and
    Triton-less environments use :func:`int4_paged_decode_attention`.
    """
    scale = query.shape[-1] ** -0.5 if softmax_scale is None else float(softmax_scale)
    if _kernel_available(query):
        return _launch_int4_kernel(query, key_cache, value_cache, block_table, seq_lens, scale)
    return int4_paged_decode_attention(query, key_cache, value_cache, block_table, seq_lens, scale)
