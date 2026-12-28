# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fused MixKV row preparation for eager attention."""

from vllm.triton_utils import tl, triton

# The descriptor header has one row per request, followed by the read tiles.
DESCRIPTOR_WIDTH = 5
READ_TILE = 16


@triton.jit
def _quantize_row(values, precision):
    limit = tl.where(precision == 1, 127.0, 7.0)
    data = values.to(tl.float32)
    scale = tl.maximum(tl.div_rn(tl.max(tl.abs(data), 0), limit), 1.1754943508222875e-38)
    quantized = tl.extra.cann.libdevice.nearbyint(tl.div_rn(data, scale))
    return tl.minimum(tl.maximum(quantized, -limit), limit), scale


@triton.jit
def _store_row(cache_ptr, row, values, cols, precision, HEAD_SIZE: tl.constexpr):
    if precision == 0:
        tl.store(cache_ptr + row + cols, values)
    else:
        quantized, scale = _quantize_row(values, precision)
        quantized = quantized.to(tl.int32)
        payload_ptr = (cache_ptr + row).to(tl.pointer_type(tl.int8))
        if precision == 1:
            tl.store(payload_ptr + cols, quantized.to(tl.int8))
        else:
            low, high = tl.split(quantized.reshape(HEAD_SIZE // 2, 2))
            packed = (low & 15) | (high << 4)
            tl.store(payload_ptr + tl.arange(0, HEAD_SIZE // 2), packed.to(tl.int8))
        scale_ptr = (payload_ptr + HEAD_SIZE).to(tl.pointer_type(tl.float32))
        tl.store(scale_ptr, scale)


@triton.jit
def _qdq_row(values, precision):
    if precision != 0:
        quantized, scale = _quantize_row(values, precision)
        values = (quantized.to(tl.int32).to(tl.float32) * scale).to(tl.bfloat16)
    return values


@triton.jit(do_not_specialize=["num_tasks"])
def _qdq_mixed_kv(
    key_ptr,
    value_ptr,
    keys_out_ptr,
    values_out_ptr,
    formats_ptr,
    num_tasks,
    HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    INPUT_TOKEN_STRIDE: tl.constexpr,
    INPUT_HEAD_STRIDE: tl.constexpr,
):
    cols = tl.arange(0, HEAD_SIZE)
    for task in range(tl.program_id(0), num_tasks, tl.num_programs(0)):
        token = task // HEADS
        head = task % HEADS
        precision = tl.load(formats_ptr + token)
        src = token * INPUT_TOKEN_STRIDE + head * INPUT_HEAD_STRIDE + cols
        dst = task * HEAD_SIZE + cols
        tl.store(keys_out_ptr + dst, _qdq_row(tl.load(key_ptr + src), precision))
        tl.store(values_out_ptr + dst, _qdq_row(tl.load(value_ptr + src), precision))


def quantize_dequantize_kv(key, value, row_formats):
    """Return contiguous BF16 current K/V rows with the requested QDQ applied."""
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

    tokens, heads, head_size = key.shape
    keys, values = key.new_empty((2, tokens, heads, head_size)).unbind(0)
    tasks = tokens * heads
    _qdq_mixed_kv[(min(get_vectorcore_num(), tasks),)](
        key, value, keys, values, row_formats, tasks, heads, head_size, *key.stride()[:2]
    )
    return keys, values


@triton.jit(do_not_specialize=["num_tasks"])
def _write_mixed_kv(
    key_ptr,
    value_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slots_ptr,
    descriptors_ptr,
    num_tasks,
    HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    INPUT_TOKEN_STRIDE: tl.constexpr,
    INPUT_HEAD_STRIDE: tl.constexpr,
    CACHE_PAGE_STRIDE: tl.constexpr,
    CACHE_TOKEN_STRIDE: tl.constexpr,
    CACHE_HEAD_STRIDE: tl.constexpr,
    DESC_WIDTH: tl.constexpr,
):
    cols = tl.arange(0, HEAD_SIZE)
    for task in range(tl.program_id(0), num_tasks, tl.num_programs(0)):
        request = task // HEADS
        head = task % HEADS
        slot = tl.load(slots_ptr + request).to(tl.int64)
        precision = tl.load(descriptors_ptr + request * DESC_WIDTH + 4)
        row = slot // BLOCK_SIZE * CACHE_PAGE_STRIDE + slot % BLOCK_SIZE * CACHE_TOKEN_STRIDE
        row += head * CACHE_HEAD_STRIDE
        src = request * INPUT_TOKEN_STRIDE + head * INPUT_HEAD_STRIDE + cols
        _store_row(key_cache_ptr, row, tl.load(key_ptr + src), cols, precision, HEAD_SIZE)
        _store_row(value_cache_ptr, row, tl.load(value_ptr + src), cols, precision, HEAD_SIZE)


@triton.jit
def _restore_rows(cache_ptr, rows, valid, precision, HEAD_SIZE: tl.constexpr, TILE: tl.constexpr):
    cols = tl.arange(0, HEAD_SIZE)
    if precision == 0:
        result = tl.load(cache_ptr + rows[:, None] + cols[None, :], valid[:, None], other=0)
    else:
        payload_ptr = cache_ptr.to(tl.pointer_type(tl.int8)) + rows * 2
        scale_ptr = (payload_ptr + HEAD_SIZE).to(tl.pointer_type(tl.float32))
        scale = tl.load(scale_ptr, valid, other=0)
        if precision == 1:
            codes = tl.load(payload_ptr[:, None] + cols[None, :], valid[:, None], other=0).to(tl.float32)
        else:
            packed_cols = tl.arange(0, HEAD_SIZE // 2)
            packed = tl.load(payload_ptr[:, None] + packed_cols[None, :], valid[:, None], other=0).to(tl.int32)
            low = ((packed & 15) ^ 8) - 8
            high = packed >> 4
            codes = tl.join(low, high).reshape(TILE, HEAD_SIZE).to(tl.float32)
        result = (codes * scale[:, None]).to(tl.bfloat16)
    return result


@triton.jit(do_not_specialize=["num_tasks", "num_requests"])
def _gather_mixed_kv(
    key_cache_ptr,
    value_cache_ptr,
    table_ptr,
    descriptors_ptr,
    keys_out_ptr,
    values_out_ptr,
    num_requests,
    num_tasks,
    HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    CACHE_PAGE_STRIDE: tl.constexpr,
    CACHE_TOKEN_STRIDE: tl.constexpr,
    CACHE_HEAD_STRIDE: tl.constexpr,
    TILE: tl.constexpr,
    DESC_WIDTH: tl.constexpr,
):
    token = tl.arange(0, TILE)
    cols = tl.arange(0, HEAD_SIZE)
    for task in range(tl.program_id(0), num_tasks, tl.num_programs(0)):
        tile = task // HEADS
        head = task % HEADS
        descriptor = descriptors_ptr + (num_requests + tile) * DESC_WIDTH
        request = tl.load(descriptor)
        start = tl.load(descriptor + 1)
        valid = token < tl.load(descriptor + 2)
        out_start = tl.load(descriptor + 3)
        precision = tl.load(descriptor + 4)
        # READ_TILE divides the cache page, so the tile needs one block ID.
        page = tl.load(table_ptr + request * TABLE_STRIDE + start // BLOCK_SIZE).to(tl.int64)
        row = page * CACHE_PAGE_STRIDE + (start % BLOCK_SIZE + token) * CACHE_TOKEN_STRIDE
        row += head * CACHE_HEAD_STRIDE
        dest = ((out_start + token) * HEADS + head)[:, None] * HEAD_SIZE + cols[None, :]
        keys = _restore_rows(key_cache_ptr, row, valid, precision, HEAD_SIZE, TILE)
        tl.store(keys_out_ptr + dest, keys, valid[:, None])
        values = _restore_rows(value_cache_ptr, row, valid, precision, HEAD_SIZE, TILE)
        tl.store(values_out_ptr + dest, values, valid[:, None])


def write_and_gather_decode_kv(key, value, caches, table, slots, descriptors, kv_tokens, num_requests):
    """Update fixed pages and produce contiguous BF16 TND in request order."""
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

    heads, head_size = key.shape[1:]
    key_cache, value_cache = caches
    output_shape = (kv_tokens, heads, head_size)
    keys, values = key.new_empty((2, *output_shape)).unbind(0)
    programs = get_vectorcore_num()
    cache_args = (heads, head_size, key_cache.shape[1])
    cache_strides = key_cache.stride()[:3]
    write_tasks = num_requests * heads
    _write_mixed_kv[(min(programs, write_tasks),)](
        key,
        value,
        key_cache,
        value_cache,
        slots,
        descriptors,
        write_tasks,
        *cache_args,
        *key.stride()[:2],
        *cache_strides,
        DESCRIPTOR_WIDTH,
    )
    read_tasks = (descriptors.shape[0] - num_requests) * heads
    _gather_mixed_kv[(min(programs, read_tasks),)](
        key_cache,
        value_cache,
        table,
        descriptors,
        keys,
        values,
        num_requests,
        read_tasks,
        *cache_args,
        table.stride(0),
        *cache_strides,
        READ_TILE,
        DESCRIPTOR_WIDTH,
    )
    return keys, values
