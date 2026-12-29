# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fused MixKV row preparation for eager attention."""

from vllm.triton_utils import tl, triton

DESCRIPTOR_WIDTH = 6
READ_TILE = 16
WIDE_READ_TILE = 32


def decode_read_tile(block_size: int) -> int:
    """Use a 32-token history tile when the page size allows it."""
    return WIDE_READ_TILE if block_size % WIDE_READ_TILE == 0 else READ_TILE


@triton.jit
def _quantize_row(values, precision):
    limit = tl.where(precision == 1, 127.0, 7.0)
    data = values.to(tl.float32)
    amax = tl.max(tl.abs(data), 0)
    # INT8 matched amax * (1/127). INT4 still mismatched the PyTorch reference, which divides by 7.
    scale = tl.where(precision == 1, amax * (1.0 / 127.0), amax / 7.0)
    scale = tl.maximum(scale, 1.1754943508222875e-38)
    quantized = tl.extra.cann.libdevice.nearbyint(tl.div_rn(data, scale))
    return tl.minimum(tl.maximum(quantized, -limit), limit), scale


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


@triton.jit
def _restore_rows(cache_ptr, bytes_ptr, scale_ptr, rows, valid, precision, HEAD_SIZE: tl.constexpr):
    cols = tl.arange(0, HEAD_SIZE)
    if precision == 0:
        result = tl.load(cache_ptr + rows[:, None] + cols[None, :], valid[:, None], other=0)
    else:
        # Each pointer is passed as a typed PyTorch view of the cache. The
        # scale view starts at the first scale, with strides in FP32 elements.
        scale = tl.load(scale_ptr + rows // 2, valid, other=0)
        payload = bytes_ptr + rows[:, None] * 2
        if precision == 1:
            codes = tl.load(payload + cols[None, :], valid[:, None], other=0).to(tl.float32)
        else:
            packed = tl.load(payload + (cols // 2)[None, :], valid[:, None], other=0).to(tl.int32)
            shift = (cols % 2)[None, :] * 4
            nibble = (packed >> shift) & 15
            codes = ((nibble ^ 8) - 8).to(tl.float32)
        result = (codes * scale[:, None]).to(tl.bfloat16)
    return result


@triton.jit
def _append_current(cache_ptr, bytes_ptr, scale_ptr, row, values, precision, HEAD_SIZE: tl.constexpr):
    cols = tl.arange(0, HEAD_SIZE)
    if precision == 0:
        tl.store(cache_ptr + row + cols, values)
    else:
        quantized, scale = _quantize_row(values, precision)
        codes = quantized.to(tl.int32)
        payload = bytes_ptr + row * 2
        if precision == 1:
            tl.store(payload + cols, codes.to(tl.int8))
        else:
            low, high = tl.split(codes.reshape(HEAD_SIZE // 2, 2))
            tl.store(payload + tl.arange(0, HEAD_SIZE // 2), ((low & 15) | (high << 4)).to(tl.int8))
        tl.store(scale_ptr + row // 2, scale)
        values = (codes.to(tl.float32) * scale).to(tl.bfloat16)
    return values


@triton.jit(do_not_specialize=["num_tasks"])
def _gather_mixed_kv(
    key_cache_ptr,
    key_bytes_ptr,
    key_scale_ptr,
    value_cache_ptr,
    value_bytes_ptr,
    value_scale_ptr,
    table_ptr,
    descriptors_ptr,
    keys_out_ptr,
    values_out_ptr,
    key_ptr,
    value_ptr,
    slots_ptr,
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
    WRITE_CURRENT: tl.constexpr,
    INPUT_TOKEN_STRIDE: tl.constexpr,
    INPUT_HEAD_STRIDE: tl.constexpr,
):
    token = tl.arange(0, TILE)
    cols = tl.arange(0, HEAD_SIZE)
    for task in range(tl.program_id(0), num_tasks, tl.num_programs(0)):
        tile = task // HEADS
        head = task % HEADS
        descriptor = descriptors_ptr + tile * DESC_WIDTH
        request = tl.load(descriptor)
        start = tl.load(descriptor + 1)
        valid = token < tl.load(descriptor + 2)
        out_start = tl.load(descriptor + 3).to(tl.int64)
        precision = tl.load(descriptor + 4)
        if WRITE_CURRENT:
            current = tl.load(descriptor + 5)
            valid = valid & (token != current)
        # The history tile divides the cache page, so the tile needs one block ID.
        page = tl.load(table_ptr + request * TABLE_STRIDE + start // BLOCK_SIZE).to(tl.int64)
        row = page * CACHE_PAGE_STRIDE + (start % BLOCK_SIZE + token) * CACHE_TOKEN_STRIDE
        row += head * CACHE_HEAD_STRIDE
        dest = ((out_start + token) * HEADS + head)[:, None] * HEAD_SIZE + cols[None, :]
        keys = _restore_rows(key_cache_ptr, key_bytes_ptr, key_scale_ptr, row, valid, precision, HEAD_SIZE)
        tl.store(keys_out_ptr + dest, keys, valid[:, None])
        values = _restore_rows(value_cache_ptr, value_bytes_ptr, value_scale_ptr, row, valid, precision, HEAD_SIZE)
        tl.store(values_out_ptr + dest, values, valid[:, None])
        if WRITE_CURRENT:
            if current >= 0:
                # Each request/head has exactly one writer. Exclude this row
                # from the history read and forward its result from registers.
                slot = tl.load(slots_ptr + request).to(tl.int64)
                current_row = (
                    slot // BLOCK_SIZE * CACHE_PAGE_STRIDE
                    + slot % BLOCK_SIZE * CACHE_TOKEN_STRIDE
                    + head * CACHE_HEAD_STRIDE
                )
                src = request * INPUT_TOKEN_STRIDE + head * INPUT_HEAD_STRIDE + cols
                current_dest = ((out_start + current) * HEADS + head) * HEAD_SIZE + cols
                new_key = _append_current(
                    key_cache_ptr,
                    key_bytes_ptr,
                    key_scale_ptr,
                    current_row,
                    tl.load(key_ptr + src),
                    precision,
                    HEAD_SIZE,
                )
                tl.store(keys_out_ptr + current_dest, new_key)
                new_value = _append_current(
                    value_cache_ptr,
                    value_bytes_ptr,
                    value_scale_ptr,
                    current_row,
                    tl.load(value_ptr + src),
                    precision,
                    HEAD_SIZE,
                )
                tl.store(values_out_ptr + current_dest, new_value)


@triton.jit(do_not_specialize=["num_tasks"])
def _append_mixed_kv(
    key_cache_ptr,
    key_bytes_ptr,
    key_scale_ptr,
    value_cache_ptr,
    value_bytes_ptr,
    value_scale_ptr,
    key_ptr,
    value_ptr,
    slots_ptr,
    formats_ptr,
    keys_out_ptr,
    values_out_ptr,
    num_tasks,
    HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    CACHE_PAGE_STRIDE: tl.constexpr,
    CACHE_TOKEN_STRIDE: tl.constexpr,
    CACHE_HEAD_STRIDE: tl.constexpr,
    INPUT_TOKEN_STRIDE: tl.constexpr,
    INPUT_HEAD_STRIDE: tl.constexpr,
    EMIT_CURRENT: tl.constexpr,
):
    cols = tl.arange(0, HEAD_SIZE)
    for task in range(tl.program_id(0), num_tasks, tl.num_programs(0)):
        request = task // HEADS
        head = task % HEADS
        precision = tl.load(formats_ptr + request)
        slot = tl.load(slots_ptr + request).to(tl.int64)
        current_row = (
            slot // BLOCK_SIZE * CACHE_PAGE_STRIDE + slot % BLOCK_SIZE * CACHE_TOKEN_STRIDE + head * CACHE_HEAD_STRIDE
        )
        src = request * INPUT_TOKEN_STRIDE + head * INPUT_HEAD_STRIDE + cols
        new_key = _append_current(
            key_cache_ptr, key_bytes_ptr, key_scale_ptr, current_row, tl.load(key_ptr + src), precision, HEAD_SIZE
        )
        new_value = _append_current(
            value_cache_ptr,
            value_bytes_ptr,
            value_scale_ptr,
            current_row,
            tl.load(value_ptr + src),
            precision,
            HEAD_SIZE,
        )
        if EMIT_CURRENT:
            dest = (request * HEADS + head) * HEAD_SIZE + cols
            tl.store(keys_out_ptr + dest, new_key)
            tl.store(values_out_ptr + dest, new_value)


def gather_decode_kv(caches, quantized_views, table, descriptors, kv_tokens, *, current_kv=None, slots=None):
    """Gather fixed pages into BF16 TND, optionally appending the current K/V rows."""
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

    key_cache, value_cache = caches
    heads, head_size = key_cache.shape[2:]
    output_shape = (kv_tokens, heads, head_size)
    keys = key_cache.new_empty(output_shape)
    values = value_cache.new_empty(output_shape)
    write_current = current_kv is not None
    key, value = current_kv if write_current else (None, None)
    input_strides = key.stride()[:2] if key is not None else (0, 0)
    tile = decode_read_tile(key_cache.shape[1])
    tasks = descriptors.shape[0] * heads
    _gather_mixed_kv[(min(get_vectorcore_num(), tasks),)](
        key_cache,
        *quantized_views[0],
        value_cache,
        *quantized_views[1],
        table,
        descriptors,
        keys,
        values,
        key,
        value,
        slots,
        tasks,
        heads,
        head_size,
        key_cache.shape[1],
        table.stride(0),
        *key_cache.stride()[:3],
        tile,
        DESCRIPTOR_WIDTH,
        write_current,
        *input_strides,
    )
    return keys, values


def append_decode_kv(caches, quantized_views, current_kv, slots, formats, *, emit_current=False):
    """Quantize current K/V rows and scatter them into MixKV pages.

    This write-only launch reuses the same `_append_current` path as the fused
    gather so probes can time quantize, pack and slot scatter without reading
    history. Serving keeps using `gather_decode_kv` and `fuse_decode_kv_write`.
    """
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

    key_cache, value_cache = caches
    key, value = current_kv
    heads, head_size = key_cache.shape[2:]
    requests = slots.numel()
    tasks = requests * heads
    keys = values = None
    if emit_current:
        keys = key_cache.new_empty((requests, heads, head_size))
        values = value_cache.new_empty((requests, heads, head_size))
    _append_mixed_kv[(min(get_vectorcore_num(), max(tasks, 1)),)](
        key_cache,
        *quantized_views[0],
        value_cache,
        *quantized_views[1],
        key,
        value,
        slots,
        formats,
        keys if keys is not None else key_cache,
        values if values is not None else value_cache,
        tasks,
        heads,
        head_size,
        key_cache.shape[1],
        *key_cache.stride()[:3],
        *key.stride()[:2],
        emit_current,
    )
    return (keys, values) if emit_current else None
