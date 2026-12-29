# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fused MixKV row preparation for eager attention."""

from vllm.triton_utils import tl, triton

from vllm_ascend.attention.mixed_kv import GATHER_OUTPUT_SENTINEL, READ_TILE

DESCRIPTOR_WIDTH = 6


@triton.jit
def _quantize_row(values, precision):
    limit = tl.where(precision == 1, 127.0, 7.0)
    inv_limit = tl.where(precision == 1, 1.0 / 127.0, 1.0 / 7.0)
    data = values.to(tl.float32)
    # The scale must match the reference cache bytes, including at code rounding ties.
    scale = tl.maximum(tl.max(tl.abs(data), 0) * inv_limit, 1.1754943508222875e-38)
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
    WIDE_INT8: tl.constexpr,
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
        length = tl.load(descriptor + 2)
        out_start = tl.load(descriptor + 3).to(tl.int64)
        if WIDE_INT8:
            precision = 1
        else:
            precision = tl.load(descriptor + 4)
        if WRITE_CURRENT:
            current = tl.load(descriptor + 5)
        else:
            current = -1
        # Each descriptor stays within one cache page. Share its block lookup
        # across 16-row masked transfers, including in the wide INT8 path.
        page = tl.load(table_ptr + request * TABLE_STRIDE + start // BLOCK_SIZE).to(tl.int64)
        transfer_end = length if WIDE_INT8 else TILE
        for offset in range(0, transfer_end, TILE):
            tile_token = token + offset
            valid = tile_token < length
            if WRITE_CURRENT:
                valid = valid & (tile_token != current)
            row = page * CACHE_PAGE_STRIDE + (start % BLOCK_SIZE + tile_token) * CACHE_TOKEN_STRIDE
            row += head * CACHE_HEAD_STRIDE
            dest = ((out_start + tile_token) * HEADS + head)[:, None] * HEAD_SIZE + cols[None, :]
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


@triton.jit
def _restore_nd_int8_block(codes_ptr, scale_ptr, out_ptr, rows, offset, ROWS: tl.constexpr, DIM: tl.constexpr):
    # Each adjacent token/head starts a new fixed-width cache row. Only its
    # payload is read, and restored rows are written to a contiguous TND span.
    codes_block = tl.make_block_ptr(codes_ptr, (rows, DIM), (2 * DIM, 1), (offset, 0), (ROWS, DIM), (1, 0))
    scale_block = tl.make_block_ptr(scale_ptr, (rows,), (DIM // 2,), (offset,), (ROWS,), (0,))
    out_block = tl.make_block_ptr(out_ptr, (rows, DIM), (DIM, 1), (offset, 0), (ROWS, DIM), (1, 0))
    codes = tl.load(codes_block, boundary_check=(0,), padding_option="zero").to(tl.float32)
    scale = tl.load(scale_block, boundary_check=(0,), padding_option="zero")
    tl.store(out_block, (codes * scale[:, None]).to(tl.bfloat16), boundary_check=(0,))


@triton.jit(do_not_specialize=["num_tiles"])
def _gather_nd_int8_kv(
    key_cache_ptr,
    key_codes_ptr,
    key_scale_ptr,
    value_cache_ptr,
    value_codes_ptr,
    value_scale_ptr,
    table_ptr,
    descriptors_ptr,
    keys_out_ptr,
    values_out_ptr,
    key_ptr,
    value_ptr,
    slots_ptr,
    num_tiles,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    CACHE_PAGE_STRIDE: tl.constexpr,
    DESC_WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    WRITE_CURRENT: tl.constexpr,
    INPUT_TOKEN_STRIDE: tl.constexpr,
    INPUT_HEAD_STRIDE: tl.constexpr,
):
    cols = tl.arange(0, DIM)
    for tile in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        descriptor = descriptors_ptr + tile * DESC_WIDTH
        request = tl.load(descriptor)
        start = tl.load(descriptor + 1)
        length = tl.load(descriptor + 2)
        out_start = tl.load(descriptor + 3).to(tl.int64) * HEADS * DIM
        if WRITE_CURRENT:
            current = tl.load(descriptor + 5)
            # The planner marks the last visible token as the current row.
            rows = tl.where(current >= 0, current, length) * HEADS
        else:
            rows = length * HEADS
        page = tl.load(table_ptr + request * TABLE_STRIDE + start // BLOCK_SIZE).to(tl.int64)
        src_start = page * CACHE_PAGE_STRIDE + start % BLOCK_SIZE * HEADS * DIM
        for offset in range(0, rows, ROWS):
            _restore_nd_int8_block(
                key_codes_ptr + src_start * 2,
                key_scale_ptr + src_start // 2,
                keys_out_ptr + out_start,
                rows,
                offset,
                ROWS,
                DIM,
            )
            _restore_nd_int8_block(
                value_codes_ptr + src_start * 2,
                value_scale_ptr + src_start // 2,
                values_out_ptr + out_start,
                rows,
                offset,
                ROWS,
                DIM,
            )
        if WRITE_CURRENT:
            if current >= 0:
                slot = tl.load(slots_ptr + request).to(tl.int64)
                cache_start = slot // BLOCK_SIZE * CACHE_PAGE_STRIDE + slot % BLOCK_SIZE * HEADS * DIM
                for head in range(HEADS):
                    row = cache_start + head * DIM
                    src = request * INPUT_TOKEN_STRIDE + head * INPUT_HEAD_STRIDE + cols
                    dest = out_start + (current * HEADS + head) * DIM + cols
                    new_key = _append_current(
                        key_cache_ptr, key_codes_ptr, key_scale_ptr, row, tl.load(key_ptr + src), 1, DIM
                    )
                    tl.store(keys_out_ptr + dest, new_key)
                    new_value = _append_current(
                        value_cache_ptr, value_codes_ptr, value_scale_ptr, row, tl.load(value_ptr + src), 1, DIM
                    )
                    tl.store(values_out_ptr + dest, new_value)


def gather_decode_kv(
    caches,
    quantized_views,
    table,
    descriptors,
    kv_tokens,
    *,
    current_kv=None,
    slots=None,
    tile_size=READ_TILE,
    poison_output=False,
    int8_nd=False,
):
    """Gather fixed pages into BF16 TND, optionally appending the current K/V rows."""
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

    key_cache, value_cache = caches
    heads, head_size = key_cache.shape[2:]
    output_shape = (kv_tokens, heads, head_size)
    if poison_output:
        keys, values = (cache.new_full(output_shape, GATHER_OUTPUT_SENTINEL) for cache in caches)
    else:
        keys, values = (cache.new_empty(output_shape) for cache in caches)
    write_current = current_kv is not None
    key, value = current_kv if write_current else (None, None)
    input_strides = key.stride()[:2] if key is not None else (0, 0)
    pointers = (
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
    )
    geometry = (heads, head_size, key_cache.shape[1], table.stride(0))
    tiles = descriptors.shape[0]
    cores = get_vectorcore_num()
    if int8_nd:
        rows = min(64, 8192 // head_size)
        _gather_nd_int8_kv[(min(cores, tiles),)](
            *pointers,
            tiles,
            *geometry,
            key_cache.stride(0),
            DESCRIPTOR_WIDTH,
            rows,
            write_current,
            *input_strides,
        )
    else:
        tasks = tiles * heads
        _gather_mixed_kv[(min(cores, tasks),)](
            *pointers,
            tasks,
            *geometry,
            *key_cache.stride()[:3],
            READ_TILE,
            DESCRIPTOR_WIDTH,
            tile_size > READ_TILE,
            write_current,
            *input_strides,
        )
    return keys, values
