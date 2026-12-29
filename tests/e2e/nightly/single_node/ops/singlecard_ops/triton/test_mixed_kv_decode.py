# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.mixed_kv import (
    READ_TILE,
    MixedKVStep,
    _make_fused_decode_plan,
    _page_views,
    _qdq,
    _write_fused_decode,
    read_quantized,
    write_quantized,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.mixed_kv_decode import gather_decode_kv, quantize_dequantize_kv


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize("fuse_write", [False, True])
@pytest.mark.parametrize(
    ("hnd", "batch_size", "tile_size", "int8_nd"),
    [(hnd, count, tile, False) for hnd in (False, True) for count, tile in ((4, READ_TILE), (16, READ_TILE), (16, 32))]
    + [(False, 16, 32, True)],
)
@torch.inference_mode()
def test_mixed_decode_cache_bytes_and_request_order(hnd, fuse_write, batch_size, tile_size, int8_nd):
    # Qwen3.5-4B cache geometry. Exercise a partial tile, a page boundary,
    # non-monotonic page IDs, and different quantization in the same launch.
    block_size = 640
    heads, head_size = 4, 256
    if batch_size == 16:
        # Match the 910B c16 failure geometry, with one request crossing a page.
        lengths = [257 + 8 * row for row in range(batch_size)]
        lengths[3] = 282
        lengths[-1] = block_size + 1
        formats = ("int8",) * batch_size
        table = torch.zeros((batch_size, 2), dtype=torch.int32)
        table[:, 0] = torch.arange(batch_size, 0, -1)
    else:
        lengths = [block_size + 2, tile_size, tile_size * 2 + 1, 1]
        formats = ("int8", "bf16", "int4", "int4")
        table = torch.tensor([[4, 1], [3, 0], [2, 0], [5, 0]], dtype=torch.int32)
    ids = tuple(str(row) for row in range(batch_size))
    choices = dict(zip(ids, ((fmt, False) for fmt in formats), strict=True))
    last_positions = torch.tensor(lengths) - 1
    slots = table[torch.arange(batch_size), last_positions // block_size].long() * block_size
    slots += last_positions % block_size
    metadata = SimpleNamespace(
        block_tables=table.npu(),
        slot_mapping=slots.npu(),
        actual_seq_lengths_q=list(range(1, len(ids) + 1)),
        seq_lens_list=lengths,
    )
    plan = _make_fused_decode_plan(MixedKVStep(ids, choices, decode_request_ids=ids), metadata, block_size, tile_size)
    assert plan is not None

    generator = torch.Generator().manual_seed(47)
    pages = table.max().item() + 1
    shape = (pages, heads, block_size, head_size) if hnd else (pages, block_size, heads, head_size)
    input_backing = torch.randint(-12, 13, (2, batch_size * 2, heads, head_size), generator=generator).to(
        torch.bfloat16
    )
    inputs = input_backing[:, ::2].div_(2)
    # An exactly representable scale gives deterministic half-way cases in
    # both quantizers; the last request tests the zero-row scale floor.
    inputs[:, 0, :, 0] = 127
    inputs[:, 2, :, 0] = 7
    inputs[:, 3].zero_()
    # Keep scale-1 rows and cover non-exact scales in both K and V. For INT8,
    # 14.9375 * fp32(1/127) differs by one ULP from 14.9375 / 127.
    inputs[:, (0, 2), 0, :3] = torch.tensor([14.9375, 7.46875, -7.46875], dtype=torch.bfloat16)
    expected_caches = []
    device_caches = []
    expected_outputs = []
    for data in inputs:
        cache = torch.full(shape, -9, dtype=torch.bfloat16)
        if hnd:
            cache = cache.transpose(1, 2)
        per_request = []
        new_rows = []
        for row, (length, fmt, new) in enumerate(zip(lengths, formats, data, strict=True)):
            pos = torch.arange(length)
            pages, offsets = table[row, pos // block_size].long(), pos % block_size
            history = torch.randn(length, heads, head_size, generator=generator).to(torch.bfloat16)
            history[-1] = new
            if fmt == "bf16":
                cache[pages[:-1], offsets[:-1]] = history[:-1]
            else:
                write_quantized(cache, pages[:-1], offsets[:-1], history[:-1], fmt)

            new_rows.append((pages, offsets, new, fmt))
        # Start the cache at a nonzero allocation offset as in hybrid arenas.
        backing = cache.transpose(1, 2) if hnd else cache
        if int8_nd:
            # Include a gap between physical pages to exercise page pitches.
            padded = torch.empty((backing.shape[0] * 2, *backing.shape[1:]), dtype=backing.dtype)
            padded[1::2].copy_(backing)
            device_cache = padded.npu()[1::2]
        else:
            device_cache = torch.cat((torch.zeros_like(backing[:1]), backing)).npu()[1:]
        device_caches.append(device_cache.transpose(1, 2) if hnd else device_cache)
        for pages, offsets, new, fmt in new_rows:
            if fmt == "bf16":
                cache[pages[-1], offsets[-1]] = new
                per_request.append(cache[pages, offsets])
            else:
                write_quantized(cache, pages[-1:], offsets[-1:], new.unsqueeze(0), fmt)
                per_request.append(read_quantized(cache, pages, offsets, fmt))
        expected_outputs.append(torch.cat([per_request[row] for row in plan.request_order]))
        expected_caches.append(cache.view(torch.uint8))

    device_inputs = tuple(input_backing.npu()[:, ::2].unbind(0))
    if not fuse_write:
        _write_fused_decode(*device_inputs, device_caches, plan)
    actual_outputs = gather_decode_kv(
        device_caches,
        tuple(_page_views(cache, "int8") for cache in device_caches),
        metadata.block_tables,
        plan.descriptors,
        sum(lengths),
        current_kv=device_inputs if fuse_write else None,
        slots=metadata.slot_mapping if fuse_write else None,
        tile_size=tile_size,
        poison_output=True,
        int8_nd=int8_nd,
    )
    for actual, expected in zip(actual_outputs, expected_outputs, strict=True):
        assert torch.equal(actual.cpu().view(torch.int16), expected.view(torch.int16))
    for actual, expected in zip(device_caches, expected_caches, strict=True):
        torch.testing.assert_close(actual.view(torch.uint8).cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@torch.inference_mode()
def test_fused_qdq_keeps_strided_mixed_rows_in_request_order():
    generator = torch.Generator().manual_seed(49)
    # Match Qwen's head size. Stride every other token as for a projection view.
    backing = torch.randint(-12, 13, (2, 8, 4, 256), generator=generator).to(torch.bfloat16) / 2
    rows = backing[:, ::2]
    rows[:, 0, :, 0] = 7
    rows[:, 2, :, 0] = 127
    rows[:, 3, :, :] = 0
    rows[:, (0, 2), 0, :3] = torch.tensor([14.9375, 7.46875, -7.46875], dtype=torch.bfloat16)
    expected = rows.clone()
    expected[:, 0] = _qdq(rows[:, 0], "int4")
    expected[:, 2] = _qdq(rows[:, 2], "int8")
    expected[:, 3] = _qdq(rows[:, 3], "int4")
    key, value = backing.npu()[:, ::2]
    row_formats = torch.tensor([2, 0, 1, 2], dtype=torch.int32, device="npu")
    actual = quantize_dequantize_kv(key, value, row_formats)
    for actual_rows, expected_rows in zip(actual, expected, strict=True):
        assert torch.equal(actual_rows.view(torch.uint8).cpu(), expected_rows.view(torch.uint8))
