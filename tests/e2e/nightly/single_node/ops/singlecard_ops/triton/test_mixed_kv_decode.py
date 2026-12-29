# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.mixed_kv import (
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
from vllm_ascend.ops.triton.mixed_kv_decode import (
    append_decode_kv,
    decode_read_tile,
    gather_decode_kv,
    quantize_dequantize_kv,
)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize("hnd", [False, True])
@pytest.mark.parametrize("fuse_write", [False, True])
@torch.inference_mode()
def test_mixed_decode_cache_bytes_and_request_order(hnd, fuse_write):
    # Qwen3.5-4B cache geometry. Exercise a partial tile, a page boundary,
    # non-monotonic page IDs, and different quantization in the same launch.
    block_size = 640
    heads, head_size = 4, 256
    lengths = [block_size + 2, 16, 33, 1]
    formats = ("int8", "bf16", "int4", "int4")
    ids = ("eight", "high", "four", "zero")
    choices = dict(zip(ids, ((fmt, False) for fmt in formats), strict=True))
    table = torch.tensor([[4, 1], [3, 0], [2, 0], [5, 0]], dtype=torch.int32)
    slots = torch.tensor([block_size + 1, 3 * block_size + 15, 2 * block_size + 32, 5 * block_size])
    metadata = SimpleNamespace(
        block_tables=table.npu(),
        slot_mapping=slots.npu(),
        actual_seq_lengths_q=list(range(1, len(ids) + 1)),
        seq_lens_list=lengths,
    )
    plan = _make_fused_decode_plan(
        MixedKVStep(ids, choices, decode_request_ids=ids), metadata, block_size, decode_read_tile(block_size)
    )
    assert plan is not None

    generator = torch.Generator().manual_seed(47)
    shape = (6, heads, block_size, head_size) if hnd else (6, block_size, heads, head_size)
    inputs = torch.randint(-12, 13, (2, len(ids), heads, head_size), generator=generator).to(torch.bfloat16) / 2
    # An exactly representable scale gives deterministic half-way cases in
    # both quantizers; the last request tests the zero-row scale floor.
    inputs[:, 0, :, 0] = 127
    inputs[:, 2, :, 0] = 7
    inputs[:, 3].zero_()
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

    device_inputs = tuple(inputs.npu().unbind(0))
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
    )
    for actual, expected in zip(actual_outputs, expected_outputs, strict=True):
        assert torch.equal(actual.cpu().view(torch.int16), expected.view(torch.int16))
    for actual, expected in zip(device_caches, expected_caches, strict=True):
        torch.testing.assert_close(actual.view(torch.uint8).cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize("hnd", [False, True])
@torch.inference_mode()
def test_write_only_append_matches_reference_cache_bytes(hnd):
    """Write-only, gather-only and fused appends must share the reference MixKV bytes."""
    block_size = 640
    heads, head_size = 4, 256
    lengths = [block_size + 2, 16, 33, 1]
    formats = ("int8", "bf16", "int4", "int4")
    ids = ("eight", "high", "four", "zero")
    choices = dict(zip(ids, ((fmt, False) for fmt in formats), strict=True))
    table = torch.tensor([[4, 1], [3, 0], [2, 0], [5, 0]], dtype=torch.int32)
    slots = torch.tensor([block_size + 1, 3 * block_size + 15, 2 * block_size + 32, 5 * block_size])
    metadata = SimpleNamespace(
        block_tables=table.npu(),
        slot_mapping=slots.npu(),
        actual_seq_lengths_q=list(range(1, len(ids) + 1)),
        seq_lens_list=lengths,
    )
    plan = _make_fused_decode_plan(
        MixedKVStep(ids, choices, decode_request_ids=ids), metadata, block_size, decode_read_tile(block_size)
    )
    generator = torch.Generator().manual_seed(47)
    shape = (6, heads, block_size, head_size) if hnd else (6, block_size, heads, head_size)
    inputs = torch.randint(-12, 13, (2, len(ids), heads, head_size), generator=generator).to(torch.bfloat16) / 2
    inputs[:, 0, :, 0] = 127
    inputs[:, 2, :, 0] = 7
    inputs[:, 3].zero_()
    expected_caches = []
    write_off_caches = []
    write_only_caches = []
    fused_caches = []
    for data in inputs:
        cache = torch.full(shape, -9, dtype=torch.bfloat16)
        if hnd:
            cache = cache.transpose(1, 2)
        for row, (length, fmt, new) in enumerate(zip(lengths, formats, data, strict=True)):
            pos = torch.arange(length)
            pages, offsets = table[row, pos // block_size].long(), pos % block_size
            history = torch.randn(length, heads, head_size, generator=generator).to(torch.bfloat16)
            history[-1] = new
            if fmt == "bf16":
                cache[pages[:-1], offsets[:-1]] = history[:-1]
            else:
                write_quantized(cache, pages[:-1], offsets[:-1], history[:-1], fmt)
        backing = cache.transpose(1, 2) if hnd else cache
        clones = []
        for _ in range(3):
            device_cache = torch.cat((torch.zeros_like(backing[:1]), backing)).npu()[1:]
            clones.append(device_cache.transpose(1, 2) if hnd else device_cache)
        write_off_caches.append(clones[0])
        write_only_caches.append(clones[1])
        fused_caches.append(clones[2])
        for row, (length, fmt, new) in enumerate(zip(lengths, formats, data, strict=True)):
            pages = table[row, (length - 1) // block_size : (length - 1) // block_size + 1].long()
            offsets = torch.tensor([(length - 1) % block_size])
            if fmt == "bf16":
                cache[pages, offsets] = new
            else:
                write_quantized(cache, pages, offsets, new.unsqueeze(0), fmt)
        expected_caches.append(cache.view(torch.uint8))

    device_inputs = tuple(inputs.npu().unbind(0))
    write_off = tuple(write_off_caches)
    write_only = tuple(write_only_caches)
    fused = tuple(fused_caches)
    _write_fused_decode(*device_inputs, write_off, plan)
    codes = torch.tensor([("bf16", "int8", "int4").index(fmt) for fmt in formats], dtype=torch.int32, device="npu")
    restored = append_decode_kv(
        write_only,
        tuple(_page_views(cache, "int8") for cache in write_only),
        device_inputs,
        metadata.slot_mapping,
        codes,
        emit_current=True,
    )
    fused_outputs = gather_decode_kv(
        fused,
        tuple(_page_views(cache, "int8") for cache in fused),
        metadata.block_tables,
        plan.descriptors,
        sum(lengths),
        current_kv=device_inputs,
        slots=metadata.slot_mapping,
    )
    write_off_outputs = gather_decode_kv(
        write_off,
        tuple(_page_views(cache, "int8") for cache in write_off),
        metadata.block_tables,
        plan.descriptors,
        sum(lengths),
    )
    write_only_outputs = gather_decode_kv(
        write_only,
        tuple(_page_views(cache, "int8") for cache in write_only),
        metadata.block_tables,
        plan.descriptors,
        sum(lengths),
    )
    for actual, expected in zip(write_off, expected_caches, strict=True):
        torch.testing.assert_close(actual.view(torch.uint8).cpu(), expected, rtol=0, atol=0)
    for actual, expected in zip(write_only, expected_caches, strict=True):
        torch.testing.assert_close(actual.view(torch.uint8).cpu(), expected, rtol=0, atol=0)
    for actual, expected in zip(fused, expected_caches, strict=True):
        torch.testing.assert_close(actual.view(torch.uint8).cpu(), expected, rtol=0, atol=0)
    for actual, expected in zip(write_only_outputs, write_off_outputs, strict=True):
        assert torch.equal(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16))
    for actual, expected in zip(fused_outputs, write_off_outputs, strict=True):
        assert torch.equal(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16))
    for cache, rows in zip(write_only, restored, strict=True):
        for row, (length, fmt) in enumerate(zip(lengths, formats, strict=True)):
            pages = table[row, (length - 1) // block_size : (length - 1) // block_size + 1].long()
            offsets = torch.tensor([(length - 1) % block_size])
            expected = (
                cache[pages, offsets] if fmt == "bf16" else read_quantized(cache, pages.npu(), offsets.npu(), fmt)
            )
            assert torch.equal(rows[row : row + 1].cpu().view(torch.int16), expected.cpu().view(torch.int16))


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
    expected = rows.clone()
    expected[:, 0] = _qdq(rows[:, 0], "int4")
    expected[:, 2] = _qdq(rows[:, 2], "int8")
    expected[:, 3] = _qdq(rows[:, 3], "int4")
    key, value = backing.npu()[:, ::2]
    row_formats = torch.tensor([2, 0, 1, 2], dtype=torch.int32, device="npu")
    actual = quantize_dequantize_kv(key, value, row_formats)
    for actual_rows, expected_rows in zip(actual, expected, strict=True):
        assert torch.equal(actual_rows.view(torch.uint8).cpu(), expected_rows.view(torch.uint8))
