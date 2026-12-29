# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch

from vllm_ascend.ops.triton import int4_paged_decode as int4_decode
from vllm_ascend.ops.triton.int4_paged_decode import (
    dequantize_int4_group_rows,
    dequantize_int4_k_per_channel,
    dequantize_int4_rows,
    fused_int4_paged_decode,
    int4_page_views,
    int4_paged_decode_attention,
    pack_int4_codes,
    quantize_int4_group_rows,
    quantize_int4_k_per_channel,
    quantize_int4_rows,
    read_int4_pages,
    unpack_int4_codes,
    write_int4_pages,
)


def _dense_gqa(query, key, value, scale):
    kv_heads = key.shape[1]
    grouped = query.float().reshape(kv_heads, -1, query.shape[-1])
    logits = torch.einsum("hgd,thd->hgt", grouped, key.float()) * scale
    return torch.einsum("hgt,thd->hgd", logits.softmax(-1), value.float()).reshape_as(query)


def _build_pages(lengths, block_size, kv_heads, head_size, generator):
    page_counts = [(length + block_size - 1) // block_size for length in lengths]
    num_pages = sum(page_counts)
    table = torch.zeros((len(lengths), max(page_counts, default=1)), dtype=torch.int32)
    caches = [torch.zeros((num_pages, block_size, kv_heads, head_size), dtype=torch.bfloat16) for _ in range(2)]
    history = []
    page_end = num_pages
    for row, (length, count) in enumerate(zip(lengths, page_counts, strict=True)):
        pages = torch.arange(page_end - 1, page_end - count - 1, -1)
        table[row, :count] = pages.to(torch.int32)
        positions = torch.arange(length)
        page_ids = pages[positions // block_size]
        offsets = positions % block_size
        key = torch.randn((length, kv_heads, head_size), generator=generator, dtype=torch.bfloat16)
        value = torch.randn((length, kv_heads, head_size), generator=generator, dtype=torch.bfloat16)
        write_int4_pages(caches[0], page_ids, offsets, key)
        write_int4_pages(caches[1], page_ids, offsets, value)
        history.append((read_int4_pages(caches[0], page_ids, offsets), read_int4_pages(caches[1], page_ids, offsets)))
        page_end -= count
    return caches, table, history


@pytest.mark.parametrize(
    ("codes", "scale"),
    [
        (torch.tensor([[7, -8, 0, 7, -8, 0, 1, -1]], dtype=torch.int32), 0.25),
        (torch.tensor([[7, -7, 0, 3]], dtype=torch.int32), 1.0),
    ],
)
def test_pack_unpack_roundtrip_covers_signed_nibbles_and_zeros(codes, scale):
    packed = pack_int4_codes(codes)
    restored = unpack_int4_codes(packed)
    assert torch.equal(restored, codes)
    values = dequantize_int4_rows(packed, torch.tensor([[scale]]))
    expected = (codes.float() * scale).to(torch.bfloat16)
    assert torch.equal(values.view(torch.int16), expected.view(torch.int16))


def test_group32_scales_restore_closer_than_one_scale_per_head():
    generator = torch.Generator().manual_seed(3)
    data = torch.randn((4, 2, 256), generator=generator, dtype=torch.bfloat16)
    data[..., :32] *= 8
    row_packed, row_scale = quantize_int4_rows(data)
    group_packed, group_scale = quantize_int4_group_rows(data)
    row_restored = dequantize_int4_rows(row_packed, row_scale)
    group_restored = dequantize_int4_group_rows(group_packed, group_scale)
    row_error = (row_restored.float() - data.float()).norm()
    group_error = (group_restored.float() - data.float()).norm()
    assert group_scale.shape == (4, 2, 8)
    assert group_error < row_error


def test_k_per_channel_scale_follows_the_channel_outlier():
    data = torch.zeros((4, 1, 8), dtype=torch.bfloat16)
    data[:, 0, 0] = torch.tensor([1.0, -2.0, 3.0, -4.0])
    data[:, 0, 1] = 0.25
    packed, scale = quantize_int4_k_per_channel(data)
    restored = dequantize_int4_k_per_channel(packed, scale)
    assert scale.shape == (1, 8)
    assert scale[0, 0] > scale[0, 1]
    torch.testing.assert_close(restored[:, 0, 1].float(), data[:, 0, 1].float(), rtol=0.2, atol=0.05)


def test_zero_row_uses_tiny_scale_and_restores_zeros():
    data = torch.zeros((2, 2, 8), dtype=torch.bfloat16)
    packed, scale = quantize_int4_rows(data)
    assert torch.count_nonzero(packed) == 0
    assert torch.all(scale > 0)
    restored = dequantize_int4_rows(packed, scale)
    assert torch.count_nonzero(restored) == 0


def test_unaligned_tail_and_gqa_reference_match_dequant_dense_attention():
    generator = torch.Generator().manual_seed(11)
    lengths = [17, 5]
    block_size, heads, kv_heads, head_size = 8, 4, 2, 8
    caches, table, history = _build_pages(lengths, block_size, kv_heads, head_size, generator)
    query = torch.randn((len(lengths), heads, head_size), generator=generator, dtype=torch.bfloat16)
    actual = int4_paged_decode_attention(query, caches[0], caches[1], table, torch.tensor(lengths))
    expected = []
    scale = head_size**-0.5
    for row, (key, value) in enumerate(history):
        expected.append(_dense_gqa(query[row], key, value, scale))
    torch.testing.assert_close(actual.float(), torch.stack(expected).to(torch.bfloat16).float(), rtol=0, atol=0)


def test_page_layout_stores_payload_and_scale_in_mixkv_slots():
    cache = torch.zeros((1, 2, 1, 8), dtype=torch.bfloat16)
    codes = torch.tensor([[[7, -8, 0, 1, -1, 3, -7, 2]]], dtype=torch.int32)
    packed = pack_int4_codes(codes)
    payload, scales = int4_page_views(cache)
    payload[0, 1] = packed
    scales[0, 1] = 0.5
    raw = cache.view(torch.uint8)
    assert raw.shape[-1] == 16
    assert torch.equal(raw[0, 1, 0, :4].view(torch.int8), packed[0, 0])
    assert torch.equal(raw[0, 1, 0, 8:12].view(torch.float32), torch.tensor([0.5]))
    restored = read_int4_pages(cache, torch.tensor([0]), torch.tensor([1]))
    torch.testing.assert_close(restored.float(), (codes.float() * 0.5), rtol=0, atol=0)

    from vllm_ascend.attention.mixed_kv import read_quantized, write_quantized

    mixed = torch.zeros_like(cache)
    data = (codes.float() * 0.5).to(torch.bfloat16)
    write_quantized(mixed, torch.tensor([0]), torch.tensor([1]), data, "int4")
    write_int4_pages(cache, torch.tensor([0]), torch.tensor([1]), data)
    assert torch.equal(cache.view(torch.uint8), mixed.view(torch.uint8))
    assert torch.equal(
        read_int4_pages(cache, torch.tensor([0]), torch.tensor([1])).view(torch.int16),
        read_quantized(mixed, torch.tensor([0]), torch.tensor([1]), "int4").view(torch.int16),
    )


def test_cpu_wrapper_uses_reference_and_mocked_launch_is_invoked_on_kernel_path():
    generator = torch.Generator().manual_seed(3)
    query = torch.randn((1, 2, 8), generator=generator, dtype=torch.bfloat16)
    cache = torch.zeros((1, 16, 1, 8), dtype=torch.bfloat16)
    data = torch.randn((4, 1, 8), generator=generator, dtype=torch.bfloat16)
    write_int4_pages(cache, torch.zeros(4, dtype=torch.long), torch.arange(4), data)
    table = torch.zeros((1, 1), dtype=torch.int32)
    seq_lens = torch.tensor([4])
    reference = int4_paged_decode_attention(query, cache, cache, table, seq_lens)
    cpu_out = fused_int4_paged_decode(query, cache, cache, table, seq_lens)
    torch.testing.assert_close(cpu_out.float(), reference.float(), rtol=0, atol=0)

    launched = {}

    def fake_launch(*args, **kwargs):
        launched["args"] = args
        return reference

    with (
        patch.object(int4_decode, "_kernel_available", return_value=True),
        patch.object(int4_decode, "_launch_int4_kernel", side_effect=fake_launch) as launch,
    ):
        mocked = fused_int4_paged_decode(query, cache, cache, table, seq_lens)
    launch.assert_called_once()
    assert launched["args"][0] is query
    torch.testing.assert_close(mocked.float(), reference.float(), rtol=0, atol=0)


def test_probe_dry_run_reports_page_bytes_and_default_shapes():
    from benchmarks.paged_int4_decode import main

    reports = main(["--dry-run"])
    assert [(case["batch_size"], case["context"]) for case in reports] == [(4, 2048), (4, 4096), (16, 2048), (16, 4096)]
    for case in reports:
        assert case["num_heads"] == 16
        assert case["num_kv_heads"] == 4
        assert case["head_size"] == 256
        assert case["block_size"] == 128
        memory = case["memory"]
        assert memory["int4_logical_page_bytes_including_scales"] < memory["bf16_page_bytes"]
        assert memory["int4_allocated_page_bytes"] == memory["bf16_page_bytes"]
        assert memory["int4_logical_page_bytes_including_scales"] > 0
