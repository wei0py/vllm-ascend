# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.int4_paged_decode import (
    fused_int4_paged_decode,
    int4_paged_decode_attention,
    write_int4_pages,
)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@torch.inference_mode()
def test_fused_int4_decode_matches_cpu_reference():
    generator = torch.Generator().manual_seed(47)
    batch, heads, kv_heads, head_size, block_size = 4, 16, 4, 256, 128
    lengths = [128, 96, 17, 5]
    page_counts = [(length + block_size - 1) // block_size for length in lengths]
    num_pages = sum(page_counts)
    table = torch.zeros((batch, max(page_counts)), dtype=torch.int32)
    caches = [torch.zeros((num_pages, block_size, kv_heads, head_size), dtype=torch.bfloat16) for _ in range(2)]
    page_end = num_pages
    for row, (length, count) in enumerate(zip(lengths, page_counts, strict=True)):
        pages = torch.arange(page_end - 1, page_end - count - 1, -1)
        table[row, :count] = pages.to(torch.int32)
        positions = torch.arange(length)
        page_ids = pages[positions // block_size]
        offsets = positions % block_size
        key = torch.randn((length, kv_heads, head_size), generator=generator, dtype=torch.bfloat16)
        value = torch.randn((length, kv_heads, head_size), generator=generator, dtype=torch.bfloat16)
        key[0].zero_()
        write_int4_pages(caches[0], page_ids, offsets, key)
        write_int4_pages(caches[1], page_ids, offsets, value)
        page_end -= count
    query = torch.randn((batch, heads, head_size), generator=generator, dtype=torch.bfloat16)
    expected = int4_paged_decode_attention(query, caches[0], caches[1], table, torch.tensor(lengths))
    actual = fused_int4_paged_decode(
        query.npu(),
        caches[0].npu(),
        caches[1].npu(),
        table.npu(),
        torch.tensor(lengths, dtype=torch.int32).npu(),
    )
    torch.testing.assert_close(actual.cpu().float(), expected.float(), rtol=0.04, atol=0.02)
