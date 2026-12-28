# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Native C8 page layout, cache write, and single-token decode operations."""

import torch

C8_NZ_LANE = 32


def c8_nz_view(cache, num_kv_heads, head_size, block_size):
    return cache.view(-1, num_kv_heads, head_size // C8_NZ_LANE, block_size, C8_NZ_LANE)


def quantize_c8_rows(data, inv_scale, offset):
    """Quantize current K/V rows with layer-static C8 scales."""
    return torch.clamp(torch.round(data * inv_scale + offset), -128, 127).to(torch.int8)


def write_c8_pages(key, value, key_pages, value_pages, slots):
    import torch_npu

    torch_npu.npu_scatter_pa_kv_cache(
        key=key,
        value=value,
        key_cache=key_pages,
        value_cache=value_pages,
        slot_mapping=slots,
    )


def decode_paged_c8(
    query,
    key_pages,
    value_pages,
    key_scale,
    value_scale,
    block_table,
    seq_lens,
    *,
    num_heads,
    num_kv_heads,
    block_size,
    softmax_scale,
):
    """Pass INT8 pages to FIA without converting the cache layout."""
    import torch_npu

    output, _ = torch_npu.npu_fused_infer_attention_score(
        query.unsqueeze(2),
        key_pages,
        value_pages,
        key_antiquant_scale=key_scale,
        value_antiquant_scale=value_scale,
        block_table=block_table,
        actual_seq_lengths_kv=seq_lens,
        num_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        input_layout="BNSD",
        scale=softmax_scale,
        block_size=block_size,
        antiquant_mode=0,
        key_antiquant_mode=0,
        value_antiquant_mode=0,
        inner_precise=1,
        sparse_mode=0,
    )
    return output.squeeze(2)
