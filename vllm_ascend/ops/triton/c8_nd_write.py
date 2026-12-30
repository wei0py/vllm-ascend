# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fused static-scale INT8 quantization and ND page scatter."""

from __future__ import annotations

import torch

try:
    from vllm.triton_utils import HAS_TRITON, tl, triton
except ImportError:
    HAS_TRITON = False
    tl = None
    triton = None


if HAS_TRITON:

    @triton.jit(do_not_specialize=["num_tasks"])
    def _c8_nd_quant_scatter(
        key_ptr,
        value_ptr,
        key_scale_ptr,
        value_scale_ptr,
        key_offset_ptr,
        value_offset_ptr,
        key_cache_ptr,
        value_cache_ptr,
        slots_ptr,
        num_tasks,
        HEADS: tl.constexpr,
        HEAD_SIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        KEY_TOKEN_STRIDE: tl.constexpr,
        KEY_HEAD_STRIDE: tl.constexpr,
        VALUE_TOKEN_STRIDE: tl.constexpr,
        VALUE_HEAD_STRIDE: tl.constexpr,
        SCALE_HEAD_STRIDE: tl.constexpr,
        PAGE_STRIDE: tl.constexpr,
        TOKEN_STRIDE: tl.constexpr,
    ):
        heads = tl.arange(0, HEADS)
        cols = tl.arange(0, HEAD_SIZE)
        for token in range(tl.program_id(0), num_tasks, tl.num_programs(0)):
            slot = tl.load(slots_ptr + token).to(tl.int64)
            # Padding rows carry PAD_SLOT_ID (-1) during full graph capture and
            # replay; they have no physical destination and must not be stored.
            if slot >= 0:
                dest = (slot // BLOCK_SIZE) * PAGE_STRIDE + (slot % BLOCK_SIZE) * TOKEN_STRIDE
                scale = heads[:, None] * SCALE_HEAD_STRIDE + cols[None, :]
                key = tl.load(
                    key_ptr + token * KEY_TOKEN_STRIDE + heads[:, None] * KEY_HEAD_STRIDE + cols[None, :]
                ).to(tl.float32)
                value = tl.load(
                    value_ptr + token * VALUE_TOKEN_STRIDE + heads[:, None] * VALUE_HEAD_STRIDE + cols[None, :]
                ).to(tl.float32)
                key_q = tl.extra.cann.libdevice.nearbyint(
                    key * tl.load(key_scale_ptr + scale).to(tl.float32)
                    + tl.load(key_offset_ptr + scale).to(tl.float32)
                )
                value_q = tl.extra.cann.libdevice.nearbyint(
                    value * tl.load(value_scale_ptr + scale).to(tl.float32)
                    + tl.load(value_offset_ptr + scale).to(tl.float32)
                )
                tl.store(
                    key_cache_ptr + dest + heads[:, None] * HEAD_SIZE + cols[None, :],
                    tl.minimum(tl.maximum(key_q, -128.0), 127.0).to(tl.int8),
                )
                tl.store(
                    value_cache_ptr + dest + heads[:, None] * HEAD_SIZE + cols[None, :],
                    tl.minimum(tl.maximum(value_q, -128.0), 127.0).to(tl.int8),
                )


def _scale_rows(scale: torch.Tensor, heads: int, head_size: int) -> torch.Tensor:
    flat = scale.reshape(-1, head_size)
    if flat.shape[0] == 1:
        flat = flat.expand(heads, head_size)
    if tuple(flat.shape) != (heads, head_size):
        raise ValueError("C8 ND write expects one static scale row per KV head.")
    return flat.contiguous()


def quantize_write_c8_nd_pages(
    key: torch.Tensor,
    value: torch.Tensor,
    key_pages: torch.Tensor,
    value_pages: torch.Tensor,
    slots: torch.Tensor,
    key_inv_scale: torch.Tensor,
    value_inv_scale: torch.Tensor,
    key_offset: torch.Tensor,
    value_offset: torch.Tensor,
) -> None:
    """Quantize current BF16 K/V rows and scatter them into INT8 ND pages.

    NPU launches fuse the static-scale quantize and the page scatter. CPU and
    Triton-less environments keep the reference quantize plus ``index_copy_``.
    """
    from vllm_ascend.attention.paged_c8 import quantize_c8_rows, write_c8_nd_pages

    if key.shape != value.shape or key.ndim != 3:
        raise ValueError("C8 ND write expects K/V shaped [tokens, kv_heads, head_size].")
    tokens, heads, head_size = key.shape
    if heads & (heads - 1) or head_size not in (64, 128, 256) or key_pages.shape != value_pages.shape:
        raise ValueError("C8 ND write supports head sizes 64, 128 and 256 with matching K/V pages.")
    if key_pages.dtype != torch.int8 or key_pages.shape[-1] != heads * head_size:
        raise ValueError("C8 ND pages must be INT8 [pages, block, kv_heads * head_size].")
    if slots.numel() < tokens:
        raise ValueError("C8 ND write needs one slot per current token.")

    key_inv = _scale_rows(key_inv_scale, heads, head_size)
    value_inv = _scale_rows(value_inv_scale, heads, head_size)
    key_off = _scale_rows(key_offset, heads, head_size)
    value_off = _scale_rows(value_offset, heads, head_size)
    if not (HAS_TRITON and key.device.type == "npu" and key_pages.device.type == "npu"):
        valid = slots[:tokens] >= 0
        if not bool(valid.all()):
            slots = slots[:tokens][valid]
            key = key[valid]
            value = value[valid]
        write_c8_nd_pages(
            quantize_c8_rows(key, key_inv, key_off),
            quantize_c8_rows(value, value_inv, value_off),
            key_pages,
            value_pages,
            slots,
        )
        return

    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    init_device_properties_triton()
    tasks = tokens
    _c8_nd_quant_scatter[(min(get_vectorcore_num(), max(tasks, 1)),)](
        key,
        value,
        key_inv,
        value_inv,
        key_off,
        value_off,
        key_pages,
        value_pages,
        slots,
        tasks,
        heads,
        head_size,
        key_pages.shape[1],
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        key_inv.stride(0),
        key_pages.stride(0),
        key_pages.stride(1),
    )
