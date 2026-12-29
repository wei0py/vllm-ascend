# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Native C8 page layout, cache write, and single-token decode operations."""

import torch

C8_NZ_LANE = 32
# Native GQA FIA uses 128-token kernel pages. A 640-token manager/GDN block
# therefore expands to five kernel pages; FIA is never given a 640-token page.
C8_KERNEL_BLOCK_SIZE = 128
C8_FIA_MAX_PAGE_SIZE = 512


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


def write_c8_nd_pages(key, value, key_pages, value_pages, slots):
    """Scatter INT8 ND rows into ``[pages, block, kv_heads * head]`` pages.

    Reference scatter used by CPU checks. The timed ND probe uses
    ``quantize_write_c8_nd_pages``, which fuses static-scale quantize and scatter.
    """
    key_rows = key.reshape(key.shape[0], -1).to(dtype=torch.int8)
    value_rows = value.reshape(value.shape[0], -1).to(dtype=torch.int8)
    slot_index = slots.to(dtype=torch.int64)
    key_pages.flatten(0, 1).index_copy_(0, slot_index, key_rows)
    value_pages.flatten(0, 1).index_copy_(0, slot_index, value_rows)


def kernel_pages_per_logical_block(logical_block_size: int, kernel_block_size: int = C8_KERNEL_BLOCK_SIZE) -> int:
    """Return how many FIA kernel pages sit inside one manager/GDN logical block."""
    if logical_block_size <= 0 or kernel_block_size <= 0 or logical_block_size % kernel_block_size:
        raise ValueError(
            "Logical block size must be a positive multiple of the kernel page size: "
            f"logical={logical_block_size}, kernel={kernel_block_size}."
        )
    if kernel_block_size > C8_FIA_MAX_PAGE_SIZE:
        raise ValueError(
            f"Native FIA kernel pages cannot exceed {C8_FIA_MAX_PAGE_SIZE} tokens, got {kernel_block_size}."
        )
    return logical_block_size // kernel_block_size


def kernel_pages_owned_by_logical_block(
    logical_block_id: int, logical_block_size: int, kernel_block_size: int = C8_KERNEL_BLOCK_SIZE
) -> list[int]:
    """Kernel pages freed with one logical block, kept grouped for GDN sharing."""
    pages_per_logical = kernel_pages_per_logical_block(logical_block_size, kernel_block_size)
    start = int(logical_block_id) * pages_per_logical
    return list(range(start, start + pages_per_logical))


def expand_logical_block_table(
    logical_table: torch.Tensor,
    logical_block_size: int,
    seq_lens: list[int],
    kernel_block_size: int = C8_KERNEL_BLOCK_SIZE,
) -> torch.Tensor:
    """Expand a manager block table into 128-token FIA kernel pages.

    Reverse or otherwise non-monotonic logical ids stay grouped: logical block
    ``L`` always maps to kernel pages ``[L * ratio, ..., L * ratio + ratio - 1]``.
    Unused tail kernel pages of a short last logical block are omitted from the
    FIA table. Native FIA is not called with 640-token physical pages.
    """
    rows = []
    max_kernel_pages = 0
    for row, length in enumerate(seq_lens):
        used_logical = (int(length) + logical_block_size - 1) // logical_block_size
        used_kernel = (int(length) + kernel_block_size - 1) // kernel_block_size
        kernel_ids: list[int] = []
        for logical_id in logical_table[row, :used_logical].tolist():
            kernel_ids.extend(kernel_pages_owned_by_logical_block(logical_id, logical_block_size, kernel_block_size))
        kernel_ids = kernel_ids[:used_kernel]
        rows.append(kernel_ids)
        max_kernel_pages = max(max_kernel_pages, len(kernel_ids))
    table = logical_table.new_zeros((logical_table.shape[0], max_kernel_pages))
    for row, kernel_ids in enumerate(rows):
        if kernel_ids:
            table[row, : len(kernel_ids)] = torch.tensor(kernel_ids, dtype=logical_table.dtype)
    return table


def map_logical_positions_to_kernel_slots(
    logical_slots: torch.Tensor,
    logical_block_size: int,
    kernel_block_size: int = C8_KERNEL_BLOCK_SIZE,
) -> torch.Tensor:
    """Map manager slots onto 128-token kernel pages, including cross-page tails."""
    pages_per_logical = kernel_pages_per_logical_block(logical_block_size, kernel_block_size)
    logical_ids = torch.div(logical_slots, logical_block_size, rounding_mode="floor")
    offsets = torch.remainder(logical_slots, logical_block_size)
    kernel_ids = logical_ids * pages_per_logical + torch.div(offsets, kernel_block_size, rounding_mode="floor")
    return kernel_ids * kernel_block_size + torch.remainder(offsets, kernel_block_size)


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
        query if query.ndim == 4 else query.unsqueeze(2),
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


def paged_attention_kwargs(
    query,
    key_pages,
    value_pages,
    block_table,
    seq_lens,
    *,
    num_heads,
    num_kv_heads,
    block_size,
    softmax_scale,
    key_scale=None,
    value_scale=None,
):
    """Build one paged FIA call. INT8 pages pass the static antiquant scales."""
    kwargs = {
        "query": query if query.ndim == 4 else query.unsqueeze(2),
        "key": key_pages,
        "value": value_pages,
        "block_table": block_table,
        "actual_seq_lengths_kv": seq_lens,
        "num_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "input_layout": "BNSD",
        "scale": softmax_scale,
        "block_size": block_size,
        "sparse_mode": 0,
    }
    if key_scale is not None:
        kwargs.update(
            key_antiquant_scale=key_scale,
            value_antiquant_scale=value_scale,
            antiquant_mode=0,
            key_antiquant_mode=0,
            value_antiquant_mode=0,
            inner_precise=1,
        )
    return kwargs


def prepare_paged_fia_runner(npu, kwargs, output_like):
    """Reuse one FIA workspace when the runtime exposes the max-workspace API."""
    get_workspace = getattr(npu, "_npu_fused_infer_attention_score_get_max_workspace", None)
    out_api = getattr(npu.npu_fused_infer_attention_score, "out", None)
    if get_workspace is None or out_api is None:
        def run():
            output, _ = npu.npu_fused_infer_attention_score(**kwargs)
            return output.squeeze(2)

        return run, None
    workspace = get_workspace(**kwargs)
    output = output_like.new_empty((*output_like.shape[:-1], 1, output_like.shape[-1]))
    softmax_lse = output_like.new_empty(1)

    def run():
        out_api(workspace=workspace, out=[output, softmax_lse], **kwargs)
        return output.squeeze(2)

    workspace_bytes = int(workspace.nbytes) if hasattr(workspace, "nbytes") else None
    return run, workspace_bytes
