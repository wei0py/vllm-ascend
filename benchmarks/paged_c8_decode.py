# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare native INT8 NZ/ND paged attention with BF16 on one Ascend card.

Flags:
  --int8-kv-layout ND     Use INT8 ND pages ``[pages, block, kv_heads * head]``.
  --read-only             Time attention-only reads of host-prefilled pages.
  --check-only            Validate numerics and skip timing.
  --map-logical-block-size 640
                          Expand each 640-token manager/GDN block into five
                          128-token FIA kernel pages. Native FIA is not given
                          640-token physical pages.

ND attention-only timing may use host-prefilled pages. Decode-step timing
quantizes the current token with the static per-channel scales and scatters it
in one Triton launch. CPU fallback still uses ``index_copy_``.
If 910B FIA still rejects the 16/4/256 INT8 ND shape, keep the engine on the
existing gather/QDQ path rather than wiring a 640-page FIA call.
"""

import argparse
import csv
import json
import statistics
import tempfile
import time
from dataclasses import dataclass
from itertools import accumulate, pairwise, product
from pathlib import Path

import torch

from vllm_ascend.attention.paged_c8 import (
    C8_NZ_LANE,
    c8_nz_view,
    decode_paged_c8,
    expand_logical_block_table,
    kernel_pages_per_logical_block,
    map_logical_positions_to_kernel_slots,
    paged_attention_kwargs,
    prepare_paged_fia_runner,
    quantize_c8_rows,
    write_c8_nd_pages,
    write_c8_pages,
)


@dataclass
class PageLayout:
    table: torch.Tensor
    slots: torch.Tensor
    latest_rows: torch.Tensor
    num_pages: int
    logical_table: torch.Tensor | None = None
    logical_block_size: int | None = None


def build_page_layout(lengths: list[int], block_size: int, logical_block_size: int | None = None) -> PageLayout:
    manager_block_size = logical_block_size or block_size
    pages_per_logical = kernel_pages_per_logical_block(manager_block_size, block_size)
    logical_counts = [(length + manager_block_size - 1) // manager_block_size for length in lengths]
    num_logical_pages = sum(logical_counts)
    logical_table = torch.zeros((len(lengths), max(logical_counts)), dtype=torch.int32)
    logical_slots = []
    logical_end = num_logical_pages
    for row, (length, count) in enumerate(zip(lengths, logical_counts, strict=True)):
        # Reverse the physical page order to exercise the block table.
        pages = torch.arange(logical_end - 1, logical_end - count - 1, -1)
        logical_table[row, :count] = pages.to(dtype=torch.int32)
        positions = torch.arange(length)
        logical_slots.append(
            pages[positions // manager_block_size] * manager_block_size + positions % manager_block_size
        )
        logical_end -= count
    latest_rows = torch.tensor(list(accumulate(lengths))) - 1
    manager_slots = torch.cat(logical_slots)
    if pages_per_logical == 1:
        return PageLayout(logical_table, manager_slots, latest_rows, num_logical_pages)
    kernel_table = expand_logical_block_table(logical_table, manager_block_size, lengths, block_size)
    kernel_slots = map_logical_positions_to_kernel_slots(manager_slots, manager_block_size, block_size)
    return PageLayout(
        kernel_table,
        kernel_slots,
        latest_rows,
        num_logical_pages * pages_per_logical,
        logical_table,
        manager_block_size,
    )


def build_c8_nd_pages(codes: torch.Tensor, layout: PageLayout, block_size: int) -> torch.Tensor:
    # Populate the physical slots on the host to isolate FIA from NPU scatter support.
    pages = torch.zeros((layout.num_pages, block_size, codes.shape[1] * codes.shape[2]), dtype=torch.int8)
    pages.flatten(0, 1).index_copy_(0, layout.slots, codes.cpu().flatten(1))
    return pages.npu()


def dense_reference(query, key, value):
    """FP32 GQA for one decode row, without expanding the KV heads."""
    heads = key.shape[1]
    grouped_query = query.float().reshape(heads, -1, query.shape[-1])
    logits = torch.einsum("hgd,thd->hgt", grouped_query, key.float()) * query.shape[-1] ** -0.5
    return torch.einsum("hgt,thd->hgd", logits.softmax(-1), value.float()).reshape_as(query)


def measure_pair(bf16, int8, *, warmup, iterations, rounds):
    funcs = {"bf16": bf16, "int8": int8}
    samples = {name: [] for name in funcs}
    for fn in funcs.values():
        for _ in range(warmup):
            fn()
    torch.npu.synchronize()
    for round_id in range(rounds):
        order = ("bf16", "int8") if round_id % 2 == 0 else ("int8", "bf16")
        for name in order:
            fn = funcs[name]
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            wall_start = time.perf_counter()
            for _ in range(iterations):
                fn()
            end.record()
            end.synchronize()
            samples[name].append(
                (start.elapsed_time(end) * 1000 / iterations, (time.perf_counter() - wall_start) * 1e6 / iterations)
            )
    result = {}
    for name, times in samples.items():
        result[name] = {
            "event_us": statistics.median(t[0] for t in times),
            "wall_us": statistics.median(t[1] for t in times),
        }
        if result[name]["event_us"] <= 0 or result[name]["wall_us"] <= 0:
            raise RuntimeError(f"Invalid {name} timing. Increase the number of measured iterations.")
    result["event_speedup"] = result["bf16"]["event_us"] / result["int8"]["event_us"]
    result["wall_speedup"] = result["bf16"]["wall_us"] / result["int8"]["wall_us"]
    return result


def kv_read_bytes(lengths, kv_heads, head_size, element_bytes):
    return sum(lengths) * kv_heads * head_size * 2 * element_bytes


HBM_PEAK_GBPS = 800.0
FLOOR_GBPS = 80.0
DISCRIMINANT_CASES = ((32, 2048), (8, 4096), (16, 2560))


def bandwidth_report(timing, lengths, kv_heads, head_size):
    """Convert attention time into effective GB/s. Floor points are not bandwidth conclusions."""
    bf16_bytes = kv_read_bytes(lengths, kv_heads, head_size, 2)
    int8_bytes = kv_read_bytes(lengths, kv_heads, head_size, 1)
    bf16_gbps = bf16_bytes / (timing["bf16"]["event_us"] * 1e-6) / 1e9
    int8_gbps = int8_bytes / (timing["int8"]["event_us"] * 1e-6) / 1e9
    # 910B4 HBM is about 800 GB/s. A result above that peak is a timing artifact, not bandwidth.
    above_peak = bf16_gbps > HBM_PEAK_GBPS or int8_gbps > HBM_PEAK_GBPS
    floor = bf16_gbps < FLOOR_GBPS or above_peak
    return {
        "path": "direct",
        "bf16_bytes": bf16_bytes,
        "int8_bytes": int8_bytes,
        "bf16_gbps": bf16_gbps,
        "int8_gbps": int8_gbps,
        "int8_bandwidth_efficiency": int8_gbps / bf16_gbps,
        "hbm_peak_gbps": HBM_PEAK_GBPS,
        "above_peak": above_peak,
        "floor_limited": floor,
        "bandwidth_bound": (not floor) and bf16_gbps >= 400,
    }


def marginal_bandwidth(previous, current):
    """Adjacent-point bandwidth. A flat time while bytes grow is a launch floor."""
    bf16_bytes = current["bandwidth"]["bf16_bytes"] - previous["bandwidth"]["bf16_bytes"]
    int8_bytes = current["bandwidth"]["int8_bytes"] - previous["bandwidth"]["int8_bytes"]
    bf16_us = current["attention_only"]["bf16"]["event_us"] - previous["attention_only"]["bf16"]["event_us"]
    int8_us = current["attention_only"]["int8"]["event_us"] - previous["attention_only"]["int8"]["event_us"]

    def gbps(delta_bytes, delta_us):
        if delta_bytes <= 0 or delta_us <= 0:
            return None
        return delta_bytes / (delta_us * 1e-6) / 1e9

    bf16_flat = current["attention_only"]["bf16"]["event_us"] < previous["attention_only"]["bf16"]["event_us"] * 1.1
    int8_flat = current["attention_only"]["int8"]["event_us"] < previous["attention_only"]["int8"]["event_us"] * 1.1
    floor = bf16_bytes > 0 and int8_bytes > 0 and bf16_flat and int8_flat
    bf16_gbps = gbps(bf16_bytes, bf16_us)
    int8_gbps = gbps(int8_bytes, int8_us)
    above_peak = any(value is not None and value > HBM_PEAK_GBPS for value in (bf16_gbps, int8_gbps))
    invalid = bf16_us <= 0 or int8_us <= 0 or above_peak
    return {
        "from_context": previous["context"],
        "to_context": current["context"],
        "bf16_bytes": bf16_bytes,
        "int8_bytes": int8_bytes,
        "bf16_delta_us": bf16_us,
        "int8_delta_us": int8_us,
        "bf16_gbps": None if invalid else bf16_gbps,
        "int8_gbps": None if invalid else int8_gbps,
        "above_peak": above_peak,
        "invalid": invalid,
        "floor_limited": floor or above_peak or invalid,
    }


def check_history_sentinel(read_int8, key_pages, value_pages, block_table):
    """The earliest page must affect the decode output. Otherwise the read skipped history."""
    baseline = read_int8().detach().clone()
    page = int(block_table[0, 0].item())
    saved_key = key_pages[page].clone()
    saved_value = value_pages[page].clone()
    key_pages[page].fill_(127)
    value_pages[page].fill_(-128)
    changed = read_int8().detach().clone()
    key_pages[page].copy_(saved_key)
    value_pages[page].copy_(saved_value)
    restored = read_int8().detach().clone()
    delta = (changed.float() - baseline.float()).abs().max().item()
    if delta <= 1e-4:
        raise RuntimeError(f"INT8 sentinel page did not change the decode output: max_abs {delta}")
    torch.testing.assert_close(restored.float(), baseline.float(), rtol=0.04, atol=0.02)
    return {"page": page, "max_abs_delta": delta}


def _kernel_field(row, *names):
    for name in names:
        if row.get(name):
            return row[name]
    return None


def profile_fia_kernels(fn):
    """Read FIA kernel names from kernel_details.csv. Missing profiler support is reported, not fatal."""
    try:
        import torch_npu

        trace_dir = tempfile.mkdtemp(prefix="fia-profile-")
        with torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(trace_dir),
        ):
            fn()
            torch.npu.synchronize()
        details = sorted(Path(trace_dir).rglob("kernel_details.csv"))
        if not details:
            return {"kernels": [], "tiling_key": None, "profiler_error": "kernel_details.csv missing"}
        rows = []
        with details[0].open(newline="") as handle:
            for row in csv.DictReader(handle):
                name = _kernel_field(row, "Name", "Op Name", "Kernel Name", "name") or ""
                if any(token in name for token in ("Attention", "FIA", "FusedInfer")):
                    rows.append(
                        {
                            "name": name,
                            "duration_us": _kernel_field(row, "Duration(us)", "Task Duration(us)", "duration_us"),
                            "aicore_time_us": _kernel_field(row, "aicore_time(us)", "Aicore Time(us)"),
                            "aiv_time_us": _kernel_field(row, "aiv_time(us)", "Aiv Time(us)"),
                        }
                    )
        return {
            "kernels": sorted({row["name"] for row in rows}),
            "kernel_rows": rows[:32],
            "tiling_key": None,
        }
    except Exception as error:
        return {"kernels": [], "tiling_key": None, "profiler_error": str(error)}


def measure_repeated_fia(fn, *, warmup, iterations, rounds):
    """Time one FIA call against two back-to-back calls on the same pages."""

    def pair():
        fn()
        fn()

    single = []
    paired = []
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    for _ in range(rounds):
        for bucket, call, count in ((single, fn, 1), (paired, pair, 2)):
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                call()
            end.record()
            end.synchronize()
            bucket.append(start.elapsed_time(end) * 1000 / iterations)
    single_us = statistics.median(single)
    pair_us = statistics.median(paired)
    return {
        "single_event_us": single_us,
        "pair_event_us": pair_us,
        "extra_launch_us": pair_us - single_us,
    }


def measure_lse_merge(batch, heads, head_size, device, *, warmup, iterations, rounds):
    """Time npu_attention_update on two decode outputs. A missing op is reported, not fatal."""
    try:
        import torch_npu

        output = torch.zeros((batch, heads, head_size), device=device, dtype=torch.bfloat16)
        lse = torch.zeros((batch, heads, 1), device=device, dtype=torch.float32)

        def merge():
            torch_npu.npu_attention_update((lse, lse), (output, output), 0)

        samples = []
        for _ in range(warmup):
            merge()
        torch.npu.synchronize()
        for _ in range(rounds):
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                merge()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / iterations)
        return {"event_us": statistics.median(samples)}
    except Exception as error:
        return {"event_us": None, "merge_error": str(error)}


def allocate_case(args, lengths, npu):
    """Prepare the chosen page layout and validate FIA against same-value controls."""
    # ND pages stay host-prefilled for attention-only A/B. Decode-step writes the
    # current token with the fused quantize-and-scatter path.
    layout = build_page_layout(lengths, args.block_size, getattr(args, "map_logical_block_size", None))
    generator = torch.Generator().manual_seed(args.seed)
    head_shape = (args.kv_heads, args.head_size)

    def inputs(rows):
        return torch.randn((rows, *head_shape), generator=generator, dtype=torch.bfloat16).npu()

    key, value = inputs(sum(lengths)), inputs(sum(lengths))
    query = torch.randn((len(lengths), args.heads, args.head_size), generator=generator, dtype=torch.bfloat16).npu()
    query_bnsd = query.unsqueeze(2)
    # Separate synthetic calibration samples, shared for all resident tokens
    # in each channel. Timed reads use the layer-static scale representation.
    k_scale, v_scale = (
        (inputs(512).abs().float().amax(dim=0, keepdim=True) * (1.25 / 127)).to(torch.bfloat16) for _ in range(2)
    )
    k_inv, v_inv = k_scale.reciprocal(), v_scale.reciprocal()
    k_offset, v_offset = torch.zeros_like(k_scale), torch.zeros_like(v_scale)
    k_codes = quantize_c8_rows(key, k_inv, k_offset)
    v_codes = quantize_c8_rows(value, v_inv, v_offset)

    page_shape = (layout.num_pages, args.block_size, *head_shape)
    bf16_pages = tuple(torch.zeros(page_shape, dtype=torch.bfloat16, device=query.device) for _ in range(2))
    bf16_views = tuple(page.flatten(2) for page in bf16_pages)
    use_nd = args.int8_kv_layout == "ND"
    read_only = bool(getattr(args, "read_only", False))
    if use_nd:
        # Host-prefilled pages isolate attention-only A/B from the write path.
        c8_pages = tuple(build_c8_nd_pages(codes, layout, args.block_size) for codes in (k_codes, v_codes))
    else:
        c8_pages = tuple(
            c8_nz_view(torch.zeros(page_shape, dtype=torch.int8, device=query.device), *head_shape, args.block_size)
            for _ in range(2)
        )
    block_table = layout.table.npu()
    slot_indices = layout.slots.npu()
    current_rows = layout.latest_rows.npu()
    prefix = torch.ones(sum(lengths), dtype=torch.bool)
    prefix[layout.latest_rows] = False
    prefix_rows = torch.arange(sum(lengths))[prefix].npu()
    prefix_slots = slot_indices.index_select(0, prefix_rows)
    current_slots = slot_indices.index_select(0, current_rows)
    k_current, v_current = (data.index_select(0, current_rows) for data in (key, value))
    score_scale = args.head_size**-0.5
    query_ends = list(range(1, len(lengths) + 1))
    scale_shape = (args.kv_heads, 1, args.head_size)
    if use_nd:
        # FIA expects a leading singleton dimension for ND per-channel scales.
        scale_shape = (1, *scale_shape)
    k_ascend_scale, v_ascend_scale = (scale.view(scale_shape) for scale in (k_scale, v_scale))

    def write_bf16(k, v, slots):
        npu.npu_scatter_pa_kv_cache(
            key=k, value=v, key_cache=bf16_pages[0], value_cache=bf16_pages[1], slot_mapping=slots, cache_mode="Norm"
        )

    def write_bf16_current():
        write_bf16(k_current, v_current, current_slots)

    def read_bf16():
        output, _ = npu.npu_fused_infer_attention_score(
            query=query,
            key=bf16_views[0],
            value=bf16_views[1],
            block_table=block_table,
            input_layout="TND",
            block_size=args.block_size,
            actual_seq_lengths=query_ends,
            actual_seq_lengths_kv=lengths,
            num_key_value_heads=args.kv_heads,
            num_heads=args.heads,
            scale=score_scale,
            sparse_mode=0,
        )
        return output.reshape_as(query)

    def read_bf16_bnsd():
        output, _ = npu.npu_fused_infer_attention_score(
            query=query_bnsd,
            key=bf16_views[0],
            value=bf16_views[1],
            block_table=block_table,
            input_layout="BNSD",
            block_size=args.block_size,
            actual_seq_lengths_kv=lengths,
            num_key_value_heads=args.kv_heads,
            num_heads=args.heads,
            scale=score_scale,
            sparse_mode=0,
        )
        return output.reshape_as(query)

    def read_int8():
        return decode_paged_c8(
            query_bnsd,
            *c8_pages,
            k_ascend_scale,
            v_ascend_scale,
            block_table,
            lengths,
            num_heads=args.heads,
            num_kv_heads=args.kv_heads,
            block_size=args.block_size,
            softmax_scale=score_scale,
        )

    read_bf16_bnsd_timed, bf16_workspace = prepare_paged_fia_runner(
        npu,
        paged_attention_kwargs(
            query_bnsd,
            bf16_views[0],
            bf16_views[1],
            block_table,
            lengths,
            num_heads=args.heads,
            num_kv_heads=args.kv_heads,
            block_size=args.block_size,
            softmax_scale=score_scale,
        ),
        query,
    )
    read_int8_timed, int8_workspace = prepare_paged_fia_runner(
        npu,
        paged_attention_kwargs(
            query_bnsd,
            *c8_pages,
            block_table,
            lengths,
            num_heads=args.heads,
            num_kv_heads=args.kv_heads,
            block_size=args.block_size,
            softmax_scale=score_scale,
            key_scale=k_ascend_scale,
            value_scale=v_ascend_scale,
        ),
        query,
    )

    def step_bf16():
        write_bf16(k_current, v_current, current_slots)
        return read_bf16()

    def quant_write_int8():
        # Fused static-scale quant plus the current-token page write.
        if use_nd:
            from vllm_ascend.ops.triton.c8_nd_write import quantize_write_c8_nd_pages

            quantize_write_c8_nd_pages(
                k_current, v_current, *c8_pages, current_slots, k_inv, v_inv, k_offset, v_offset
            )
            return
        current_k_codes = quantize_c8_rows(k_current, k_inv, k_offset)
        current_v_codes = quantize_c8_rows(v_current, v_inv, v_offset)
        write_c8_pages(current_k_codes, current_v_codes, *c8_pages, current_slots)

    def step_int8():
        quant_write_int8()
        return read_int8()

    if use_nd:
        native = (read_int8() if read_only else step_int8()).cpu()
    else:
        write_c8_pages(
            k_codes.index_select(0, prefix_rows), v_codes.index_select(0, prefix_rows), *c8_pages, prefix_slots
        )
        native = step_int8().cpu()
    # Build a paged BF16 control from the exact same stored codes and scales
    # so the operator comparison is independent of the quantization error.
    k_restored = (k_codes.float() * k_scale.float()).bfloat16()
    v_restored = (v_codes.float() * v_scale.float()).bfloat16()
    write_bf16(k_restored, v_restored, slot_indices)
    control = read_bf16().cpu()
    if use_nd:
        torch.testing.assert_close(read_bf16_bnsd().cpu().float(), control.float(), rtol=0.04, atol=0.02)
        torch.testing.assert_close(read_int8_timed().cpu().float(), native.float(), rtol=0.04, atol=0.02)
    difference = native.float() - control.float()
    torch.testing.assert_close(native.float(), control.float(), rtol=0.04, atol=0.02)
    max_relative_l2 = (
        (difference.flatten(1).norm(dim=1) / control.float().flatten(1).norm(dim=1).clamp_min(1e-8)).max().item()
    )
    if max_relative_l2 > 0.03:
        raise RuntimeError(
            f"Native C8 differs from the same-value BF16 control: worst relative L2 {max_relative_l2:.4f}"
        )
    # Cross-check page order and GQA against a dense FP32 reference for the
    # first and last request, including the freshly appended current token.
    offsets = [0, *accumulate(lengths)]
    for row in sorted({0, len(lengths) - 1}):
        start, end = offsets[row : row + 2]
        ref = dense_reference(query[row].cpu(), k_restored[start:end].cpu(), v_restored[start:end].cpu())
        torch.testing.assert_close(native[row].float(), ref, rtol=0.04, atol=0.02)
    write_bf16(key.index_select(0, prefix_rows), value.index_select(0, prefix_rows), prefix_slots)
    original = step_bf16().cpu().float()
    accuracy = {
        "max_abs_vs_bf16_with_same_quantized_values": difference.abs().max().item(),
        "worst_request_relative_l2_vs_bf16_with_same_quantized_values": max_relative_l2,
        "relative_l2_vs_original_bf16": (native.float() - original).norm().item() / max(original.norm().item(), 1e-8),
    }
    memory = {
        "bf16_page_bytes": sum(page.nbytes for page in bf16_pages),
        "int8_page_bytes": sum(page.nbytes for page in c8_pages),
        "int8_read_scale_bytes": k_scale.nbytes + v_scale.nbytes,
    }
    decode_step = None if use_nd and read_only else step_int8
    write_step = None if use_nd and read_only else quant_write_int8
    timed_reads = (read_bf16_bnsd_timed, read_int8_timed) if use_nd else (read_bf16, read_int8)
    workspaces = {"bf16_bnsd": bf16_workspace, "int8_nd": int8_workspace}
    sentinel = None
    if use_nd and query.device.type == "npu":
        sentinel = check_history_sentinel(read_int8, c8_pages[0], c8_pages[1], block_table)

    def read_int8_groups(groups):
        if len(lengths) % groups:
            raise ValueError("Batch split needs a request count divisible by the group count.")
        width = len(lengths) // groups
        outputs = []
        for group in range(groups):
            rows = slice(group * width, (group + 1) * width)
            outputs.append(
                decode_paged_c8(
                    query_bnsd[rows],
                    *c8_pages,
                    k_ascend_scale,
                    v_ascend_scale,
                    block_table[rows],
                    lengths[rows],
                    num_heads=args.heads,
                    num_kv_heads=args.kv_heads,
                    block_size=args.block_size,
                    softmax_scale=score_scale,
                )
            )
        return torch.cat(outputs, dim=0)

    return (
        read_bf16,
        read_int8,
        step_bf16,
        decode_step,
        accuracy,
        memory,
        write_bf16_current,
        write_step,
        timed_reads,
        workspaces,
        sentinel,
        read_int8_groups,
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--contexts", type=int, nargs="+", default=[512, 2048, 4096])
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--head-size", type=int, default=256)
    parser.add_argument(
        "--int8-kv-layout",
        type=str.upper,
        choices=("NZ", "ND"),
        default="NZ",
        help="INT8 page layout. ND uses [pages, block, kv_heads * head] pages.",
    )
    parser.add_argument("--check-only", action="store_true", help="Validate paged attention and skip timing.")
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="Time attention-only reads. ND may use host-prefilled pages.",
    )
    parser.add_argument(
        "--map-logical-block-size",
        type=int,
        default=None,
        help="Expand each logical manager/GDN block into --block-size FIA kernel pages.",
    )
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--cliff-scan",
        action="store_true",
        help="Sweep c16 contexts 1024..4096 on the direct ND path to locate the bandwidth cliff.",
    )
    parser.add_argument("--profile-fia", action="store_true", help="Record FIA kernel names for each timed case.")
    parser.add_argument(
        "--discriminant",
        action="store_true",
        help="Run c32/2048, c8/4096 and c16/2560 to see whether the INT8 cliff follows context or total bytes.",
    )
    parser.add_argument(
        "--batch-split",
        action="store_true",
        help="Time c16/16384 as 1, 2, 4 and 8 request groups on the same INT8 pages.",
    )
    args = parser.parse_args()
    if sum(bool(flag) for flag in (args.cliff_scan, args.discriminant, args.batch_split)) > 1:
        parser.error("Use only one of --cliff-scan, --discriminant or --batch-split.")
    if args.cliff_scan:
        args.batch_sizes = [16]
        args.contexts = [1024, 1536, 2048, 2560, 3072, 4096]
        args.read_only = True
        args.int8_kv_layout = "ND"
    if args.discriminant:
        args.read_only = True
        args.int8_kv_layout = "ND"
    if args.batch_split:
        args.batch_sizes = [16]
        args.contexts = [16384]
        args.read_only = True
        args.int8_kv_layout = "ND"
    dims = [*args.batch_sizes, *args.contexts, args.block_size, args.heads, args.kv_heads, args.head_size]
    if min(dims) <= 0 or args.heads % args.kv_heads:
        parser.error("Use positive shapes and a whole GQA ratio.")
    if args.int8_kv_layout == "NZ" and (args.block_size % C8_NZ_LANE or args.head_size % C8_NZ_LANE):
        parser.error("Use block/head sizes that are multiples of 32 for NZ.")
    if args.map_logical_block_size is not None:
        try:
            kernel_pages_per_logical_block(args.map_logical_block_size, args.block_size)
        except ValueError as error:
            parser.error(str(error))
        if args.block_size > 512:
            parser.error("Native FIA kernel pages cannot exceed 512 tokens; map 640-token blocks onto 128-token pages.")
    if min(args.warmup, args.iterations, args.rounds) < 1:
        parser.error("Use positive warmup, iteration and repeat counts.")
    return args


@torch.inference_mode()
def main():
    args = parse_args()
    if not args.dry_run:
        import torch_npu

        torch.npu.set_device(args.device)
    pairs = list(DISCRIMINANT_CASES) if args.discriminant else list(product(args.batch_sizes, args.contexts))
    timed_cases = []
    for batch, context in pairs:
        lengths = [max(1, context - (i % 4) * 32) for i in range(batch)]
        case = {
            "batch_size": batch,
            "context": context,
            "lengths": lengths,
            "block_size": args.block_size,
            "num_heads": args.heads,
            "num_kv_heads": args.kv_heads,
            "head_size": args.head_size,
            "int8_kv_layout": args.int8_kv_layout,
            "check_only": args.check_only,
            "read_only": args.read_only,
        }
        if args.map_logical_block_size is not None:
            layout = build_page_layout(lengths, args.block_size, args.map_logical_block_size)
            case["logical_block_size"] = args.map_logical_block_size
            case["kernel_pages_per_logical_block"] = args.map_logical_block_size // args.block_size
            case["fia_block_size"] = args.block_size
            case["logical_block_table"] = layout.logical_table.tolist()
            case["kernel_block_table"] = layout.table.tolist()
            case["fia_accepts_640_physical_pages"] = False
        if not args.dry_run:
            try:
                allocated = allocate_case(args, lengths, torch_npu)
                rb, ri, wb, wi, case["accuracy"], case["memory"], write_bf16_current, quant_write, timed, workspaces = (
                    allocated[:10]
                )
                case["fia_workspace_bytes"] = workspaces
                case["history_sentinel"] = allocated[10]
                read_int8_groups = allocated[11]
                if not args.check_only:
                    options = dict(warmup=args.warmup, iterations=args.iterations, rounds=args.rounds)
                    case["attention_only"] = measure_pair(rb, ri, **options)
                    case["bandwidth"] = bandwidth_report(
                        case["attention_only"], lengths, args.kv_heads, args.head_size
                    )
                    if args.int8_kv_layout == "ND":
                        case["attention_only_bnsd"] = measure_pair(timed[0], timed[1], **options)
                        case["bandwidth_bnsd"] = bandwidth_report(
                            case["attention_only_bnsd"], lengths, args.kv_heads, args.head_size
                        )
                        case["bandwidth_bnsd"]["path"] = "workspace_bnsd"
                    if args.profile_fia:
                        case["fia_profile"] = profile_fia_kernels(ri)
                    if args.batch_split:
                        baseline = ri().detach().clone()
                        splits = []
                        for groups in (1, 2, 4, 8):
                            output = read_int8_groups(groups)
                            torch.testing.assert_close(output.float(), baseline.float(), rtol=0.04, atol=0.02)
                            splits.append(
                                {
                                    "groups": groups,
                                    "requests_per_group": batch // groups,
                                    "event_us": measure_repeated_fia(
                                        lambda groups=groups: read_int8_groups(groups), **options
                                    )["single_event_us"],
                                }
                            )
                        case["batch_split"] = splits
                    if args.discriminant and batch == 16 and context == 2560:
                        case["repeated_fia"] = measure_repeated_fia(ri, **options)
                        case["lse_merge"] = measure_lse_merge(
                            batch, args.heads, args.head_size, torch.device("npu", args.device), **options
                        )
                    if args.int8_kv_layout == "ND" and quant_write is not None:
                        case["quant_write"] = measure_pair(write_bf16_current, quant_write, **options)
                    if wi is not None:
                        case["decode_step"] = measure_pair(wb, wi, **options)
            except (RuntimeError, AssertionError) as error:
                raise RuntimeError(f"Native C8 probe failed for {case}") from error
        if args.cliff_scan and "attention_only" in case:
            timed_cases.append(case)
            if len(timed_cases) > 1:
                case["marginal_bandwidth"] = marginal_bandwidth(timed_cases[-2], timed_cases[-1])
        print(json.dumps(case), flush=True)
    if args.cliff_scan and len(timed_cases) > 1:
        print(
            json.dumps(
                {
                    "cliff_scan_marginal": [
                        marginal_bandwidth(previous, current)
                        for previous, current in pairwise(timed_cases)
                    ]
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
