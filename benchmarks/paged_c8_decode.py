# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare native INT8 NZ with BF16 attention or check INT8 ND reads on one Ascend card."""

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from itertools import accumulate, product

import torch

from vllm_ascend.attention.paged_c8 import C8_NZ_LANE, c8_nz_view, decode_paged_c8, quantize_c8_rows, write_c8_pages


@dataclass
class PageLayout:
    table: torch.Tensor
    slots: torch.Tensor
    latest_rows: torch.Tensor
    num_pages: int


def build_page_layout(lengths: list[int], block_size: int) -> PageLayout:
    page_counts = [(length + block_size - 1) // block_size for length in lengths]
    num_pages = sum(page_counts)
    table = torch.zeros((len(lengths), max(page_counts)), dtype=torch.int32)
    slots = []
    page_end = num_pages
    for row, (length, count) in enumerate(zip(lengths, page_counts, strict=True)):
        # Reverse the physical page order to exercise the block table.
        pages = torch.arange(page_end - 1, page_end - count - 1, -1)
        table[row, :count] = pages
        positions = torch.arange(length)
        slots.append(pages[positions // block_size] * block_size + positions % block_size)
        page_end -= count
    latest_rows = torch.tensor(list(accumulate(lengths))) - 1
    return PageLayout(table, torch.cat(slots), latest_rows, num_pages)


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


def allocate_case(args, lengths, npu):
    """Prepare the chosen page layout and validate FIA against same-value controls."""
    layout = build_page_layout(lengths, args.block_size)
    generator = torch.Generator().manual_seed(args.seed)
    head_shape = (args.kv_heads, args.head_size)

    def inputs(rows):
        return torch.randn((rows, *head_shape), generator=generator, dtype=torch.bfloat16).npu()

    key, value = inputs(sum(lengths)), inputs(sum(lengths))
    query = torch.randn((len(lengths), args.heads, args.head_size), generator=generator, dtype=torch.bfloat16).npu()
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
    if use_nd:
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

    def read_int8():
        return decode_paged_c8(
            query,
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

    def step_bf16():
        write_bf16(k_current, v_current, current_slots)
        return read_bf16()

    def step_int8():
        current_k_codes = quantize_c8_rows(k_current, k_inv, k_offset)
        current_v_codes = quantize_c8_rows(v_current, v_inv, v_offset)
        write_c8_pages(current_k_codes, current_v_codes, *c8_pages, current_slots)
        return read_int8()

    if use_nd:
        native = read_int8().cpu()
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
    return read_bf16, read_int8, step_bf16, None if use_nd else step_int8, accuracy, memory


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
        "--int8-kv-layout", type=str.upper, choices=("NZ", "ND"), default="NZ", help="Use ND with --check-only."
    )
    parser.add_argument("--check-only", action="store_true", help="Validate paged attention and skip timing.")
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    dims = [*args.batch_sizes, *args.contexts, args.block_size, args.heads, args.kv_heads, args.head_size]
    if min(dims) <= 0 or args.heads % args.kv_heads:
        parser.error("Use positive shapes and a whole GQA ratio.")
    if args.int8_kv_layout == "NZ" and (args.block_size % C8_NZ_LANE or args.head_size % C8_NZ_LANE):
        parser.error("Use block/head sizes that are multiples of 32 for NZ.")
    if args.int8_kv_layout == "ND" and not args.check_only:
        parser.error("INT8 ND requires --check-only because its pages are populated on the host.")
    if min(args.warmup, args.iterations, args.rounds) < 1:
        parser.error("Use positive warmup, iteration and repeat counts.")
    return args


@torch.inference_mode()
def main():
    args = parse_args()
    if not args.dry_run:
        import torch_npu

        torch.npu.set_device(args.device)
    for batch, context in product(args.batch_sizes, args.contexts):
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
        }
        if not args.dry_run:
            try:
                rb, ri, wb, wi, case["accuracy"], case["memory"] = allocate_case(args, lengths, torch_npu)
                if not args.check_only:
                    options = dict(warmup=args.warmup, iterations=args.iterations, rounds=args.rounds)
                    case["attention_only"] = measure_pair(rb, ri, **options)
                    case["decode_step"] = measure_pair(wb, wi, **options)
            except (RuntimeError, AssertionError) as error:
                raise RuntimeError(f"Native C8 probe failed for {case}") from error
        print(json.dumps(case), flush=True)


if __name__ == "__main__":
    main()
