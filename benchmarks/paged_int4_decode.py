# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare fused INT4 paged decode with BF16 FIA and MixKV INT4 gather+FIA."""

import argparse
import importlib.util
import json
import statistics
import time
from dataclasses import dataclass
from itertools import accumulate, product
from pathlib import Path

import torch

_INT4_OPS = Path(__file__).resolve().parents[1] / "vllm_ascend" / "ops" / "triton" / "int4_paged_decode.py"
_SPEC = importlib.util.spec_from_file_location("int4_paged_decode", _INT4_OPS)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)
fused_int4_paged_decode = _MODULE.fused_int4_paged_decode
int4_paged_decode_attention = _MODULE.int4_paged_decode_attention
read_int4_pages = _MODULE.read_int4_pages
write_int4_pages = _MODULE.write_int4_pages
dequantize_int4_group_rows = _MODULE.dequantize_int4_group_rows
quantize_int4_group_rows = _MODULE.quantize_int4_group_rows
dequantize_int4_rows = _MODULE.dequantize_int4_rows
quantize_int4_rows = _MODULE.quantize_int4_rows
dequantize_int4_k_per_channel = _MODULE.dequantize_int4_k_per_channel
quantize_int4_k_per_channel = _MODULE.quantize_int4_k_per_channel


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
        pages = torch.arange(page_end - 1, page_end - count - 1, -1)
        table[row, :count] = pages
        positions = torch.arange(length)
        slots.append(pages[positions // block_size] * block_size + positions % block_size)
        page_end -= count
    latest_rows = torch.tensor(list(accumulate(lengths))) - 1
    return PageLayout(table, torch.cat(slots), latest_rows, num_pages)


def page_memory(num_pages: int, block_size: int, kv_heads: int, head_size: int) -> dict[str, int]:
    allocated = 2 * num_pages * block_size * kv_heads * head_size * 2
    logical_int4 = 2 * num_pages * block_size * kv_heads * (head_size // 2 + 4)
    return {
        "bf16_page_bytes": allocated,
        "int4_allocated_page_bytes": allocated,
        "int4_logical_page_bytes_including_scales": logical_int4,
    }


def dense_reference(query, key, value):
    heads = key.shape[1]
    grouped_query = query.float().reshape(heads, -1, query.shape[-1])
    logits = torch.einsum("hgd,thd->hgt", grouped_query, key.float()) * query.shape[-1] ** -0.5
    return torch.einsum("hgt,thd->hgd", logits.softmax(-1), value.float()).reshape_as(query)


def measure_paths(paths, *, warmup, iterations, rounds):
    samples = {name: [] for name in paths}
    for fn in paths.values():
        for _ in range(warmup):
            fn()
    torch.npu.synchronize()
    names = tuple(paths)
    for round_id in range(rounds):
        order = names[round_id % len(names) :] + names[: round_id % len(names)]
        for name in order:
            fn = paths[name]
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
    baseline = result["bf16"]["event_us"]
    for name in paths:
        result[f"{name}_vs_bf16"] = baseline / result[name]["event_us"]
    return result


def _gather_int4_history(cache, table, lengths, block_size):
    positions = [torch.arange(length, device=table.device) for length in lengths]
    pages = torch.cat([table[row, pos // block_size].long() for row, pos in enumerate(positions)])
    offsets = torch.cat([pos % block_size for pos in positions])
    restored = read_int4_pages(cache, pages, offsets)
    parts = []
    start = 0
    for length in lengths:
        parts.append(restored[start : start + length])
        start += length
    return torch.cat(parts)


def allocate_case(args, lengths, npu):
    """Prepare BF16 and INT4 pages and validate the three decode paths."""
    layout = build_page_layout(lengths, args.block_size)
    generator = torch.Generator().manual_seed(args.seed)
    kv_shape = (args.kv_heads, args.head_size)

    def activations(rows):
        return torch.randn((rows, *kv_shape), generator=generator, dtype=torch.bfloat16)

    total = sum(lengths)
    key, value = activations(total), activations(total)
    query = torch.randn((len(lengths), args.heads, args.head_size), generator=generator, dtype=torch.bfloat16)
    page_shape = (layout.num_pages, args.block_size, *kv_shape)
    bf16_pages = tuple(torch.zeros(page_shape, dtype=torch.bfloat16) for _ in range(2))
    int4_pages = tuple(torch.zeros(page_shape, dtype=torch.bfloat16) for _ in range(2))
    pages = layout.slots // args.block_size
    offsets = layout.slots % args.block_size
    for cache, data in zip(bf16_pages, (key, value), strict=True):
        cache[pages, offsets] = data
    for cache, data in zip(int4_pages, (key, value), strict=True):
        write_int4_pages(cache, pages, offsets, data)

    query_npu = query.npu()
    bf16_npu = tuple(page.npu() for page in bf16_pages)
    int4_npu = tuple(page.npu() for page in int4_pages)
    table_npu = layout.table.npu()
    seq_lens_npu = torch.tensor(lengths, dtype=torch.int32).npu()
    query_ends = list(range(1, len(lengths) + 1))
    score_scale = args.head_size**-0.5
    bf16_views = tuple(page.flatten(2) for page in bf16_npu)

    def read_bf16():
        output, _ = npu.npu_fused_infer_attention_score(
            query=query_npu,
            key=bf16_views[0],
            value=bf16_views[1],
            block_table=table_npu,
            input_layout="TND",
            block_size=args.block_size,
            actual_seq_lengths=query_ends,
            actual_seq_lengths_kv=lengths,
            num_key_value_heads=args.kv_heads,
            num_heads=args.heads,
            scale=score_scale,
            sparse_mode=0,
        )
        return output.reshape_as(query_npu)

    def read_int4_gather():
        keys = _gather_int4_history(int4_npu[0], table_npu, lengths, args.block_size)
        values = _gather_int4_history(int4_npu[1], table_npu, lengths, args.block_size)
        output, _ = npu.npu_fused_infer_attention_score(
            query=query_npu,
            key=keys,
            value=values,
            num_heads=args.heads,
            num_key_value_heads=args.kv_heads,
            input_layout="TND",
            scale=score_scale,
            actual_seq_lengths=query_ends,
            actual_seq_lengths_kv=list(accumulate(lengths)),
            atten_mask=None,
            sparse_mode=0,
        )
        return output.reshape_as(query_npu)

    def read_int4_fused():
        return fused_int4_paged_decode(
            query_npu, int4_npu[0], int4_npu[1], table_npu, seq_lens_npu, softmax_scale=score_scale
        )

    bf16_out = read_bf16().cpu()
    gather_out = read_int4_gather().cpu()
    fused_out = read_int4_fused().cpu()
    restored_k = _gather_int4_history(int4_pages[0], layout.table, lengths, args.block_size)
    restored_v = _gather_int4_history(int4_pages[1], layout.table, lengths, args.block_size)
    offsets = [0, *accumulate(lengths)]
    dense = []
    for row in range(len(lengths)):
        start, end = offsets[row : row + 2]
        dense.append(dense_reference(query[row], restored_k[start:end], restored_v[start:end]))
    dense_out = torch.stack(dense)
    cpu_ref = int4_paged_decode_attention(query, int4_pages[0], int4_pages[1], layout.table, torch.tensor(lengths))
    # Both CPU paths restore INT4 to BF16, then accumulate in FP32 and cast back.
    # Long contexts differ by about one BF16 ulp, so the oracle check uses the
    # same BF16 attention tolerance as the NPU paths.
    torch.testing.assert_close(cpu_ref.float(), dense_out.float(), rtol=0.02, atol=0.02)
    torch.testing.assert_close(gather_out.float(), dense_out.float(), rtol=0.04, atol=0.02)
    torch.testing.assert_close(fused_out.float(), cpu_ref.float(), rtol=0.04, atol=0.02)
    group_k, group_k_scale = quantize_int4_group_rows(key)
    group_v, group_v_scale = quantize_int4_group_rows(value)
    restored_group_k = dequantize_int4_group_rows(group_k, group_k_scale)
    restored_group_v = dequantize_int4_group_rows(group_v, group_v_scale)
    group_dense = []
    bf16_dense = []
    for row in range(len(lengths)):
        start, end = offsets[row : row + 2]
        group_dense.append(dense_reference(query[row], restored_group_k[start:end], restored_group_v[start:end]))
        bf16_dense.append(dense_reference(query[row], key[start:end], value[start:end]))
    group_out = torch.stack(group_dense)
    bf16_ref = torch.stack(bf16_dense)
    row_k, row_k_scale = quantize_int4_rows(key)
    row_v, row_v_scale = quantize_int4_rows(value)
    restored_row_k = dequantize_int4_rows(row_k, row_k_scale)
    restored_row_v = dequantize_int4_rows(row_v, row_v_scale)
    channel_k, channel_k_scale = quantize_int4_k_per_channel(key)
    restored_channel_k = dequantize_int4_k_per_channel(channel_k, channel_k_scale)

    def attention_l2(restored_key, restored_value):
        outputs = []
        for row in range(len(lengths)):
            start, end = offsets[row : row + 2]
            outputs.append(dense_reference(query[row], restored_key[start:end], restored_value[start:end]))
        stacked = torch.stack(outputs)
        return (stacked.float() - bf16_ref.float()).norm().item() / max(bf16_ref.float().norm().item(), 1e-8)

    k_only_l2 = attention_l2(restored_row_k, value)
    v_only_l2 = attention_l2(key, restored_row_v)
    channel_l2 = attention_l2(restored_channel_k, restored_row_v)
    accuracy = {
        "max_abs_cpu_ref_vs_dense_int4": (cpu_ref.float() - dense_out.float()).abs().max().item(),
        "max_abs_gather_vs_dense_int4": (gather_out.float() - dense_out.float()).abs().max().item(),
        "max_abs_fused_vs_cpu_ref": (fused_out.float() - cpu_ref.float()).abs().max().item(),
        "relative_l2_fused_vs_bf16": (fused_out.float() - bf16_out.float()).norm().item()
        / max(bf16_out.float().norm().item(), 1e-8),
        "relative_l2_group32_vs_bf16": (group_out.float() - bf16_ref.float()).norm().item()
        / max(bf16_ref.float().norm().item(), 1e-8),
        "relative_l2_k_only_vs_bf16": k_only_l2,
        "relative_l2_v_only_vs_bf16": v_only_l2,
        "relative_l2_k_channel_v_token_vs_bf16": channel_l2,
        "speed_path_frozen": True,
    }
    memory = page_memory(layout.num_pages, args.block_size, args.kv_heads, args.head_size)
    paths = {"bf16": read_bf16, "int4_gather": read_int4_gather, "int4_fused": read_int4_fused}
    return paths, accuracy, memory


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[4, 16])
    parser.add_argument("--contexts", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--head-size", type=int, default=256)
    parser.add_argument("--check-only", action="store_true", help="Validate the three paths and skip timing.")
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    dims = [*args.batch_sizes, *args.contexts, args.block_size, args.heads, args.kv_heads, args.head_size]
    if min(dims) <= 0 or args.heads % args.kv_heads:
        parser.error("Use positive shapes and a whole GQA ratio.")
    if args.block_size % 16 or args.head_size not in (64, 128, 256):
        parser.error("Use a page size divisible by 16 and head size 64, 128 or 256.")
    if min(args.warmup, args.iterations, args.rounds) < 1:
        parser.error("Use positive warmup, iteration and repeat counts.")
    return args


@torch.inference_mode()
def main(argv=None):
    args = parse_args(argv)
    if not args.dry_run:
        import torch_npu

        torch.npu.set_device(args.device)
    reports = []
    for batch, context in product(args.batch_sizes, args.contexts):
        lengths = [max(1, context - (i % 4) * 32) for i in range(batch)]
        layout = build_page_layout(lengths, args.block_size)
        case = {
            "batch_size": batch,
            "context": context,
            "lengths": lengths,
            "block_size": args.block_size,
            "num_heads": args.heads,
            "num_kv_heads": args.kv_heads,
            "head_size": args.head_size,
            "check_only": args.check_only,
            "memory": page_memory(layout.num_pages, args.block_size, args.kv_heads, args.head_size),
        }
        if not args.dry_run:
            try:
                paths, case["accuracy"], case["memory"] = allocate_case(args, lengths, torch_npu)
                if not args.check_only:
                    case["attention_only"] = measure_paths(
                        paths, warmup=args.warmup, iterations=args.iterations, rounds=args.rounds
                    )
            except (RuntimeError, AssertionError) as error:
                raise RuntimeError(f"INT4 paged decode probe failed for {case}") from error
        print(json.dumps(case), flush=True)
        reports.append(case)
    return reports


if __name__ == "__main__":
    main()
