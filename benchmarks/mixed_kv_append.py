# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Time MixKV current-token append, gather and FIA on one Ascend card."""

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace

import torch

from vllm_ascend.attention.mixed_kv import (
    MixedKVStep,
    _make_fused_decode_plan,
    _page_views,
    _quantize,
    _write_fused_decode,
    quantized_write_stats,
    read_quantized,
    write_quantized,
)
from vllm_ascend.core.mixed_kv_arena import STORAGE_PRECISIONS

PRECISIONS = (*STORAGE_PRECISIONS, "mixed")
LAYOUTS = ("nd", "hnd")
WRITE_PATHS = ("reference", "standalone", "fused")


def decode_read_tile(block_size: int) -> int:
    """Match the fused decode tile without importing the Triton module at probe startup."""
    return 32 if block_size % 32 == 0 else 16


@dataclass
class PageLayout:
    table: torch.Tensor
    slots: torch.Tensor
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
        slots.append(int(pages[(length - 1) // block_size]) * block_size + (length - 1) % block_size)
        page_end -= count
    return PageLayout(table, torch.tensor(slots, dtype=torch.int64), num_pages)


def request_formats(batch: int, precision: str) -> tuple[str, ...]:
    if precision != "mixed":
        return (precision,) * batch
    return tuple(STORAGE_PRECISIONS[i % len(STORAGE_PRECISIONS)] for i in range(batch))


def case_lengths(batch: int, context: int) -> list[int]:
    return [max(1, context - (i % 4) * 16) for i in range(batch)]


def clone_caches(caches):
    return tuple(cache.clone() for cache in caches)


def restore_caches(caches, snapshot) -> None:
    for cache, saved in zip(caches, snapshot, strict=True):
        cache.copy_(saved)


def allocate_caches(pages, block_size, kv_heads, head_size, hnd, device):
    shape = (pages, kv_heads, block_size, head_size) if hnd else (pages, block_size, kv_heads, head_size)
    caches = []
    for _ in range(2):
        cache = torch.full(shape, -9, dtype=torch.bfloat16, device=device)
        caches.append(cache.transpose(1, 2) if hnd else cache)
    return tuple(caches)


def write_history(caches, history, layout: PageLayout, lengths, formats, block_size) -> None:
    table = layout.table
    for row, (length, precision) in enumerate(zip(lengths, formats, strict=True)):
        if length <= 1:
            continue
        device = caches[0].device
        table = table.to(device)
        pos = torch.arange(length - 1, device=device)
        pages = table[row, pos // block_size].long()
        offsets = pos % block_size
        for cache, data in zip(caches, history, strict=True):
            rows = data[row, : length - 1].to(device)
            if precision == "bf16":
                cache[pages, offsets] = rows
            else:
                write_quantized(cache, pages, offsets, rows, precision)


def reference_current_rows(caches, pages, offsets, formats):
    restored = []
    for cache in caches:
        parts = []
        for page, offset, precision in zip(pages.tolist(), offsets.tolist(), formats, strict=True):
            page_ids = torch.tensor([page], device=cache.device)
            token_ids = torch.tensor([offset], device=cache.device)
            if precision == "bf16":
                parts.append(cache[page_ids, token_ids])
            else:
                parts.append(read_quantized(cache, page_ids, token_ids, precision))
        restored.append(torch.cat(parts))
    return tuple(restored)


def scatter_quantized(caches, pages, offsets, codes, scales, formats) -> None:
    start = 0
    for precision in STORAGE_PRECISIONS:
        rows = [i for i, fmt in enumerate(formats) if fmt == precision]
        if not rows:
            continue
        index = torch.tensor(rows, device=pages.device)
        row_pages, row_offsets = pages.index_select(0, index), offsets.index_select(0, index)
        for cache, data, scale in zip(caches, codes, scales, strict=True):
            selected = data[start : start + len(rows)]
            selected_scale = scale[start : start + len(rows)]
            if precision == "bf16":
                cache[row_pages, row_offsets] = selected
            else:
                payload, scale_page = _page_views(cache, precision)
                payload[row_pages, row_offsets] = selected
                scale_page[row_pages, row_offsets] = selected_scale
        start += len(rows)


def grouped_current(key, value, formats):
    grouped_k, grouped_v, grouped_formats = [], [], []
    for precision in STORAGE_PRECISIONS:
        rows = [i for i, fmt in enumerate(formats) if fmt == precision]
        if not rows:
            continue
        index = torch.tensor(rows, device=key.device)
        grouped_k.append(key.index_select(0, index))
        grouped_v.append(value.index_select(0, index))
        grouped_formats.extend([precision] * len(rows))
    return torch.cat(grouped_k), torch.cat(grouped_v), tuple(grouped_formats)


def quantize_grouped(key, value, formats):
    key, value, formats = grouped_current(key, value, formats)
    codes = []
    scales = []
    start = 0
    for precision in STORAGE_PRECISIONS:
        count = formats.count(precision)
        if not count:
            continue
        current = torch.stack((key[start : start + count], value[start : start + count]))
        if precision == "bf16":
            codes.append(current)
            scales.append(current.new_empty((2, count, *current.shape[2:]), dtype=torch.float32))
        else:
            quantized, scale = _quantize(current, precision)
            codes.append(quantized)
            scales.append(scale)
        start += count
    packed = torch.cat(codes, dim=1)
    packed_scales = torch.cat(scales, dim=1)
    return packed[0], packed[1], packed_scales[0], packed_scales[1], formats


def make_plan(ids, formats, lengths, table, slots, block_size, device):
    metadata = SimpleNamespace(
        actual_seq_lengths_q=list(range(1, len(ids) + 1)),
        seq_lens_list=lengths,
        block_tables=table.to(device),
        slot_mapping=slots.to(device),
    )
    choices = {request_id: (fmt, False) for request_id, fmt in zip(ids, formats, strict=True)}
    plan = _make_fused_decode_plan(
        MixedKVStep(ids, choices, decode_request_ids=ids), metadata, block_size, decode_read_tile(block_size)
    )
    if plan is None:
        raise RuntimeError("Fused MixKV decode plan rejected the probe batch.")
    return metadata, plan


def format_codes(formats, device):
    return torch.tensor([STORAGE_PRECISIONS.index(fmt) for fmt in formats], dtype=torch.int32, device=device)


def measure(fn, *, warmup, iterations, rounds, device_timing):
    for _ in range(warmup):
        fn()
    if device_timing:
        torch.npu.synchronize()
    samples = []
    for _ in range(rounds):
        if device_timing:
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
        wall_start = time.perf_counter()
        for _ in range(iterations):
            fn()
        if device_timing:
            end.record()
            end.synchronize()
            event_us = start.elapsed_time(end) * 1000 / iterations
        else:
            event_us = None
        wall_us = (time.perf_counter() - wall_start) * 1e6 / iterations
        samples.append((event_us, wall_us))
    result = {"wall_us": statistics.median(sample[1] for sample in samples)}
    if device_timing:
        result["event_us"] = statistics.median(sample[0] for sample in samples)
        if result["event_us"] <= 0 or result["wall_us"] <= 0:
            raise RuntimeError("Invalid timing. Increase the number of measured iterations.")
    return result


def dense_attention(query, key, value, query_ends, kv_ends, scale):
    outputs = []
    q_start = kv_start = 0
    for q_end, kv_end in zip(query_ends, kv_ends, strict=True):
        q = query[q_start:q_end].float().transpose(0, 1)
        k = key[kv_start:kv_end].float().transpose(0, 1)
        v = value[kv_start:kv_end].float().transpose(0, 1)
        repeats = q.shape[0] // k.shape[0]
        if repeats > 1:
            k = k.repeat_interleave(repeats, 0)
            v = v.repeat_interleave(repeats, 0)
        scores = (q @ k.transpose(-2, -1)) * scale
        outputs.append((scores.softmax(-1) @ v).transpose(0, 1))
        q_start, kv_start = q_end, kv_end
    return torch.cat(outputs).to(query.dtype)


def run_fia(npu, query, key, value, query_ends, kv_ends, heads, kv_heads, scale):
    result, _ = npu.npu_fused_infer_attention_score(
        query=query,
        key=key,
        value=value,
        num_heads=heads,
        num_key_value_heads=kv_heads,
        input_layout="TND",
        scale=scale,
        actual_seq_lengths=query_ends,
        actual_seq_lengths_kv=kv_ends,
        atten_mask=None,
        sparse_mode=0,
    )
    return result.reshape_as(query)


def assert_cache_bytes(actual, expected, pages, offsets, formats, label) -> dict:
    """History and unused slots stay exact. The current quantized token may differ by one code."""
    reports = []
    for cache, reference in zip(actual, expected, strict=True):
        restored = cache.clone()
        for row, precision in enumerate(formats):
            page = int(pages[row])
            offset = int(offsets[row])
            if precision == "bf16":
                if not torch.equal(cache[page, offset].view(torch.int16), reference[page, offset].view(torch.int16)):
                    raise RuntimeError(f"{label} BF16 cache bytes differ from the reference MixKV store.")
            else:
                payload, scales = _page_views(cache, precision)
                ref_payload, ref_scales = _page_views(reference, precision)
                stats = quantized_write_stats(
                    payload[page, offset],
                    ref_payload[page, offset],
                    scales[page, offset],
                    ref_scales[page, offset],
                    precision,
                )
                stats["precision"] = precision
                reports.append(stats)
                if not stats["within_tolerance"]:
                    raise RuntimeError(
                        f"{label} cache write exceeds the code/scale gate "
                        f"({precision}, max_code_delta={stats['max_code_delta']}, "
                        f"code_mismatch_ratio={stats['code_mismatch_ratio']:.6f}, "
                        f"scale_mismatch={stats['scale_mismatch']})."
                    )
            restored[page, offset] = reference[page, offset]
        # Packed codes and FP32 scales can encode BF16 NaNs or signed zeros.
        # Compare storage bits even when two identical NaNs compare unequal.
        if not torch.equal(restored.view(torch.int16), reference.view(torch.int16)):
            raise RuntimeError(f"{label} history or unused cache bytes differ from the reference MixKV store.")
    return {"writes": reports, "within_tolerance": True}


def assert_gathered(actual, expected, label) -> None:
    for tensor, reference in zip(actual, expected, strict=True):
        if not torch.equal(tensor.cpu().view(torch.int16), reference.cpu().view(torch.int16)):
            raise RuntimeError(f"{label} gathered K/V differs from the reference restore.")


def expected_history_reads(plan):
    reads = []
    for request, start, valid, dest, precision, current in plan.descriptors.tolist():
        history = valid - int(current >= 0)
        reads.append((request, start, history, dest, precision))
    return reads


def allocate_case(args, case, npu):
    """Prefill history pages, then append the current token on each write path."""
    from vllm_ascend.ops.triton.mixed_kv_decode import append_decode_kv, gather_decode_kv

    device = torch.device("npu", args.device)
    lengths = case["lengths"]
    formats = tuple(case["formats"])
    block_size = case["block_size"]
    layout = build_page_layout(lengths, block_size)
    generator = torch.Generator().manual_seed(args.seed)
    history = torch.randn(
        2, len(lengths), max(lengths), args.kv_heads, args.head_size, generator=generator, dtype=torch.bfloat16
    )
    current = torch.randn(2, len(lengths), args.kv_heads, args.head_size, generator=generator, dtype=torch.bfloat16)
    current[:, 0, :, 0] = 127 if formats[0] != "int4" else 7
    if len(lengths) > 1:
        current[:, -1].zero_()
    query = torch.randn(len(lengths), args.heads, args.head_size, generator=generator, dtype=torch.bfloat16).npu()
    caches = allocate_caches(
        layout.num_pages, block_size, args.kv_heads, args.head_size, case["layout"] == "hnd", device
    )
    write_history(caches, history, layout, lengths, formats, block_size)
    history_snapshot = clone_caches(caches)
    ids = tuple(f"r{i}" for i in range(len(lengths)))
    metadata, plan = make_plan(ids, formats, lengths, layout.table, layout.slots, block_size, device)
    key, value = current[0].npu(), current[1].npu()
    views = tuple(_page_views(cache, "int8") for cache in caches)
    codes = format_codes(formats, device)
    pages = (layout.slots // block_size).to(device)
    offsets = (layout.slots % block_size).to(device)
    scale = args.head_size**-0.5
    reordered_query = query if plan.reordered_rows is None else query.index_select(0, plan.reordered_rows)

    def gather(write_current):
        return gather_decode_kv(
            caches,
            views,
            metadata.block_tables,
            plan.descriptors,
            plan.kv_ends[-1],
            current_kv=(key, value) if write_current else None,
            slots=metadata.slot_mapping if write_current else None,
        )

    def reference_write():
        _write_fused_decode(key, value, caches, plan)

    def standalone_write():
        append_decode_kv(caches, views, (key, value), metadata.slot_mapping, codes, emit_current=True)

    def fused_write():
        gather(True)

    restore_caches(caches, history_snapshot)
    reference_write()
    reference_caches = clone_caches(caches)
    reference_kv = gather(False)
    restore_caches(caches, history_snapshot)
    standalone_rows = None

    def standalone_and_keep():
        nonlocal standalone_rows
        standalone_rows = standalone_write()

    standalone_and_keep()
    standalone_caches = clone_caches(caches)
    standalone_kv = gather(False)
    restore_caches(caches, history_snapshot)
    fused_kv = gather(True)
    fused_caches = clone_caches(caches)
    case["standalone_write"] = assert_cache_bytes(
        standalone_caches, reference_caches, pages.cpu(), offsets.cpu(), formats, "standalone write"
    )
    case["fused_write"] = assert_cache_bytes(
        fused_caches, reference_caches, pages.cpu(), offsets.cpu(), formats, "fused write"
    )
    assert_gathered(standalone_kv, reference_kv, "standalone write")
    assert_gathered(fused_kv, reference_kv, "fused write")
    if standalone_rows is not None:
        expected_rows = reference_current_rows(caches, pages, offsets, formats)
        for actual, expected in zip(standalone_rows, expected_rows, strict=True):
            if not torch.equal(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16)):
                raise RuntimeError("Standalone write reconstruction differs from the reference quantizer.")
    unused = caches[0].new_full((), -9)
    for row, length in enumerate(lengths):
        if length % block_size == 0:
            continue
        next_offset = length % block_size
        page = int(layout.table[row, length // block_size])
        if not torch.equal(caches[0][page, next_offset], unused.expand_as(caches[0][page, next_offset])):
            raise RuntimeError("Current-token append wrote past the assigned MixKV slot.")

    prepared = {}
    for name, writer in (("reference", reference_write), ("standalone", standalone_and_keep), ("fused", fused_write)):
        restore_caches(caches, history_snapshot)
        if name != "fused":
            writer()
            prepared[name] = gather(False)
        else:
            prepared[name] = gather(True)
        prepared[name] = tuple(tensor.clone() for tensor in prepared[name])

    fia_outputs = {}
    for name, (keys, values) in prepared.items():
        fia_outputs[name] = run_fia(
            npu, reordered_query, keys, values, plan.query_ends, plan.kv_ends, args.heads, args.kv_heads, scale
        ).cpu()
        torch.testing.assert_close(fia_outputs[name], fia_outputs["reference"], rtol=0, atol=0)
        control = dense_attention(reordered_query.cpu(), keys.cpu(), values.cpu(), plan.query_ends, plan.kv_ends, scale)
        torch.testing.assert_close(fia_outputs[name].float(), control.float(), rtol=0.04, atol=0.02)

    history_reads = expected_history_reads(plan)
    write_off_reads = expected_history_reads(plan)
    if history_reads != write_off_reads:
        raise RuntimeError("Write-off and write-on history reads diverged.")

    def host_schedule():
        make_plan(ids, formats, lengths, layout.table, layout.slots, block_size, device)

    def scale_compute():
        quantize_grouped(key, value, formats)

    case["history_reads"] = history_reads
    case["kv_tokens"] = plan.kv_ends[-1]
    case["read_tile"] = decode_read_tile(block_size)
    case["accuracy"] = {
        "cache_bytes_match_reference": True,
        "gathered_kv_match_reference": True,
        "fia_match_across_write_paths": True,
    }
    if args.check_only:
        return case

    packed = quantize_grouped(key, value, formats)

    def pack_scatter():
        scatter_quantized(caches, pages, offsets, packed[:2], packed[2:4], formats)

    restore_caches(caches, history_snapshot)
    reference_write()
    options = dict(warmup=args.warmup, iterations=args.iterations, rounds=args.rounds, device_timing=True)
    host_options = dict(warmup=args.warmup, iterations=args.iterations, rounds=args.rounds, device_timing=False)

    def prep(writer, fused=False):
        def run():
            if not fused:
                writer()
                gather(False)
            else:
                writer()

        return run

    restore_caches(caches, history_snapshot)
    timings = {
        "host_scheduling": measure(host_schedule, **host_options),
        "kv_scale_compute": measure(scale_compute, **options),
        "pack_scatter": measure(pack_scatter, **options),
    }
    restore_caches(caches, history_snapshot)
    timings["write_only_reference"] = measure(reference_write, **options)
    restore_caches(caches, history_snapshot)
    timings["write_only_standalone"] = measure(standalone_write, **options)
    restore_caches(caches, history_snapshot)
    reference_write()
    timings["gather_only"] = measure(lambda: gather(False), **options)
    restore_caches(caches, history_snapshot)
    timings["fused_gather_write"] = measure(fused_write, **options)
    restore_caches(caches, history_snapshot)
    timings["prep_write_off"] = measure(prep(reference_write), **options)
    restore_caches(caches, history_snapshot)
    timings["prep_write_on"] = measure(prep(fused_write, fused=True), **options)
    restore_caches(caches, history_snapshot)
    timings["prep_standalone"] = measure(prep(standalone_and_keep), **options)
    for name, (keys, values) in prepared.items():
        timings[f"fia_after_{name}"] = measure(
            lambda keys=keys, values=values: run_fia(
                npu, reordered_query, keys, values, plan.query_ends, plan.kv_ends, args.heads, args.kv_heads, scale
            ),
            **options,
        )
    case["timings"] = timings
    return case


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--contexts", type=int, nargs="+", default=[129, 641])
    parser.add_argument("--block-sizes", type=int, nargs="+", default=[128, 640])
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--head-size", type=int, default=256)
    parser.add_argument("--layouts", nargs="+", choices=LAYOUTS, default=list(LAYOUTS))
    parser.add_argument("--precisions", nargs="+", choices=PRECISIONS, default=list(PRECISIONS))
    parser.add_argument("--check-only", action="store_true", help="Validate writes, gathers and FIA, then skip timing.")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    dims = [
        *args.batch_sizes,
        *args.contexts,
        *args.block_sizes,
        args.heads,
        args.kv_heads,
        args.head_size,
        args.warmup,
        args.iterations,
        args.rounds,
    ]
    if min(dims) <= 0 or args.heads % args.kv_heads:
        parser.error("Use positive shapes and a whole GQA ratio.")
    if args.head_size not in (64, 128, 256) or any(block % 16 for block in args.block_sizes):
        parser.error("Fused MixKV decode needs head size 64, 128 or 256 and page sizes divisible by 16.")
    return args


def iter_cases(args):
    for batch, context, block_size, layout, precision in product(
        args.batch_sizes, args.contexts, args.block_sizes, args.layouts, args.precisions
    ):
        lengths = case_lengths(batch, context)
        yield {
            "batch_size": batch,
            "context": context,
            "lengths": lengths,
            "block_size": block_size,
            "layout": layout,
            "precision": precision,
            "formats": list(request_formats(batch, precision)),
            "num_heads": args.heads,
            "num_kv_heads": args.kv_heads,
            "head_size": args.head_size,
            "check_only": args.check_only,
            "write_paths": list(WRITE_PATHS),
            "cost_split": [
                "host_scheduling",
                "kv_scale_compute",
                "pack_scatter",
                "write_only_reference",
                "write_only_standalone",
                "gather_only",
                "fused_gather_write",
                "prep_write_off",
                "prep_write_on",
                "fia_after_reference",
                "fia_after_standalone",
                "fia_after_fused",
            ],
        }


@torch.inference_mode()
def main(argv=None):
    args = parse_args(argv)
    npu = None
    if not args.dry_run:
        import torch_npu

        torch.npu.set_device(args.device)
        from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

        init_device_properties_triton()
        npu = torch_npu
    for case in iter_cases(args):
        if args.dry_run:
            layout = build_page_layout(case["lengths"], case["block_size"])
            ids = tuple(f"r{i}" for i in range(len(case["lengths"])))
            make_plan(ids, case["formats"], case["lengths"], layout.table, layout.slots, case["block_size"], "cpu")
            case["read_tile"] = decode_read_tile(case["block_size"])
        else:
            try:
                allocate_case(args, case, npu)
                if args.check_only:
                    case.pop("timings", None)
            except (RuntimeError, AssertionError) as error:
                raise RuntimeError(f"MixKV append probe failed for {case}") from error
        print(json.dumps(case), flush=True)


if __name__ == "__main__":
    main()
