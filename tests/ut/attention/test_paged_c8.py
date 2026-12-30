# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.paged_c8 import (
    expand_logical_block_table,
    kernel_pages_owned_by_logical_block,
    kernel_pages_per_logical_block,
    map_logical_positions_to_kernel_slots,
    write_c8_nd_pages,
)

PROBE_PATH = str(Path(__file__).resolve().parents[3] / "benchmarks" / "paged_c8_decode.py")


def _load_probe():
    # Load this file directly. Upstream vLLM also ships a benchmarks package.
    return runpy.run_path(PROBE_PATH)


class _FakeNpuEvent:
    def __init__(self, enable_timing=True):
        self.enable_timing = enable_timing

    def record(self):
        return None

    def synchronize(self):
        return None

    def elapsed_time(self, _end):
        return 1.0


def _install_cpu_npu(monkeypatch, npu, *, timed=False):
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    monkeypatch.setattr(torch.Tensor, "npu", lambda tensor: tensor, raising=False)
    npu_mod = SimpleNamespace(set_device=lambda _: None)
    if timed:
        npu_mod.Event = _FakeNpuEvent
        npu_mod.synchronize = lambda: None
    monkeypatch.setattr(torch, "npu", npu_mod, raising=False)


@pytest.mark.parametrize("corrupt", [False, True])
@pytest.mark.parametrize("int8_kv_layout", ["NZ", "ND"])
def test_paged_c8_probe_uses_real_int8_pages_and_validates_output(monkeypatch, capsys, corrupt, int8_kv_layout):
    probe = _load_probe()
    use_nd = int8_kv_layout == "ND"
    if use_nd:
        args = SimpleNamespace(
            block_size=128,
            heads=16,
            kv_heads=4,
            head_size=256,
            seed=47,
            int8_kv_layout="ND",
            read_only=False,
            map_logical_block_size=None,
        )
        lengths = [512]
    else:
        args = SimpleNamespace(block_size=32, heads=4, kv_heads=2, head_size=64, seed=47, int8_kv_layout="NZ")
        lengths = [35, 7]
    layout = probe["build_page_layout"](lengths, args.block_size)
    assert layout.table.tolist() == ([[3, 2, 1, 0]] if use_nd else [[2, 1], [0, 0]])
    assert layout.slots[layout.latest_rows].tolist() == ([127] if use_nd else [34, 6])
    head_shape = (args.kv_heads, args.head_size)
    scale_shape = (args.kv_heads, 1, args.head_size)
    if use_nd:
        scale_shape = (1, *scale_shape)
    page_shape = (layout.num_pages, args.block_size, *head_shape)
    query_shape = (len(lengths), args.heads, args.head_size)
    observed = []

    def scatter(*, key, value, key_cache, value_cache, slot_mapping, cache_mode=None):
        page = slot_mapping // args.block_size
        offset = slot_mapping % args.block_size
        for data, cache in zip((key, value), (key_cache, value_cache), strict=True):
            if cache_mode == "Norm":
                assert cache.dtype == data.dtype == torch.bfloat16
                cache[page, offset] = data
            else:
                assert not use_nd, "ND INT8 writes use the device index_copy_ probe, not NZ scatter."
                assert cache.dtype == data.dtype == torch.int8
                nz = cache.permute(0, 3, 1, 2, 4)
                nz[page, offset] = data.reshape(-1, args.kv_heads, args.head_size // 32, 32)

    def attention(query, key, value, **kwargs):
        int8 = key.dtype == torch.int8
        bnsd = kwargs["input_layout"] == "BNSD"
        observed.append("int8" if int8 else "bf16")
        if int8:
            assert query.shape == (len(lengths), args.heads, 1, args.head_size)
            assert key.dtype == value.dtype == torch.int8
            assert kwargs["key_antiquant_mode"] == kwargs["value_antiquant_mode"] == 0
            assert kwargs["key_antiquant_scale"].shape == kwargs["value_antiquant_scale"].shape == scale_shape
            if use_nd:
                assert key.shape == value.shape == (layout.num_pages, args.block_size, args.kv_heads * args.head_size)
                assert key.is_contiguous() and value.is_contiguous()
            else:
                key = key.permute(0, 3, 1, 2, 4)
                value = value.permute(0, 3, 1, 2, 4)
            query = query.squeeze(2)
        else:
            assert key.dtype == value.dtype == torch.bfloat16
            if bnsd:
                assert query.shape == (len(lengths), args.heads, 1, args.head_size)
                query = query.squeeze(2)
            else:
                assert query.shape == query_shape
                assert kwargs["actual_seq_lengths"] == list(range(1, len(lengths) + 1))
        key, value = key.reshape(page_shape), value.reshape(page_shape)
        assert kwargs["num_heads"] == args.heads
        assert kwargs["num_key_value_heads"] == args.kv_heads
        assert kwargs["actual_seq_lengths_kv"] == lengths
        assert kwargs["block_table"].tolist() == layout.table.tolist()
        assert kwargs["block_size"] == args.block_size

        output = []
        for i, slots in enumerate(layout.slots.split(lengths)):
            page, offset = slots // args.block_size, slots % args.block_size
            k, v = key[page, offset], value[page, offset]
            if int8:
                k = (k.float() * kwargs["key_antiquant_scale"].reshape(1, *head_shape)).bfloat16()
                v = (v.float() * kwargs["value_antiquant_scale"].reshape(1, *head_shape)).bfloat16()
            output.append(probe["dense_reference"](query[i], k, v).bfloat16())
        result = torch.stack(output)
        if int8 and corrupt:
            result.zero_()
        return (result.unsqueeze(2) if bnsd else result), None

    npu = SimpleNamespace(npu_scatter_pa_kv_cache=scatter, npu_fused_infer_attention_score=attention)
    _install_cpu_npu(monkeypatch, npu)
    if use_nd:
        monkeypatch.setattr(
            sys,
            "argv",
            [PROBE_PATH, "--int8-kv-layout", "ND", "--check-only", "--batch-sizes", "1", "--contexts", "512"],
        )
        if corrupt:
            with pytest.raises(RuntimeError, match="Native C8 probe failed") as error:
                probe["main"]()
            assert isinstance(error.value.__cause__, AssertionError)
            assert observed == ["int8", "bf16", "bf16", "int8"]
            return
        probe["main"]()
        case = json.loads(capsys.readouterr().out)
        assert case["int8_kv_layout"] == "ND"
        assert case["check_only"]
        assert case["accuracy"]["worst_request_relative_l2_vs_bf16_with_same_quantized_values"] == 0
        assert case["memory"]["bf16_page_bytes"] == 2 * case["memory"]["int8_page_bytes"]
        assert "attention_only" not in case and "decode_step" not in case
        assert observed == ["int8", "bf16", "bf16", "int8", "bf16"]
        return

    if corrupt:
        with pytest.raises(AssertionError, match="Tensor-likes are not close"):
            probe["allocate_case"](args, lengths, npu)
        assert observed == ["int8", "bf16"]
        return
    read_bf16, read_int8, step_bf16, step_int8, accuracy, memory, *_ = probe["allocate_case"](args, lengths, npu)

    assert observed == (["int8", "bf16", "bf16", "int8", "bf16"] if use_nd else ["int8", "bf16", "bf16"])
    assert accuracy["max_abs_vs_bf16_with_same_quantized_values"] == 0
    assert memory["bf16_page_bytes"] == 2 * memory["int8_page_bytes"]
    assert memory["int8_read_scale_bytes"] == 512
    for read, step in ((read_bf16, step_bf16), (read_int8, step_int8)):
        torch.testing.assert_close(read(), step(), rtol=0, atol=0)


def test_nd_probe_times_attention_and_device_write_without_check_only(monkeypatch, capsys):
    probe = _load_probe()
    args = SimpleNamespace(
        block_size=128,
        heads=16,
        kv_heads=4,
        head_size=256,
        seed=47,
        int8_kv_layout="ND",
        read_only=False,
        map_logical_block_size=None,
    )
    lengths = [512]
    layout = probe["build_page_layout"](lengths, args.block_size)
    page_shape = (layout.num_pages, args.block_size, args.kv_heads, args.head_size)
    writes = []

    def scatter(*, key, value, key_cache, value_cache, slot_mapping, cache_mode=None):
        assert cache_mode == "Norm"
        page = slot_mapping // args.block_size
        offset = slot_mapping % args.block_size
        key_cache[page, offset] = key
        value_cache[page, offset] = value

    def attention(query, key, value, **kwargs):
        int8 = key.dtype == torch.int8
        bnsd = kwargs["input_layout"] == "BNSD"
        if int8:
            key = (key.reshape(page_shape).float() * kwargs["key_antiquant_scale"].reshape(1, 4, 256)).bfloat16()
            value = (value.reshape(page_shape).float() * kwargs["value_antiquant_scale"].reshape(1, 4, 256)).bfloat16()
            query = query.squeeze(2)
        else:
            key, value = key.reshape(page_shape), value.reshape(page_shape)
            if bnsd:
                query = query.squeeze(2)
        output = []
        for i, slots in enumerate(layout.slots.split(lengths)):
            page, offset = slots // args.block_size, slots % args.block_size
            output.append(probe["dense_reference"](query[i], key[page, offset], value[page, offset]).bfloat16())
        result = torch.stack(output)
        return (result.unsqueeze(2) if bnsd else result), None

    npu = SimpleNamespace(npu_scatter_pa_kv_cache=scatter, npu_fused_infer_attention_score=attention)
    _install_cpu_npu(monkeypatch, npu, timed=True)
    read_bf16, read_int8, step_bf16, step_int8, accuracy, _, write_bf16, quant_write, *_ = probe["allocate_case"](
        args, lengths, npu
    )
    assert step_int8 is not None and quant_write is not None
    pages = torch.zeros((layout.num_pages, args.block_size, args.kv_heads * args.head_size), dtype=torch.int8)
    codes = torch.arange(layout.slots.numel() * args.kv_heads * args.head_size, dtype=torch.int16).to(torch.int8)
    codes = codes.reshape(layout.slots.numel(), args.kv_heads, args.head_size)
    write_c8_nd_pages(codes, codes, pages, pages.clone(), layout.slots)
    restored = pages.flatten(0, 1).index_select(0, layout.slots)
    torch.testing.assert_close(restored, codes.flatten(1), rtol=0, atol=0)

    from vllm_ascend.attention.paged_c8 import quantize_c8_rows
    from vllm_ascend.ops.triton.c8_nd_write import quantize_write_c8_nd_pages

    current = torch.randn(2, args.kv_heads, args.head_size, dtype=torch.bfloat16)
    inv = torch.full((1, args.kv_heads, args.head_size), 8.0, dtype=torch.bfloat16)
    offset = torch.zeros_like(inv)
    fused_pages = torch.zeros_like(pages)
    reference_pages = torch.zeros_like(pages)
    slots = layout.slots[:2]
    quantize_write_c8_nd_pages(current, current, fused_pages, fused_pages.clone(), slots, inv, inv, offset, offset)
    write_c8_nd_pages(
        quantize_c8_rows(current, inv, offset),
        quantize_c8_rows(current, inv, offset),
        reference_pages,
        reference_pages.clone(),
        slots,
    )
    torch.testing.assert_close(fused_pages, reference_pages, rtol=0, atol=0)
    writes.append(True)
    torch.testing.assert_close(read_int8(), step_int8(), rtol=0, atol=0)
    torch.testing.assert_close(read_bf16(), step_bf16(), rtol=0, atol=0)
    quant_write()
    write_bf16()
    assert accuracy["worst_request_relative_l2_vs_bf16_with_same_quantized_values"] == 0
    assert writes == [True]

    monkeypatch.setattr(
        sys,
        "argv",
        [
            PROBE_PATH,
            "--int8-kv-layout",
            "ND",
            "--batch-sizes",
            "1",
            "--contexts",
            "512",
            "--warmup",
            "1",
            "--iterations",
            "1",
            "--rounds",
            "1",
        ],
    )
    probe["main"]()
    case = json.loads(capsys.readouterr().out)
    assert case["check_only"] is False
    assert "attention_only" in case and "attention_only_bnsd" in case
    assert "quant_write" in case and "decode_step" in case
    assert case["bandwidth"]["bf16_bytes"] == 2 * case["bandwidth"]["int8_bytes"]


def test_nd_read_only_skips_decode_step(monkeypatch, capsys):
    probe = _load_probe()
    args = SimpleNamespace(
        block_size=128,
        heads=16,
        kv_heads=4,
        head_size=256,
        seed=47,
        int8_kv_layout="ND",
        read_only=True,
        map_logical_block_size=None,
    )
    lengths = [512]
    layout = probe["build_page_layout"](lengths, args.block_size)
    page_shape = (layout.num_pages, args.block_size, args.kv_heads, args.head_size)

    def scatter(*, key, value, key_cache, value_cache, slot_mapping, cache_mode=None):
        assert cache_mode == "Norm"
        page = slot_mapping // args.block_size
        offset = slot_mapping % args.block_size
        key_cache[page, offset] = key
        value_cache[page, offset] = value

    def attention(query, key, value, **kwargs):
        int8 = key.dtype == torch.int8
        bnsd = kwargs["input_layout"] == "BNSD"
        if int8:
            key = (key.reshape(page_shape).float() * kwargs["key_antiquant_scale"].reshape(1, 4, 256)).bfloat16()
            value = (value.reshape(page_shape).float() * kwargs["value_antiquant_scale"].reshape(1, 4, 256)).bfloat16()
            query = query.squeeze(2)
        else:
            key, value = key.reshape(page_shape), value.reshape(page_shape)
            if bnsd:
                query = query.squeeze(2)
        output = []
        for i, slots in enumerate(layout.slots.split(lengths)):
            page, offset = slots // args.block_size, slots % args.block_size
            output.append(probe["dense_reference"](query[i], key[page, offset], value[page, offset]).bfloat16())
        result = torch.stack(output)
        return (result.unsqueeze(2) if bnsd else result), None

    npu = SimpleNamespace(npu_scatter_pa_kv_cache=scatter, npu_fused_infer_attention_score=attention)
    _install_cpu_npu(monkeypatch, npu, timed=True)
    allocated = probe["allocate_case"](args, lengths, npu)
    step_int8, quant_write = allocated[3], allocated[7]
    assert step_int8 is None and quant_write is None

    monkeypatch.setattr(
        sys,
        "argv",
        [
            PROBE_PATH,
            "--int8-kv-layout",
            "ND",
            "--read-only",
            "--batch-sizes",
            "1",
            "--contexts",
            "512",
            "--warmup",
            "1",
            "--iterations",
            "1",
            "--rounds",
            "1",
        ],
    )
    probe["main"]()
    case = json.loads(capsys.readouterr().out)
    assert case["read_only"] is True
    assert "attention_only" in case
    assert "decode_step" not in case and "quant_write" not in case


@pytest.mark.parametrize(
    ("lengths", "logical_table", "kernel_table", "tail_slot"),
    [
        ([1], [[0]], [[0]], 0),
        ([128], [[0]], [[0]], 127),
        ([129], [[0]], [[0, 1]], 128),
        ([512], [[0]], [[0, 1, 2, 3]], 511),
        ([640], [[0]], [[0, 1, 2, 3, 4]], 639),
        ([641], [[1, 0]], [[5, 6, 7, 8, 9, 0]], 0),
        ([512, 129], [[1], [0]], [[5, 6, 7, 8], [0, 1, 0, 0]], 128),
    ],
)
def test_map_640_logical_blocks_to_five_kernel_pages(lengths, logical_table, kernel_table, tail_slot):
    probe = _load_probe()
    layout = probe["build_page_layout"](lengths, 128, 640)
    assert kernel_pages_per_logical_block(640, 128) == 5
    assert layout.logical_block_size == 640
    assert layout.logical_table.tolist() == logical_table
    assert layout.table.tolist() == kernel_table
    assert layout.slots[layout.latest_rows[-1]].item() == tail_slot
    # Reverse logical ids stay grouped: each logical block owns five kernel pages.
    for logical_id in layout.logical_table.flatten().tolist():
        owned = kernel_pages_owned_by_logical_block(logical_id, 640, 128)
        assert owned == list(range(logical_id * 5, logical_id * 5 + 5))
    expanded = expand_logical_block_table(layout.logical_table, 640, lengths, 128)
    assert expanded.tolist() == kernel_table
    logical_slots = []
    for row, length in enumerate(lengths):
        for position in range(length):
            logical_id = int(layout.logical_table[row, position // 640])
            logical_slots.append(logical_id * 640 + position % 640)
    mapped = map_logical_positions_to_kernel_slots(torch.tensor(logical_slots), 640, 128)
    torch.testing.assert_close(mapped, layout.slots, rtol=0, atol=0)
    # Cross-page write: token 128 of a 640-token block lands on the second kernel page.
    if max(lengths) > 128:
        assert (layout.slots[128] // 128).item() != (layout.slots[127] // 128).item()
    # Freeing a logical block releases the whole five-page GDN group.
    freed = kernel_pages_owned_by_logical_block(int(layout.logical_table[0, 0]), 640, 128)
    assert len(freed) == 5
    logical_pages = sum((length + 639) // 640 for length in lengths)
    assert layout.num_pages == logical_pages * 5


def test_map_640_dry_run_does_not_claim_fia_accepted_physical_pages(monkeypatch, capsys):
    probe = _load_probe()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            PROBE_PATH,
            "--dry-run",
            "--int8-kv-layout",
            "ND",
            "--heads",
            "16",
            "--kv-heads",
            "4",
            "--head-size",
            "256",
            "--block-size",
            "128",
            "--map-logical-block-size",
            "640",
            "--batch-sizes",
            "1",
            "--contexts",
            "512",
        ],
    )
    probe["main"]()
    case = json.loads(capsys.readouterr().out)
    assert case["logical_block_size"] == 640
    assert case["kernel_pages_per_logical_block"] == 5
    assert case["fia_block_size"] == 128
    assert case["fia_accepts_640_physical_pages"] is False
    assert case["kernel_block_table"] == [[0, 1, 2, 3]]


def test_bandwidth_above_peak_is_floor_limited():
    probe = _load_probe()
    timing = {
        "bf16": {"event_us": 1.0},
        "int8": {"event_us": 1.0},
    }
    report = probe["bandwidth_report"](timing, [1536] * 16, 4, 256)
    assert report["above_peak"] is True
    assert report["floor_limited"] is True


def test_marginal_bandwidth_marks_flat_time_as_floor():
    probe = _load_probe()

    def case(context, event_us):
        lengths = [context] * 16
        timing = {"bf16": {"event_us": event_us}, "int8": {"event_us": event_us}}
        return {
            "context": context,
            "attention_only": timing,
            "bandwidth": probe["bandwidth_report"](timing, lengths, 4, 256),
        }

    flat = probe["marginal_bandwidth"](case(1024, 110.0), case(1536, 112.0))
    assert flat["floor_limited"] is True
    grown = probe["marginal_bandwidth"](case(2560, 200.0), case(3072, 280.0))
    assert grown["floor_limited"] is False
    assert grown["invalid"] is False
    assert grown["int8_gbps"] is not None
    reversed_time = probe["marginal_bandwidth"](case(2048, 220.0), case(2560, 140.0))
    assert reversed_time["invalid"] is True
    assert reversed_time["int8_gbps"] is None


def test_discriminant_dry_run_prints_the_three_threshold_cases(monkeypatch, capsys):
    probe = _load_probe()
    monkeypatch.setattr(sys, "argv", [PROBE_PATH, "--dry-run", "--discriminant"])
    probe["main"]()
    cases = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line]
    assert [(case["batch_size"], case["context"]) for case in cases] == [(32, 2048), (8, 4096), (16, 2560)]
    assert all(case["read_only"] and case["int8_kv_layout"] == "ND" for case in cases)


def test_cliff_scan_summary_pairs_six_points():
    probe = _load_probe()
    cases = [{"context": context} for context in (1024, 1536, 2048, 2560, 3072, 4096)]
    assert len(list(probe["pairwise"](cases))) == 5


def test_batch_split_dry_run_uses_c16_16384(monkeypatch, capsys):
    probe = _load_probe()
    monkeypatch.setattr(sys, "argv", [PROBE_PATH, "--dry-run", "--batch-split"])
    probe["main"]()
    case = json.loads(capsys.readouterr().out)
    assert case["batch_size"] == 16
    assert case["context"] == 16384
    assert case["read_only"] and case["int8_kv_layout"] == "ND"
