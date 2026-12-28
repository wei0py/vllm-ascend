# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("corrupt", [False, True])
@pytest.mark.parametrize("int8_kv_layout", ["NZ", "ND"])
def test_paged_c8_probe_uses_real_int8_pages_and_validates_output(monkeypatch, capsys, corrupt, int8_kv_layout):
    # Load this file directly. Upstream vLLM also ships a benchmarks package.
    probe_path = str(Path(__file__).resolve().parents[3] / "benchmarks" / "paged_c8_decode.py")
    probe = runpy.run_path(probe_path)
    use_nd = int8_kv_layout == "ND"
    if use_nd:
        args = SimpleNamespace(block_size=128, heads=16, kv_heads=4, head_size=256, seed=47, int8_kv_layout="ND")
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
                assert not use_nd, "The ND read probe must avoid INT8 scatter."
                assert cache.dtype == data.dtype == torch.int8
                nz = cache.permute(0, 3, 1, 2, 4)
                nz[page, offset] = data.reshape(-1, args.kv_heads, args.head_size // 32, 32)

    def attention(query, key, value, **kwargs):
        int8 = kwargs["input_layout"] == "BNSD"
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
            assert query.shape == query_shape
            assert key.dtype == value.dtype == torch.bfloat16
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
        return (result.unsqueeze(2) if int8 else result), None

    npu = SimpleNamespace(npu_scatter_pa_kv_cache=scatter, npu_fused_infer_attention_score=attention)
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    monkeypatch.setattr(torch.Tensor, "npu", lambda tensor: tensor, raising=False)
    if use_nd:
        # Only set_device is available here. Entering either timer would fail.
        monkeypatch.setattr(torch, "npu", SimpleNamespace(set_device=lambda _: None), raising=False)
        monkeypatch.setattr(
            sys,
            "argv",
            [probe_path, "--int8-kv-layout", "ND", "--check-only", "--batch-sizes", "1", "--contexts", "512"],
        )
        if corrupt:
            with pytest.raises(RuntimeError, match="Native C8 probe failed") as error:
                probe["main"]()
            assert isinstance(error.value.__cause__, AssertionError)
            assert observed == ["int8", "bf16"]
            return
        probe["main"]()
        case = json.loads(capsys.readouterr().out)
        assert case["int8_kv_layout"] == "ND"
        assert case["check_only"]
        assert case["accuracy"]["worst_request_relative_l2_vs_bf16_with_same_quantized_values"] == 0
        assert case["memory"]["bf16_page_bytes"] == 2 * case["memory"]["int8_page_bytes"]
        assert "attention_only" not in case and "decode_step" not in case
        assert observed == ["int8", "bf16", "bf16"]
        return

    if corrupt:
        with pytest.raises(AssertionError, match="Tensor-likes are not close"):
            probe["allocate_case"](args, lengths, npu)
        assert observed == ["int8", "bf16"]
        return
    read_bf16, read_int8, step_bf16, step_int8, accuracy, memory = probe["allocate_case"](args, lengths, npu)

    assert observed == ["int8", "bf16", "bf16"]
    assert accuracy["max_abs_vs_bf16_with_same_quantized_values"] == 0
    assert memory["bf16_page_bytes"] == 2 * memory["int8_page_bytes"]
    assert memory["int8_read_scale_bytes"] == 512
    for read, step in ((read_bf16, step_bf16), (read_int8, step_int8)):
        torch.testing.assert_close(read(), step(), rtol=0, atol=0)
