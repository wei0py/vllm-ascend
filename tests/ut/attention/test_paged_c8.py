# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("corrupt", [False, True])
def test_paged_c8_probe_uses_real_int8_pages_and_validates_output(monkeypatch, corrupt):
    # Load this file directly. Upstream vLLM also ships a benchmarks package.
    probe = runpy.run_path(str(Path(__file__).resolve().parents[3] / "benchmarks" / "paged_c8_decode.py"))
    args = SimpleNamespace(block_size=32, heads=4, kv_heads=2, head_size=64, seed=47)
    lengths = [35, 7]
    layout = probe["build_page_layout"](lengths, args.block_size)
    assert layout.table.tolist() == [[2, 1], [0, 0]]
    assert layout.slots[layout.latest_rows].tolist() == [34, 6]
    observed = []

    def scatter(*, key, value, key_cache, value_cache, slot_mapping, cache_mode=None):
        page = slot_mapping // args.block_size
        offset = slot_mapping % args.block_size
        for data, cache in zip((key, value), (key_cache, value_cache), strict=True):
            if cache_mode == "Norm":
                assert cache.dtype == data.dtype == torch.bfloat16
                cache[page, offset] = data
            else:
                assert cache.dtype == data.dtype == torch.int8
                nz = cache.permute(0, 3, 1, 2, 4)
                nz[page, offset] = data.reshape(-1, args.kv_heads, args.head_size // 32, 32)

    def attention(query, key, value, **kwargs):
        int8 = kwargs["input_layout"] == "BNSD"
        observed.append("int8" if int8 else "bf16")
        if int8:
            assert query.shape == (2, 4, 1, 64)
            assert key.dtype == value.dtype == torch.int8
            assert kwargs["key_antiquant_mode"] == kwargs["value_antiquant_mode"] == 0
            assert kwargs["key_antiquant_scale"].shape == (2, 1, 64)
            key = key.permute(0, 3, 1, 2, 4).reshape(3, 32, 2, 64)
            value = value.permute(0, 3, 1, 2, 4).reshape(3, 32, 2, 64)
            query = query.squeeze(2)
        else:
            assert query.shape == (2, 4, 64)
            assert key.dtype == value.dtype == torch.bfloat16
            assert kwargs["actual_seq_lengths"] == [1, 2]
            key = key.reshape(3, 32, 2, 64)
            value = value.reshape(3, 32, 2, 64)
        assert kwargs["actual_seq_lengths_kv"] == lengths
        assert kwargs["block_table"].tolist() == layout.table.tolist()
        assert kwargs["block_size"] == args.block_size

        output = []
        for i, slots in enumerate(layout.slots.split(lengths)):
            page, offset = slots // args.block_size, slots % args.block_size
            k, v = key[page, offset], value[page, offset]
            if int8:
                k = (k.float() * kwargs["key_antiquant_scale"].reshape(1, 2, 64)).bfloat16()
                v = (v.float() * kwargs["value_antiquant_scale"].reshape(1, 2, 64)).bfloat16()
            output.append(probe["dense_reference"](query[i], k, v).bfloat16())
        result = torch.stack(output)
        if int8 and corrupt:
            result.zero_()
        return (result.unsqueeze(2) if int8 else result), None

    npu = SimpleNamespace(npu_scatter_pa_kv_cache=scatter, npu_fused_infer_attention_score=attention)
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    monkeypatch.setattr(torch.Tensor, "npu", lambda tensor: tensor, raising=False)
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
