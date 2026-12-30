# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import torch
import torch_npu
import pytest

from vllm_ascend.attention import mixed_kv
from vllm_ascend.attention.attention_v1 import AscendMetadata


class _Impl:
    num_heads = 16
    num_kv_heads = 4
    head_size = 256
    scale = 256**-0.5
    use_bnsd_kv_cache = False
    mixed_kv_enabled = True
    vllm_config = SimpleNamespace(
        additional_config={"mixed_kv_cache_config": {"enabled": True, "native_int8_decode": True}}
    )
    _native_c8_scales = None
    _native_c8_pages_cache = None


def _metadata(block_tables, seq_lens, query_lens, slots):
    metadata = AscendMetadata()
    metadata.causal = True
    metadata.block_tables = torch.tensor(block_tables, dtype=torch.int32)
    metadata.seq_lens_list = list(seq_lens)
    metadata.actual_seq_lengths_q = torch.tensor(query_lens).cumsum(0).tolist()
    metadata.slot_mapping = torch.tensor(slots, dtype=torch.int64)
    metadata.num_actual_tokens = sum(query_lens)
    metadata.attn_mask = None
    return metadata


def _dense_gqa(query, key, value):
    heads = key.shape[1]
    grouped = query.float().reshape(heads, -1, query.shape[-1])
    logits = torch.einsum("hgd,thd->hgt", grouped, key.float()) * query.shape[-1] ** -0.5
    return torch.einsum("hgt,thd->hgd", logits.softmax(-1), value.float()).reshape_as(query).bfloat16()


def test_native_c8_prefill_and_decode_pages(monkeypatch):
    monkeypatch.setattr(mixed_kv, "_attention", lambda impl, query, *args, **kwargs: query.clone())
    monkeypatch.setattr(mixed_kv, "_write_bf16_prefill_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        mixed_kv,
        "_paged_bf16_attention",
        lambda impl, query, *args, **kwargs: query.clone(),
    )

    def fake_fia(query=None, key=None, value=None, **kwargs):
        assert key.dtype == torch.int8 and value.dtype == torch.int8
        assert query.ndim == 4 and kwargs["input_layout"] == "BNSD"
        batch = query.shape[0]
        heads = kwargs["num_heads"]
        kv_heads = kwargs["num_key_value_heads"]
        dim = query.shape[-1]
        key_scale = kwargs["key_antiquant_scale"].reshape(1, kv_heads, dim)
        value_scale = kwargs["value_antiquant_scale"].reshape(1, kv_heads, dim)
        block_table = kwargs["block_table"]
        seq_lens = kwargs["actual_seq_lengths_kv"]
        block_size = kwargs["block_size"]
        outputs = []
        for row in range(batch):
            length = int(seq_lens[row])
            pages = block_table[row, : (length + block_size - 1) // block_size].long()
            k = key[pages].reshape(-1, kv_heads, dim)[:length].float() * key_scale
            v = value[pages].reshape(-1, kv_heads, dim)[:length].float() * value_scale
            outputs.append(_dense_gqa(query[row, :, 0], k, v))
        return torch.stack(outputs).unsqueeze(2), None

    def fake_fia_out(*args, **kwargs):
        out = kwargs.pop("out")
        result, lse = fake_fia(**kwargs)
        out[0].copy_(result)
        return out[0], out[1]

    fake_fia.out = fake_fia_out
    monkeypatch.setattr(torch_npu, "npu_fused_infer_attention_score", fake_fia)

    torch.manual_seed(1)
    pages = 8
    caches = tuple(torch.zeros((pages, 128, 4, 256), dtype=torch.bfloat16) for _ in range(2))
    impl = _Impl()

    query_lens = [300, 180]
    total = sum(query_lens)
    key = torch.randn((total, 4, 256), dtype=torch.bfloat16)
    value = torch.randn((total, 4, 256), dtype=torch.bfloat16)
    query = torch.randn((total, 16, 256), dtype=torch.bfloat16)
    output = torch.zeros_like(query)
    slots = [i for i in range(300)] + [3 * 128 + i for i in range(128)] + [4 * 128 + i for i in range(52)]
    metadata = _metadata([[0, 1, 2], [3, 4, 0]], [300, 180], query_lens, slots)
    step = mixed_kv.MixedKVStep(
        ("r0", "r1"),
        {"r0": ("int8", False), "r1": ("int8", False)},
        (),
        executed_formats={},
    )
    mixed_kv.forward_mixed_kv(impl, step, query, key, value, caches, metadata, output)
    assert step.native_c8_layers == 1
    assert step.native_c8_decode_layers == 0
    assert step.native_c8_history_gathers == 0
    assert step.executed_formats == {"int8": 1}
    assert output.shape == query.shape

    scales = impl._native_c8_scales
    from vllm_ascend.attention.paged_c8 import quantize_c8_rows

    raw_k = impl._native_c8_pages_cache[0].reshape(-1, 4 * 256)
    expected = quantize_c8_rows(key[:1], scales.k_inv, scales.k_offset).reshape(-1)
    assert torch.equal(raw_k[0], expected)
    last_k = quantize_c8_rows(key[-1:], scales.k_inv, scales.k_offset).reshape(-1)
    assert torch.equal(raw_k[4 * 128 + 51], last_k)

    decode_key = torch.randn((2, 4, 256), dtype=torch.bfloat16)
    decode_value = torch.randn((2, 4, 256), dtype=torch.bfloat16)
    decode_query = torch.randn((2, 16, 256), dtype=torch.bfloat16)
    decode_output = torch.zeros_like(decode_query)
    decode_meta = _metadata(
        [[0, 1, 2], [3, 4, 0]],
        [301, 181],
        [1, 1],
        [300, 4 * 128 + 52],
    )
    decode_step = mixed_kv.MixedKVStep(
        ("r0", "r1"),
        {"r0": ("int8", False), "r1": ("int8", False)},
        ("r0", "r1"),
        executed_formats={},
    )
    mixed_kv.forward_mixed_kv(
        impl, decode_step, decode_query, decode_key, decode_value, caches, decode_meta, decode_output
    )
    assert decode_step.native_c8_layers == 1
    assert decode_step.native_c8_decode_layers == 1
    assert decode_step.native_c8_history_gathers == 0
    assert decode_step.fia_calls == 1
    assert decode_output.abs().max() > 0

    # Current decode rows must have been written into real INT8 pages too.
    raw_k = impl._native_c8_pages_cache[0].reshape(-1, 4 * 256)
    assert torch.equal(
        raw_k[300:301],
        quantize_c8_rows(decode_key[:1], scales.k_inv, scales.k_offset).reshape(-1)[None],
    )
