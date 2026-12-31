# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention import mixed_kv
from vllm_ascend.attention import native_c8_calibration as calib
from vllm_ascend.attention.attention_v1 import AscendMetadata
from vllm_ascend.attention.mixed_kv import (
    MixedKVStep,
    NativeC8LayoutError,
    NativeC8Layouts,
    forward_mixed_kv,
    read_quantized,
    write_quantized,
)

HEADS = 8
KV_HEADS = 2
HEAD_SIZE = 64
BLOCK_SIZE = 128
PAGES = 32


@pytest.fixture
def model_dir(tmp_path):
    path = tmp_path / "snapshot-model"
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"model_type": "toy", "hidden_size": 64}))
    return path


def make_impl(
    model_dir,
    *,
    split=False,
    calibration_file=None,
    capture_file=None,
    layer_name="layer0",
    master=True,
):
    config = {"enabled": True, "native_int8_decode": master}
    if split:
        config["split_mixed_layout"] = True
    if calibration_file is not None:
        config["native_int8_calibration_file"] = str(calibration_file)
    if capture_file is not None:
        config["native_int8_capture_file"] = str(capture_file)
    return SimpleNamespace(
        num_heads=HEADS,
        num_kv_heads=KV_HEADS,
        head_size=HEAD_SIZE,
        scale=HEAD_SIZE**-0.5,
        use_bnsd_kv_cache=False,
        mixed_kv_enabled=True,
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(model=str(model_dir)),
            additional_config={"mixed_kv_cache_config": config},
        ),
        _native_c8_scales=None,
        _native_c8_pages_cache=None,
        layer_name=layer_name,
    )


def make_caches(fill=-9.0):
    return tuple(
        torch.full((PAGES, BLOCK_SIZE, KV_HEADS, HEAD_SIZE), fill, dtype=torch.bfloat16)
        for _ in range(2)
    )


def make_metadata(block_tables, seq_lens, query_lens, slots, *, mask=None):
    metadata = AscendMetadata()
    metadata.causal = True
    metadata.block_tables = torch.tensor(block_tables, dtype=torch.int32)
    metadata.seq_lens_list = list(seq_lens)
    metadata.actual_seq_lengths_q = torch.tensor(query_lens).cumsum(0).tolist()
    metadata.slot_mapping = torch.tensor(slots, dtype=torch.int64)
    metadata.num_actual_tokens = sum(query_lens)
    metadata.attn_mask = mask
    return metadata


def slots_for(pages, start, count):
    return [pages[(start + i) // BLOCK_SIZE] * BLOCK_SIZE + (start + i) % BLOCK_SIZE for i in range(count)]


def dense_attention(query, key, value, query_ends, kv_ends, scale):
    outputs = []
    q_start = kv_start = 0
    for q_end, kv_end in zip(query_ends, kv_ends, strict=True):
        q = query[q_start:q_end].float()
        k = key[kv_start:kv_end].float()
        v = value[kv_start:kv_end].float()
        if k.shape[1] != q.shape[1]:
            groups = q.shape[1] // k.shape[1]
            k = k.repeat_interleave(groups, dim=1)
            v = v.repeat_interleave(groups, dim=1)
        q_len, kv_len = q_end - q_start, kv_end - kv_start
        scores = torch.einsum("qhd,khd->hqk", q, k) * scale
        visible = torch.ones(q_len, kv_len, dtype=torch.bool).tril(kv_len - q_len)
        scores = scores.masked_fill(~visible, -torch.inf)
        outputs.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), v).to(query.dtype))
        q_start, kv_start = q_end, kv_end
    return torch.cat(outputs)


def make_fake_npu():
    def fia(*args, **kwargs):
        query = kwargs.get("query", args[0] if len(args) > 0 else None)
        key = kwargs.get("key", args[1] if len(args) > 1 else None)
        value = kwargs.get("value", args[2] if len(args) > 2 else None)
        layout = kwargs.get("input_layout", "TND")
        if layout == "BNSD":
            assert key.dtype == torch.int8 and value.dtype == torch.int8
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
                k = key[pages].reshape(-1, kv_heads, dim)[:length].float() * key_scale.squeeze(0)
                v = value[pages].reshape(-1, kv_heads, dim)[:length].float() * value_scale.squeeze(0)
                groups = heads // kv_heads
                if groups > 1:
                    k = k.repeat_interleave(groups, dim=1)
                    v = v.repeat_interleave(groups, dim=1)
                q = query[row, :, 0].float()
                scores = torch.einsum("hd,khd->hk", q, k) * kwargs["scale"]
                outputs.append(torch.einsum("hk,khd->hd", scores.softmax(-1), v).to(query.dtype))
            return torch.stack(outputs).unsqueeze(2), None

        block_table = kwargs.get("block_table")
        if block_table is not None and key.ndim == 3 and key.dtype == torch.bfloat16:
            block_size = kwargs["block_size"]
            kv_heads = kwargs["num_key_value_heads"]
            dim = key.shape[-1] // kv_heads
            parts = []
            for row, length in enumerate(kwargs["actual_seq_lengths_kv"]):
                positions = torch.arange(int(length))
                pages = block_table[row, positions // block_size].long()
                offsets = positions % block_size
                parts.append(key[pages, offsets].float().reshape(-1, kv_heads, dim))
            key = torch.cat(parts)
            value_parts = []
            for row, length in enumerate(kwargs["actual_seq_lengths_kv"]):
                positions = torch.arange(int(length))
                pages = block_table[row, positions // block_size].long()
                offsets = positions % block_size
                value_parts.append(value[pages, offsets].float().reshape(-1, kv_heads, dim))
            value = torch.cat(value_parts)

        return (
            dense_attention(
                query,
                key,
                value,
                kwargs["actual_seq_lengths"],
                kwargs["actual_seq_lengths_kv"],
                kwargs["scale"],
            ),
            None,
        )

    def scatter(*, key, value, key_cache, value_cache, slot_mapping, cache_mode=None):
        slots = slot_mapping.long()
        block_size = key_cache.shape[1]
        pages = slots // block_size
        offsets = slots % block_size
        key_cache[pages, offsets] = key
        value_cache[pages, offsets] = value

    return SimpleNamespace(
        npu_fused_infer_attention_score=fia,
        npu_scatter_pa_kv_cache=scatter,
    )


@pytest.fixture
def fake_npu(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu", make_fake_npu())


def make_step(
    request_ids,
    formats,
    decode_ids=(),
    *,
    registry=None,
    optimize_decode=False,
    executed_formats=None,
):
    return MixedKVStep(
        tuple(request_ids),
        formats,
        tuple(decode_ids),
        executed_formats={} if executed_formats is None else executed_formats,
        optimize_decode=optimize_decode,
        layout_registry=registry,
    )


def run_layers(layers, step, metadata, queries, keys, values, outputs, *, expect_layers=None):
    for impl, caches in layers:
        mixed_kv.forward_mixed_kv(
            impl,
            step,
            queries,
            keys,
            values,
            caches,
            metadata,
            outputs,
        )
    if expect_layers is not None:
        assert step.attention_layers == expect_layers
    step.commit_native_layouts()
    return step


def make_layers(model_dir, count=8, **config):
    return [make_impl(model_dir, layer_name=f"layer{i}", **config) for i in range(count)]


def test_a1_native_plus_bf16_migrates_all_eight_layers(fake_npu, model_dir):
    layers = [(impl, make_caches()) for impl in make_layers(model_dir, 8)]
    registry = NativeC8Layouts()

    # Layer-specific values let us verify every layer converted its own native pages.
    prefill_k = [torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) * (i + 1) for i in range(8)]
    prefill_v = [torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) * (i + 1) for i in range(8)]
    prefill_q = [torch.randn(2, HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(8)]
    prefill_meta = make_metadata([[0]], [2], [2], slots_for([0, 1], 0, 2))
    step1 = make_step(["native"], {"native": ("int8", False)}, registry=registry)
    for i, (impl, caches) in enumerate(layers):
        out = torch.zeros_like(prefill_q[i])
        mixed_kv.forward_mixed_kv(
            impl, step1, prefill_q[i], prefill_k[i], prefill_v[i], caches, prefill_meta, out
        )
    assert step1.attention_layers == 8
    assert step1.native_c8_layers == 8
    step1.commit_native_layouts()
    assert registry.layout("native") == "native"

    # Native decode + BF16 prefill in one step: split is off, so A1 migrates all layers.
    decode_k = [torch.randn(1, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(8)]
    decode_v = [torch.randn(1, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(8)]
    bf16_k = [torch.randn(3, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(8)]
    bf16_v = [torch.randn(3, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(8)]
    query = [torch.randn(4, HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(8)]
    # Request native: history at page 0 slots 0,1 and current slot 2.
    # Request other: fresh BF16 prefill at pages 4 slots 0..2.
    keys = [torch.cat([dk, bk]) for dk, bk in zip(decode_k, bf16_k, strict=True)]
    values = [torch.cat([dv, bv]) for dv, bv in zip(decode_v, bf16_v, strict=True)]
    metadata = make_metadata(
        [[0], [4]],
        [3, 3],
        [1, 3],
        [2, 4 * BLOCK_SIZE, 4 * BLOCK_SIZE + 1, 4 * BLOCK_SIZE + 2],
    )
    step2 = make_step(
        ["native", "other"],
        {"native": ("int8", False), "other": ("bf16", False)},
        decode_ids=("native",),
        registry=registry,
        executed_formats={},
    )
    for i, (impl, caches) in enumerate(layers):
        mixed_kv.forward_mixed_kv(
            impl, step2, query[i], keys[i], values[i], caches, metadata, torch.zeros_like(query[i])
        )

    assert step2.attention_layers == 8
    assert step2.native_c8_migrated_layers == 8
    assert step2.native_c8_migration_tokens == 8 * 2
    assert step2.native_c8_migration_bytes > 0
    assert step2.native_c8_direct_request_layers == 0
    assert step2.native_c8_total_request_layers == 16
    assert len(step2.native_c8_layer_events) == 8
    assert all(event["migrating"] == ["native"] for event in step2.native_c8_layer_events)
    assert all(event["native_request_ids"] == [] for event in step2.native_c8_layer_events)

    matches = 0
    for i, (impl, caches) in enumerate(layers):
        expected_k, expected_v = sidecar_history(impl, prefill_k[i], prefill_v[i])
        pages = torch.tensor([0, 0])
        offsets = torch.tensor([0, 1])
        actual_k = read_quantized(caches[0], pages, offsets, "int8")
        actual_v = read_quantized(caches[1], pages, offsets, "int8")
        if torch.equal(actual_k, quantized_roundtrip(expected_k)) and torch.equal(
            actual_v, quantized_roundtrip(expected_v)
        ):
            matches += 1
        assert torch.all(caches[0][1] == -9)
    assert matches == 8
    step2.commit_native_layouts()
    assert registry.layout("native") == "legacy"
    assert registry.layout("other") == "legacy"


def quantized_roundtrip(data):
    cache = torch.zeros(1, BLOCK_SIZE, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    pages = torch.zeros(data.shape[0], dtype=torch.long)
    offsets = torch.arange(data.shape[0])
    write_quantized(cache, pages, offsets, data, "int8")
    return read_quantized(cache, pages, offsets, "int8")


def sidecar_history(impl, key, value):
    """Return the dequantized bf16 rows currently stored in this layer's sidecar pages."""
    pages = impl._native_c8_pages_cache
    scales = impl._native_c8_scales
    count = key.shape[0]
    flat = torch.arange(count)
    raw_k = pages[0].reshape(-1, KV_HEADS * HEAD_SIZE).index_select(0, flat).float()
    raw_v = pages[1].reshape(-1, KV_HEADS * HEAD_SIZE).index_select(0, flat).float()
    return (
        (raw_k * scales.k_scale.reshape(-1).float()).reshape(count, KV_HEADS, HEAD_SIZE).to(torch.bfloat16),
        (raw_v * scales.v_scale.reshape(-1).float()).reshape(count, KV_HEADS, HEAD_SIZE).to(torch.bfloat16),
    )


def test_a1_native_plus_legacy_int8_migrates_all_eight_layers(fake_npu, model_dir):
    layers = [(impl, make_caches()) for impl in make_layers(model_dir, 8)]
    registry = NativeC8Layouts()

    # Step 1: native int8 request.
    native_k = [torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) * (i + 1) for i in range(8)]
    native_v = [torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) * (i + 1) for i in range(8)]
    native_q = [torch.randn(2, HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(8)]
    meta1 = make_metadata([[0]], [2], [2], slots_for([0], 0, 2))
    step1 = make_step(["native"], {"native": ("int8", False)}, registry=registry)
    for i, (impl, caches) in enumerate(layers):
        mixed_kv.forward_mixed_kv(
            impl, step1, native_q[i], native_k[i], native_v[i], caches, meta1, torch.zeros_like(native_q[i])
        )
    step1.commit_native_layouts()
    assert registry.layout("native") == "native"

    # Step 2: master off, a fresh int8 request takes the legacy layout on every layer.
    legacy_k = [torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(8)]
    legacy_v = [torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(8)]
    legacy_q = [torch.randn(2, HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(8)]
    meta2 = make_metadata([[4]], [2], [2], slots_for([4], 0, 2))
    step2 = make_step(["legacy"], {"legacy": ("int8", False)}, registry=registry)
    for i, (impl, caches) in enumerate(layers):
        impl.vllm_config.additional_config["mixed_kv_cache_config"]["native_int8_decode"] = False
        mixed_kv.forward_mixed_kv(
            impl, step2, legacy_q[i], legacy_k[i], legacy_v[i], caches, meta2, torch.zeros_like(legacy_q[i])
        )
        impl.vllm_config.additional_config["mixed_kv_cache_config"]["native_int8_decode"] = True
    step2.commit_native_layouts()
    assert registry.layout("legacy") == "legacy"

    # Step 3: native + resident legacy int8 in one batch; split off migrates neither incorrectly.
    new_k = [torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(8)]
    new_v = [torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(8)]
    query = [torch.randn(2, HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(8)]
    metadata = make_metadata(
        [[0], [4]],
        [3, 3],
        [1, 1],
        [2, 4 * BLOCK_SIZE + 2],
    )
    step3 = make_step(
        ["native", "legacy"],
        {"native": ("int8", False), "legacy": ("int8", False)},
        decode_ids=("native", "legacy"),
        registry=registry,
        executed_formats={},
    )
    for i, (impl, caches) in enumerate(layers):
        mixed_kv.forward_mixed_kv(
            impl, step3, query[i], new_k[i], new_v[i], caches, metadata, torch.zeros_like(query[i])
        )
    assert step3.attention_layers == 8
    assert step3.native_c8_migrated_layers == 8
    assert step3.native_c8_migration_tokens == 8 * 2
    assert step3.native_c8_direct_request_layers == 0
    assert step3.native_c8_total_request_layers == 16
    assert len(step3.native_c8_layer_events) == 8

    matches = 0
    for i, (impl, caches) in enumerate(layers):
        expected_k, expected_v = sidecar_history(impl, native_k[i], native_v[i])
        pages = torch.tensor([0, 0])
        offsets = torch.tensor([0, 1])
        if torch.equal(read_quantized(caches[0], pages, offsets, "int8"), quantized_roundtrip(expected_k)) and torch.equal(
            read_quantized(caches[1], pages, offsets, "int8"), quantized_roundtrip(expected_v)
        ):
            matches += 1
        # Resident legacy history remains intact.
        pages4 = torch.tensor([4, 4])
        assert torch.equal(
            read_quantized(caches[0], pages4, offsets, "int8"),
            quantized_roundtrip(legacy_k[i]),
        )
        assert torch.equal(
            read_quantized(caches[1], pages4, offsets, "int8"),
            quantized_roundtrip(legacy_v[i]),
        )
    assert matches == 8
    step3.commit_native_layouts()
    assert registry.layout("native") == "legacy"
    assert registry.layout("legacy") == "legacy"


def _native_prefill(impl, registry, tokens, page, *, query=None, keys=None, values=None):
    if keys is None:
        keys = torch.randn(tokens, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) * 0.5
        values = torch.randn(tokens, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) * 0.5
    if query is None:
        query = torch.randn(tokens, HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    metadata = make_metadata([[page]], [tokens], [tokens], slots_for([page], 0, tokens))
    step = make_step(["native"], {"native": ("int8", False)}, registry=registry)
    caches = make_caches()
    output = torch.zeros_like(query)
    mixed_kv.forward_mixed_kv(impl, step, query, keys, values, caches, metadata, output)
    step.commit_native_layouts()
    return step, caches, output, keys, values, query


@pytest.mark.parametrize("native_first", [False, True])
def test_a2_split_native_and_bf16_decode_prefill_writeback(fake_npu, model_dir, native_first):
    middle = make_impl(model_dir, split=True, layer_name="middle")
    drain = make_impl(model_dir, split=True, layer_name="drain")
    layers = [middle, drain]
    registry = NativeC8Layouts()

    torch.manual_seed(7)
    hist_k = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) * 0.4
    hist_v = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) * 0.4
    _, caches0, _, _, _, _ = _native_prefill(middle, registry, 2, 0, keys=hist_k, values=hist_v)
    # Remove the old request from the registry and use fresh page state only for the
    # resident native request in this test.
    registry.clear("native")
    _, caches1, _, _, _, _ = _native_prefill(drain, registry, 2, 0, keys=hist_k, values=hist_v)

    bf16_k = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    bf16_v = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    bf16_q = torch.randn(2, HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    native_k = torch.randn(1, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    native_v = torch.randn(1, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    native_q = torch.randn(1, HEADS, HEAD_SIZE, dtype=torch.bfloat16)

    if native_first:
        request_ids = ["native", "bf16"]
        formats = {"native": ("int8", False), "bf16": ("bf16", False)}
        query = torch.cat([native_q, bf16_q])
        keys = torch.cat([native_k, bf16_k])
        values = torch.cat([native_v, bf16_v])
        metadata = make_metadata(
            [[0], [4]],
            [3, 2],
            [1, 2],
            [2, 4 * BLOCK_SIZE, 4 * BLOCK_SIZE + 1],
        )
    else:
        request_ids = ["bf16", "native"]
        formats = {"bf16": ("bf16", False), "native": ("int8", False)}
        query = torch.cat([bf16_q, native_q])
        keys = torch.cat([bf16_k, native_k])
        values = torch.cat([bf16_v, native_v])
        metadata = make_metadata(
            [[4], [0]],
            [2, 3],
            [2, 1],
            [4 * BLOCK_SIZE, 4 * BLOCK_SIZE + 1, 2],
        )

    step = make_step(
        request_ids,
        formats,
        decode_ids=("native",),
        registry=registry,
        executed_formats={},
    )
    outputs = []
    for impl, caches in ((middle, caches0), (drain, caches1)):
        out = torch.zeros_like(query)
        mixed_kv.forward_mixed_kv(impl, step, query, keys, values, caches, metadata, out)
        outputs.append(out)

    assert step.attention_layers == 2
    assert step.native_c8_layers == 2
    assert step.native_c8_decode_layers == 2
    assert step.native_c8_migration_bytes == 0
    assert step.native_c8_migration_tokens == 0
    assert step.native_c8_direct_coverage == 0.5
    assert step.native_c8_total_request_layers == 4
    assert step.native_c8_direct_request_layers == 2
    assert step.native_c8_mixed_layers == 2
    assert step.native_c8_native_fia_calls == 2
    assert step.native_c8_legacy_fia_calls == 2
    assert step.fia_calls == 4
    assert step.native_c8_extra_fia_calls == 2
    assert len(step.native_c8_layer_events) == 2
    for event in step.native_c8_layer_events:
        assert event["native_request_ids"] == ["native"]
        assert event["legacy_request_ids"] == ["bf16"]
        assert event["decisions"] == {"native": "native", "bf16": "legacy"}
        assert event["migrating"] == []
        assert event["native_fia_calls"] == 1
        assert event["legacy_fia_calls"] == 1

    # Both implementations/layers produce row-correct results.
    native_slice = slice(0, 1) if native_first else slice(2, 3)
    bf16_slice = slice(1, 3) if native_first else slice(0, 2)
    for (impl, caches), out in zip(((middle, caches0), (drain, caches1)), outputs, strict=True):
        pages = torch.tensor([0, 0, 0])
        offsets = torch.tensor([0, 1, 2])
        expected_k, expected_v = sidecar_history(impl, hist_k, hist_v)
        page = torch.tensor([0] * 3)
        raw_k = impl._native_c8_pages_cache[0].reshape(-1, KV_HEADS * HEAD_SIZE)
        raw_v = impl._native_c8_pages_cache[1].reshape(-1, KV_HEADS * HEAD_SIZE)
        scal = impl._native_c8_scales
        deq_k = (raw_k[:3].float() * scal.k_scale.reshape(-1).float()).reshape(3, KV_HEADS, HEAD_SIZE).to(torch.bfloat16)
        deq_v = (raw_v[:3].float() * scal.v_scale.reshape(-1).float()).reshape(3, KV_HEADS, HEAD_SIZE).to(torch.bfloat16)
        native_ref = dense_attention(
            native_q.unsqueeze(0) if False else native_q,
            deq_k,
            deq_v,
            [1],
            [3],
            impl.scale,
        )
        bf16_ref = dense_attention(bf16_q, bf16_k, bf16_v, [2], [2], impl.scale)
        assert torch.allclose(out[native_slice], native_ref, atol=1e-2, rtol=1e-2)
        assert torch.allclose(out[bf16_slice], bf16_ref, atol=1e-2, rtol=1e-2)
        # Splitting does not re-encode native history into the legacy cache.
        assert torch.all(caches[0][0] == -9)
        assert torch.all(caches[1][0] == -9)
    step.commit_native_layouts()
    assert registry.layout("native") == "native"
    assert registry.layout("bf16") == "legacy"


def test_a2_split_native_and_legacy_int8_decode(fake_npu, model_dir):
    layers = [(impl, make_caches()) for impl in make_layers(model_dir, 2, split=True)]
    registry = NativeC8Layouts()

    # Establish one native request on both layers.
    hist_k = [torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(2)]
    hist_v = [torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(2)]
    meta = make_metadata([[0]], [2], [2], slots_for([0], 0, 2))
    step1 = make_step(["native"], {"native": ("int8", False)}, registry=registry)
    for i, (impl, caches) in enumerate(layers):
        q = torch.randn(2, HEADS, HEAD_SIZE, dtype=torch.bfloat16)
        mixed_kv.forward_mixed_kv(
            impl, step1, q, hist_k[i], hist_v[i], caches, meta, torch.zeros_like(q)
        )
    step1.commit_native_layouts()

    # Establish a resident legacy INT8 request.
    legacy_hist_k = [torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(2)]
    legacy_hist_v = [torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(2)]
    meta2 = make_metadata([[4]], [2], [2], slots_for([4], 0, 2))
    step2 = make_step(["legacy"], {"legacy": ("int8", False)}, registry=registry)
    for i, (impl, caches) in enumerate(layers):
        q = torch.randn(2, HEADS, HEAD_SIZE, dtype=torch.bfloat16)
        impl.vllm_config.additional_config["mixed_kv_cache_config"]["native_int8_decode"] = False
        mixed_kv.forward_mixed_kv(
            impl, step2, q, legacy_hist_k[i], legacy_hist_v[i], caches, meta2, torch.zeros_like(q)
        )
        impl.vllm_config.additional_config["mixed_kv_cache_config"]["native_int8_decode"] = True
    step2.commit_native_layouts()
    assert registry.layout("native") == "native"
    assert registry.layout("legacy") == "legacy"

    # Mixed decode step: native direct-read and legacy path run separately per layer.
    cur_k = [torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(2)]
    cur_v = [torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(2)]
    query = [torch.randn(2, HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(2)]
    metadata = make_metadata(
        [[0], [4]],
        [3, 3],
        [1, 1],
        [2, 4 * BLOCK_SIZE + 2],
    )
    step3 = make_step(
        ["native", "legacy"],
        {"native": ("int8", False), "legacy": ("int8", False)},
        decode_ids=("native", "legacy"),
        registry=registry,
        executed_formats={},
    )
    outputs = []
    for i, (impl, caches) in enumerate(layers):
        out = torch.zeros_like(query[i])
        mixed_kv.forward_mixed_kv(
            impl, step3, query[i], cur_k[i], cur_v[i], caches, metadata, out
        )
        outputs.append(out)
    assert step3.attention_layers == 2
    assert step3.native_c8_layers == 2
    assert step3.native_c8_decode_layers == 2
    assert step3.native_c8_migration_bytes == 0
    assert step3.native_c8_direct_coverage == 0.5
    assert step3.native_c8_native_fia_calls == 2
    assert step3.native_c8_legacy_fia_calls == 2
    assert step3.fia_calls == 4
    assert step3.native_c8_extra_fia_calls == 2
    for event in step3.native_c8_layer_events:
        assert event["decisions"] == {"native": "native", "legacy": "legacy"}
        assert event["native_request_ids"] == ["native"]
        assert event["legacy_request_ids"] == ["legacy"]

    for i, (impl, caches) in enumerate(layers):
        scal = impl._native_c8_scales
        raw_k = impl._native_c8_pages_cache[0].reshape(-1, KV_HEADS * HEAD_SIZE)
        raw_v = impl._native_c8_pages_cache[1].reshape(-1, KV_HEADS * HEAD_SIZE)
        actual_k = torch.cat(
            [
                (raw_k[:3].float() * scal.k_scale.reshape(-1).float())
                .reshape(3, KV_HEADS, HEAD_SIZE)
                .to(torch.bfloat16)
            ]
        )
        actual_v = torch.cat(
            [
                (raw_v[:3].float() * scal.v_scale.reshape(-1).float())
                .reshape(3, KV_HEADS, HEAD_SIZE)
                .to(torch.bfloat16)
            ]
        )
        native_ref = dense_attention(
            query[i][:1], actual_k, actual_v, [1], [3], impl.scale
        )
        legacy_pages = torch.tensor([4, 4, 4])
        legacy_offsets = torch.tensor([0, 1, 2])
        full_k = quantized_roundtrip(legacy_hist_k[i])
        full_v = quantized_roundtrip(legacy_hist_v[i])
        current_k = quantized_roundtrip(cur_k[i][1:2])
        current_v = quantized_roundtrip(cur_v[i][1:2])
        expected_legacy_k = torch.cat([full_k, current_k])
        expected_legacy_v = torch.cat([full_v, current_v])
        assert torch.equal(
            read_quantized(caches[0], legacy_pages, legacy_offsets, "int8"),
            expected_legacy_k,
        )
        assert torch.equal(
            read_quantized(caches[1], legacy_pages, legacy_offsets, "int8"),
            expected_legacy_v,
        )
        legacy_ref = dense_attention(
            query[i][1:], expected_legacy_k, expected_legacy_v, [1], [3], impl.scale
        )
        assert torch.allclose(outputs[i][:1], native_ref, atol=1e-2, rtol=1e-2)
        assert torch.allclose(outputs[i][1:], legacy_ref, atol=1e-2, rtol=1e-2)
    step3.commit_native_layouts()
    assert registry.layout("native") == "native"
    assert registry.layout("legacy") == "legacy"


def test_lifecycle_registry_cleanup_reuse_and_master_drain(fake_npu, model_dir):
    layers = [(impl, make_caches()) for impl in make_layers(model_dir, 1)]
    impl, caches = layers[0]
    impl.vllm_config.additional_config["mixed_kv_cache_config"]["split_mixed_layout"] = True
    registry = NativeC8Layouts()

    # New request registered before first write; duplicate registration clears stale state.
    registry.register_new("r")
    registry.commit("r", "native")
    assert registry.layout("r") == "native"
    registry.clear("r")
    assert registry.layout("r") is None
    registry.register_new("r")
    assert registry.layout("r") is None

    # Existing native request drains under master off when alone (no migration).
    q = torch.randn(2, HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    k = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    v = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    meta = make_metadata([[0]], [2], [2], slots_for([0], 0, 2))
    step1 = make_step(["r"], {"r": ("int8", False)}, registry=registry, executed_formats={})
    mixed_kv.forward_mixed_kv(impl, step1, q, k, v, caches, meta, torch.zeros_like(q))
    step1.commit_native_layouts()
    assert registry.layout("r") == "native"
    assert impl._native_c8_pages_ready

    impl.vllm_config.additional_config["mixed_kv_cache_config"]["native_int8_decode"] = False
    q2 = torch.randn(1, HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    k2 = torch.randn(1, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    v2 = torch.randn(1, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    meta2 = make_metadata([[0]], [3], [1], [2])
    step2 = make_step(["r"], {"r": ("int8", False)}, decode_ids=("r",), registry=registry, executed_formats={})
    mixed_kv.forward_mixed_kv(impl, step2, q2, k2, v2, caches, meta2, torch.zeros_like(q2))
    assert step2.native_c8_migration_bytes == 0
    assert step2.native_c8_layer_events[0]["decisions"] == {"r": "native"}
    assert step2.native_c8_layer_events[0]["reasons"] == {"r": "resident_native_draining_master_off"}
    step2.commit_native_layouts()

    # A fresh int8 request while master is off takes legacy before writing.
    meta3 = make_metadata([[8]], [2], [2], slots_for([8], 0, 2))
    step3 = make_step(["fresh"], {"fresh": ("int8", False)}, registry=registry, executed_formats={})
    q3 = torch.randn(2, HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    k3 = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    v3 = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    mixed_kv.forward_mixed_kv(impl, step3, q3, k3, v3, caches, meta3, torch.zeros_like(q3))
    assert step3.native_c8_layer_events[0]["decisions"] == {"fresh": "legacy"}
    assert "master_disabled" in step3.native_c8_fallback_reasons
    assert not getattr(impl, "_native_c8_pages_ready", False) or step3.native_c8_migration_bytes == 0
    step3.commit_native_layouts()
    assert registry.layout("fresh") == "legacy"

    # Finish + reused request id clears old native state; new request starts clean.
    registry.clear("r")
    registry.register_new("r")
    impl.vllm_config.additional_config["mixed_kv_cache_config"]["native_int8_decode"] = True
    meta4 = make_metadata([[12]], [2], [2], slots_for([12], 0, 2))
    step4 = make_step(["r"], {"r": ("bf16", False)}, registry=registry, executed_formats={})
    mixed_kv.forward_mixed_kv(impl, step4, q3, k3, v3, caches, meta4, torch.zeros_like(q3))
    step4.commit_native_layouts()
    assert registry.layout("r") == "legacy"
    assert step4.native_c8_layer_events[0]["resident"] == {"r": None}


def test_native_c8_layout_failure_invalidates_before_partial_read(fake_npu, model_dir):
    layers = [(impl, make_caches()) for impl in make_layers(model_dir, 2)]
    registry = NativeC8Layouts()
    (impl0, caches0), (impl1, caches1) = layers

    # Establish native on both layers.
    hist_k = [torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(2)]
    hist_v = [torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(2)]
    meta = make_metadata([[0]], [2], [2], slots_for([0], 0, 2))
    step1 = make_step(["r"], {"r": ("int8", False)}, registry=registry)
    for i, (impl, caches) in enumerate(layers):
        q = torch.randn(2, HEADS, HEAD_SIZE, dtype=torch.bfloat16)
        mixed_kv.forward_mixed_kv(
            impl, step1, q, hist_k[i], hist_v[i], caches, meta, torch.zeros_like(q)
        )
    step1.commit_native_layouts()

    # Force a migration step (bf16 format triggers native -> legacy) and fail layer 1.
    impl1._native_c8_scales = None
    impl1._native_c8_pages_ready = False
    q = torch.randn(1, HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    k = torch.randn(1, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    v = torch.randn(1, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    meta2 = make_metadata([[0]], [3], [1], [2])
    step2 = make_step(["r"], {"r": ("bf16", False)}, decode_ids=("r",), registry=registry, executed_formats={})
    converted_layer0_before = caches0[0][0, :2].clone()
    mixed_kv.forward_mixed_kv(impl0, step2, q, k, v, caches0, meta2, torch.zeros_like(q))
    converted_layer0 = caches0[0][0, :2].clone()
    assert not torch.equal(converted_layer0_before, converted_layer0)
    assert torch.equal(converted_layer0, sidecar_history(impl0, hist_k[0], hist_v[0])[0])

    # Layer 1 has no calibration/pages: the frozen step state refuses before writing.
    with pytest.raises(NativeC8LayoutError, match="cannot migrate resident native pages"):
        mixed_kv.forward_mixed_kv(impl1, step2, q, k, v, caches1, meta2, torch.zeros_like(q))
    assert registry.is_invalid("r")
    assert registry.layout("r") is None
    with pytest.raises(NativeC8LayoutError, match="Cannot commit layouts after a failed"):
        step2.commit_native_layouts()

    # No further read is allowed on the half-migrated request, even in native format.
    with pytest.raises(NativeC8LayoutError, match="must be recomputed"):
        mixed_kv.forward_mixed_kv(impl0, step2, q, k, v, caches0, meta2, torch.zeros_like(q))

    # Scheduler/worker recompute path clears the invalid marker before rescheduling.
    registry.register_new("r")
    assert not registry.is_invalid("r")
    step3 = make_step(["r"], {"r": ("bf16", False)}, decode_ids=("r",), registry=registry)
    mixed_kv.forward_mixed_kv(impl0, step3, q, k, v, caches0, meta2, torch.zeros_like(q))
    step3.commit_native_layouts()
    assert registry.layout("r") == "legacy"


def _write_fixed_calibration(path, model_dir, *, layer="layer0", kv_heads=KV_HEADS, head_size=HEAD_SIZE, factor=1.0):
    collector = calib.NativeC8CalibrationCollector()
    k = torch.ones(4, kv_heads, head_size, dtype=torch.bfloat16) * (2.0 * factor)
    v = torch.ones(4, kv_heads, head_size, dtype=torch.bfloat16) * (4.0 * factor)
    collector.observe(layer, k, v)
    document = collector.build_document(model_dir)
    document["frozen"] = True
    path.write_text(json.dumps(document, sort_keys=True, indent=2) + "\n")
    return document


def test_fixed_calibration_freeze_validate_and_order_independence(fake_npu, model_dir, tmp_path):
    c1 = calib.NativeC8CalibrationCollector()
    c2 = calib.NativeC8CalibrationCollector()
    k1 = torch.randn(3, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    v1 = torch.randn(3, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    k2 = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) * 3
    v2 = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) * 3
    for collector, pairs in ((c1, [(k1, v1), (k2, v2)]), (c2, [(k2, v2), (k1, v1)])):
        for key, value in pairs:
            collector.observe("layer0", key, value)
    doc1 = c1.build_document(model_dir)
    doc2 = c2.build_document(model_dir)
    assert doc1 == doc2
    assert doc1["version"] == calib.CALIBRATION_VERSION
    assert doc1["frozen"] is True
    assert doc1["model_snapshot"] == calib.model_snapshot_identity(model_dir)
    entry = doc1["layers"]["layer0"]
    expected_amax = torch.maximum(k1.float().abs().amax(0), k2.float().abs().amax(0))
    expected_scale = (expected_amax * (1.25 / 127.0)).clamp_min(torch.finfo(torch.float32).tiny).bfloat16()
    assert torch.equal(
        torch.tensor(entry["k_scale"], dtype=torch.bfloat16),
        expected_scale.reshape(-1).bfloat16(),
    )

    path = tmp_path / "calibration.json"
    digest = c1.flush(str(path), model_dir)
    assert len(digest) == 64
    loaded, reason = calib.load_calibration_document(str(path))
    assert reason is None and loaded == json.loads(path.read_text())
    data, reason = calib.validate_calibration_file(
        str(path), model_dir, {"layer0": (KV_HEADS, HEAD_SIZE)}
    )
    assert reason is None and data is not None
    # Unknown layer or wrong shape is rejected before any first write.
    _, reason = calib.validate_calibration_file(
        str(path), model_dir, {"layer0": (KV_HEADS, HEAD_SIZE), "layer1": (KV_HEADS, HEAD_SIZE)}
    )
    assert reason == "fixed_calibration_layer_missing"
    _, reason = calib.validate_calibration_file(
        str(path), model_dir, {"layer0": (KV_HEADS, HEAD_SIZE + 1)}
    )
    assert reason == "fixed_calibration_shape_mismatch"
    # Snapshot binding rejects both a renamed snapshot and changed config bytes.
    other_dir = tmp_path / "other-snapshot"
    other_dir.mkdir()
    (other_dir / "config.json").write_text((model_dir / "config.json").read_text())
    _, reason = calib.validate_calibration_file(
        str(path), other_dir, {"layer0": (KV_HEADS, HEAD_SIZE)}
    )
    assert reason == "fixed_calibration_snapshot_mismatch"
    (other_dir / "config.json").write_text('{"model_type": "changed"}')
    _, reason = calib.validate_calibration_file(
        str(path), other_dir, {"layer0": (KV_HEADS, HEAD_SIZE)}
    )
    assert reason == "fixed_calibration_snapshot_mismatch"


def test_fixed_calibration_missing_or_mismatch_falls_back_before_first_write(
    fake_npu, model_dir, tmp_path
):
    missing = tmp_path / "missing.json"
    bad_snapshot = tmp_path / "bad_snapshot.json"
    doc = _write_fixed_calibration(bad_snapshot, model_dir)
    doc["model_snapshot"]["config_sha256"] = "0" * 64
    bad_snapshot.write_text(json.dumps(doc))

    for path, expected_reason in (
        (missing, "fixed_calibration_file_missing"),
        (bad_snapshot, "fixed_calibration_snapshot_mismatch"),
    ):
        impl = make_impl(model_dir, calibration_file=path)
        layers = {"layer0": SimpleNamespace(impl=impl, layer_name="layer0", kv_cache=make_caches())}
        mixed_kv.prewarm_native_c8_layers(layers, max_num_reqs=1, max_num_tokens=8)
        assert impl._native_c8_calibration_unavailable_reason == expected_reason

        registry = NativeC8Layouts()
        q = torch.randn(2, HEADS, HEAD_SIZE, dtype=torch.bfloat16)
        k = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
        v = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
        caches = make_caches()
        meta = make_metadata([[0]], [2], [2], slots_for([0], 0, 2))
        step = make_step(["r"], {"r": ("int8", False)}, registry=registry, executed_formats={})
        mixed_kv.forward_mixed_kv(impl, step, q, k, v, caches, meta, torch.zeros_like(q))
        assert step.native_c8_layers == 0
        assert step.native_c8_migration_bytes == 0
        assert step.native_c8_fallback_reasons.get(expected_reason, 0) == 1
        event = step.native_c8_layer_events[0]
        assert event["decisions"] == {"r": "legacy"}
        assert event["reasons"] == {"r": expected_reason}
        assert not getattr(impl, "_native_c8_pages_ready", False)
        # Legacy fallback wrote the quantized legacy cache instead of a sidecar.
        assert torch.equal(
            read_quantized(caches[0], torch.tensor([0, 0]), torch.tensor([0, 1]), "int8"),
            quantized_roundtrip(k),
        )
        step.commit_native_layouts()
        assert registry.layout("r") == "legacy"


def test_fixed_calibration_resident_pages_keep_original_scales(fake_npu, model_dir, tmp_path):
    path = tmp_path / "calibration.json"
    doc_a = _write_fixed_calibration(path, model_dir, factor=1.0)
    impl = make_impl(model_dir, calibration_file=path)
    layers = {"layer0": SimpleNamespace(impl=impl, layer_name="layer0", kv_cache=make_caches())}
    mixed_kv.prewarm_native_c8_layers(layers, max_num_reqs=1, max_num_tokens=8)
    assert not hasattr(impl, "_native_c8_calibration_unavailable_reason")

    registry = NativeC8Layouts()
    q = torch.randn(3, HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    k = torch.randn(3, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) * 2
    v = torch.randn(3, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) * 2
    caches = make_caches()
    meta = make_metadata([[0]], [3], [3], slots_for([0], 0, 3))
    step = make_step(["r0"], {"r0": ("int8", False)}, registry=registry)
    mixed_kv.forward_mixed_kv(impl, step, q, k, v, caches, meta, torch.zeros_like(q))
    step.commit_native_layouts()
    assert step.native_c8_layers == 1
    assert registry.layout("r0") == "native"
    scales_a = impl._native_c8_scales
    assert scales_a is not None
    assert torch.allclose(
        scales_a.k_scale.reshape(-1).float().cpu(),
        torch.tensor(doc_a["layers"]["layer0"]["k_scale"], dtype=torch.float32),
    )

    # Replace the frozen file with a different snapshot-valid calibration and
    # keep writing on the same resident layer: existing pages retain scales A.
    doc_b = _write_fixed_calibration(path, model_dir, factor=8.0)
    assert doc_b["layers"]["layer0"]["k_scale"] != doc_a["layers"]["layer0"]["k_scale"]
    q_decode = torch.randn(1, HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    k_decode = torch.randn(1, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) * 2
    v_decode = torch.randn(1, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16) * 2
    meta_decode = make_metadata([[0]], [4], [1], [3])
    step_decode = make_step(
        ["r0"], {"r0": ("int8", False)}, decode_ids=("r0",), registry=registry, executed_formats={}
    )
    mixed_kv.forward_mixed_kv(
        impl, step_decode, q_decode, k_decode, v_decode, caches, meta_decode, torch.zeros_like(q_decode)
    )
    assert impl._native_c8_scales is scales_a
    assert step_decode.native_c8_direct_coverage == 1.0
    # The newly written native row is quantized with frozen scale A, not B.
    raw_k = impl._native_c8_pages_cache[0].reshape(-1, KV_HEADS * HEAD_SIZE)
    expected_row = torch.clamp(
        torch.round(k_decode.reshape(-1) * scales_a.k_inv.reshape(-1)), -128, 127
    ).to(torch.int8)
    assert torch.equal(raw_k[3], expected_row)
    deq_k, _ = sidecar_history(impl, torch.cat([k, k_decode]), torch.cat([v, v_decode]))
    expected_deq = (
        raw_k[:4].float() * scales_a.k_scale.reshape(-1).float()
    ).reshape(4, KV_HEADS, HEAD_SIZE).to(torch.bfloat16)
    assert torch.equal(deq_k, expected_deq)
    step_decode.commit_native_layouts()


def test_scheduler_failed_recving_preempts_running_request_for_recompute():
    from vllm.v1.request import RequestStatus

    from vllm_ascend.core.mixed_kv_scheduler import MixedKVScheduler

    class _Queue:
        def __init__(self):
            self.items = []

        def prepend_request(self, request):
            self.items.insert(0, request)

    class _Request:
        def __init__(self):
            self.request_id = "r1"
            self.status = RequestStatus.RUNNING
            self.num_computed_tokens = 12
            self.spec_token_ids = []
            self.drop_stale_output = False
            self.num_stale_output_tokens = 0
            self.num_in_flight_tokens = 2
            self.num_output_placeholders = 0
            self.num_output_placeholder_steps = 0
            self.num_preemptions = 0

    request = _Request()
    scheduler = object.__new__(MixedKVScheduler)
    scheduler.requests = {"r1": request}
    scheduler.running = [request]
    scheduler.waiting = _Queue()
    scheduler.reset_preempted_req_ids = set()
    scheduler.aux_output_connector = None
    scheduler.encoder_cache_manager = SimpleNamespace(free=lambda req: None)
    scheduler._pending_encoder_input_ids = {}
    scheduler._inflight_prefills = set()
    scheduler._free_request_blocks = lambda req: None
    scheduler.collect_stats = False

    affected = scheduler._handle_failed_recving({"r1", "already-gone"})
    assert affected == {"r1"}
    assert request.status == RequestStatus.PREEMPTED
    assert request.num_computed_tokens == 0
    assert request.num_preemptions == 1
    assert scheduler.running == []
    assert scheduler.waiting.items == [request]
    assert scheduler.reset_preempted_req_ids == {"r1"}


def test_fixed_calibration_holdout_saturation_report(model_dir, tmp_path):
    calib_path = tmp_path / "calibration.json"
    holdout_path = tmp_path / "holdout.json"
    _write_fixed_calibration(calib_path, model_dir, factor=1.0)
    # Held-out abs-max within the frozen 1.25x margin is not saturated.
    _write_fixed_calibration(holdout_path, model_dir, factor=1.1)
    result = calib.main(
        [
            "validate",
            "--file",
            str(calib_path),
            "--model",
            str(model_dir),
            "--layer",
            f"layer0:{KV_HEADS}:{HEAD_SIZE}",
            "--holdout-file",
            str(holdout_path),
        ]
    )
    assert result == 0
    calib_doc = json.loads(calib_path.read_text())
    holdout_doc = json.loads(holdout_path.read_text())
    report, reason = calib.evaluate_holdout_calibration(
        calib_doc, holdout_doc, model_dir, {"layer0": (KV_HEADS, HEAD_SIZE)}
    )
    assert reason is None
    assert report["max_saturation_rate"] == 0.0
    assert report["layers"]["layer0"]["k_scale"]["max_scale_ratio"] <= calib.SCALE_MULTIPLIER

    # Held-out abs-max above 1.25x the calibration abs-max saturates the frozen scale.
    _write_fixed_calibration(holdout_path, model_dir, factor=2.0)
    report, reason = calib.evaluate_holdout_calibration(
        calib_doc, json.loads(holdout_path.read_text()), model_dir, {"layer0": (KV_HEADS, HEAD_SIZE)}
    )
    assert reason is None
    assert report["max_saturation_rate"] == 1.0
    assert report["layers"]["layer0"]["v_scale"]["saturated_channels"] == KV_HEADS * HEAD_SIZE
    assert calib.main(
        [
            "validate",
            "--file",
            str(calib_path),
            "--model",
            str(model_dir),
            "--layer",
            f"layer0:{KV_HEADS}:{HEAD_SIZE}",
            "--holdout-file",
            str(holdout_path),
        ]
    ) == 1
    # Missing holdout layer or wrong snapshot does not silently pass.
    report, reason = calib.evaluate_holdout_calibration(
        calib_doc,
        {"version": 1, "frozen": True, "model_snapshot": calib_doc["model_snapshot"], "layers": {}},
        model_dir,
        {"layer0": (KV_HEADS, HEAD_SIZE)},
    )
    assert report is None and reason == "holdout_layer_missing"


def test_a2_split_uses_fused_legacy_subset(fake_npu, model_dir):
    from unittest.mock import patch

    impl = make_impl(model_dir, split=True, layer_name="layer0")
    registry = NativeC8Layouts()
    torch.manual_seed(11)
    hist_k = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    hist_v = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    _, caches, _, _, _, _ = _native_prefill(
        impl, registry, 2, 0, keys=hist_k, values=hist_v
    )
    # Seed a resident BF16 legacy request at page 4.
    bf_hist_k = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    bf_hist_v = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    caches[0][4, :2] = bf_hist_k
    caches[1][4, :2] = bf_hist_v

    cur_k = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    cur_v = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    query = torch.randn(2, HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    metadata = make_metadata(
        [[4], [0]], [3, 3], [1, 1], [4 * BLOCK_SIZE + 2, 2]
    )
    step = MixedKVStep(
        ("bf16", "native"),
        {"bf16": ("bf16", False), "native": ("int8", False)},
        ("bf16", "native"),
        executed_formats={},
        optimize_decode=True,
        fuse_decode_kv=True,
        fuse_decode_kv_write=False,
        verify_fused_decode_kv=True,
        layout_registry=registry,
    )
    seen_tables = []

    def gather(caches_arg, _views, table, descriptors, total, *, current_kv=None, slots=None, **kwargs):
        assert current_kv is None and slots is None
        seen_tables.append(table.tolist())
        outputs = []
        for cache in caches_arg:
            parts = []
            for request, start, length, _dest, code, _current in descriptors.tolist():
                assert code == 0
                pos = torch.arange(start, start + length)
                pages = table[request, pos // BLOCK_SIZE].long()
                offsets = pos % BLOCK_SIZE
                parts.append(cache[pages, offsets])
            outputs.append(torch.cat(parts))
        return outputs

    class _FakeTriton(SimpleNamespace):
        def gather_decode_kv(self, *args, **kwargs):
            return gather(*args, **kwargs)

    fake_triton = _FakeTriton(READ_TILE=16)
    with (
        patch.dict("sys.modules", {"vllm_ascend.ops.triton.mixed_kv_decode": fake_triton}),
        patch.object(mixed_kv, "_fused_decode_layout", return_value=True),
    ):
        out = torch.zeros_like(query)
        mixed_kv.forward_mixed_kv(impl, step, query, cur_k, cur_v, caches, metadata, out)
    assert step.native_c8_layers == 1
    assert step.native_c8_decode_layers == 1
    assert step.native_c8_direct_coverage == 0.5
    assert step.native_c8_extra_fia_calls == 1
    assert step.fia_calls == 2
    assert step.fused_kv_layers == 1
    assert step.verified_fused_kv_layers == 1
    # The legacy subset plan only sees the BF16 row's local table.
    assert seen_tables == [[[4]]]
    # BF16 current token was written to the legacy cache; native cache stays untouched.
    assert torch.equal(caches[0][4, 2], cur_k[0])
    assert torch.equal(caches[1][4, 2], cur_v[0])
    assert torch.all(caches[0][1] == -9)
    # Output rows correspond to their own request even with a subset fused plan.
    expected_bf16 = dense_attention(
        query[:1], torch.cat([bf_hist_k, cur_k[:1]]), torch.cat([bf_hist_v, cur_v[:1]]), [1], [3], impl.scale
    )
    scal = impl._native_c8_scales
    raw_k = impl._native_c8_pages_cache[0].reshape(-1, KV_HEADS * HEAD_SIZE)
    raw_v = impl._native_c8_pages_cache[1].reshape(-1, KV_HEADS * HEAD_SIZE)
    actual_native_k = (
        raw_k[:3].float() * scal.k_scale.reshape(-1).float()
    ).reshape(3, KV_HEADS, HEAD_SIZE).to(torch.bfloat16)
    actual_native_v = (
        raw_v[:3].float() * scal.v_scale.reshape(-1).float()
    ).reshape(3, KV_HEADS, HEAD_SIZE).to(torch.bfloat16)
    expected_native = dense_attention(
        query[1:], actual_native_k, actual_native_v, [1], [3], impl.scale
    )
    assert torch.allclose(out[:1], expected_bf16, atol=1e-2, rtol=1e-2)
    assert torch.allclose(out[1:], expected_native, atol=1e-2, rtol=1e-2)
    step.commit_native_layouts()


def _load_smoke_module():
    import importlib.util
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[2]
        / "e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py"
    )
    spec = importlib.util.spec_from_file_location("mixed_kv_smoke_test_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_split_smoke_verify_requires_fused_and_native_layers(tmp_path):
    smoke = _load_smoke_module()
    record = {
        "id": 1,
        "formats": {"b": ["bf16", False], "i": ["int8", False]},
        "requests": ["b", "i"],
        "decode": ["b", "i"],
        "attention_layers": 8,
        "expected_attention_layers": 8,
        "executed_formats": {"bf16": 8, "int8": 8},
        "converted_layers": 0,
        "fia_calls": 16,
        "native_c8_layers": 8,
        "native_c8_decode_layers": 8,
        "fused_kv_layers": 8,
        "verified_fused_kv_layers": 8,
        "native_c8_history_gathers": 0,
        "native_c8_migration_bytes": 0,
        "native_c8_direct_coverage": 0.5,
    }
    log = tmp_path / "trace.log"
    log.write_text("mixed_kv_forward " + json.dumps(record) + "\n")
    smoke.verify(
        str(log),
        "int8",
        optimize_decode=True,
        fuse_decode_kv=True,
        split_mixed_layout=True,
    )
    for field in ("fused_kv_layers", "verified_fused_kv_layers", "native_c8_decode_layers"):
        bad = dict(record, **{field: 7})
        log.write_text("mixed_kv_forward " + json.dumps(bad) + "\n")
        with pytest.raises(SystemExit):
            smoke.verify(
                str(log),
                "int8",
                optimize_decode=True,
                fuse_decode_kv=True,
                split_mixed_layout=True,
            )
    bad = dict(record, native_c8_history_gathers=1)
    log.write_text("mixed_kv_forward " + json.dumps(bad) + "\n")
    with pytest.raises(SystemExit):
        smoke.verify(
            str(log),
            "int8",
            optimize_decode=True,
            fuse_decode_kv=True,
            split_mixed_layout=True,
        )


def test_a2_split_fused_legacy_subset_noncontiguous_and_reordered(fake_npu, model_dir):
    from unittest.mock import patch

    impl = make_impl(model_dir, split=True, layer_name="layer0")
    registry = NativeC8Layouts()
    torch.manual_seed(23)
    native_hist_k = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    native_hist_v = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    _, caches, _, _, _, _ = _native_prefill(
        impl, registry, 2, 0, keys=native_hist_k, values=native_hist_v
    )
    registry.commit("legacy_i8", "legacy")
    registry.commit("bf16", "legacy")
    # Row 0: resident legacy INT8 at page 4. Row 2: resident BF16 at page 8.
    i8_hist_k = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    i8_hist_v = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    bf_hist_k = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    bf_hist_v = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    write_quantized(caches[0], torch.tensor([4, 4]), torch.tensor([0, 1]), i8_hist_k, "int8")
    write_quantized(caches[1], torch.tensor([4, 4]), torch.tensor([0, 1]), i8_hist_v, "int8")
    caches[0][8, :2] = bf_hist_k
    caches[1][8, :2] = bf_hist_v

    query = torch.randn(3, HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    cur_k = torch.randn(3, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    cur_v = torch.randn(3, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    metadata = make_metadata(
        [[4], [0], [8]],
        [3, 3, 3],
        [1, 1, 1],
        [4 * BLOCK_SIZE + 2, 2, 8 * BLOCK_SIZE + 2],
    )
    step = MixedKVStep(
        ("legacy_i8", "native", "bf16"),
        {
            "legacy_i8": ("int8", False),
            "native": ("int8", False),
            "bf16": ("bf16", False),
        },
        ("legacy_i8", "native", "bf16"),
        executed_formats={},
        optimize_decode=True,
        fuse_decode_kv=True,
        fuse_decode_kv_write=False,
        verify_fused_decode_kv=True,
        layout_registry=registry,
    )
    seen_tables = []
    seen_orders = []

    def gather(caches_arg, _views, table, descriptors, total, *, current_kv=None, slots=None, **kwargs):
        assert current_kv is None and slots is None
        seen_tables.append(table.tolist())
        tile_list = descriptors.tolist()
        seen_orders.append([row[0] for row in tile_list])
        outputs = []
        for cache in caches_arg:
            parts = []
            for request, start, length, _dest, code, _current in tile_list:
                pos = torch.arange(start, start + length)
                pages = table[request, pos // BLOCK_SIZE].long()
                offsets = pos % BLOCK_SIZE
                if code == 0:
                    parts.append(cache[pages, offsets])
                else:
                    assert code == 1
                    parts.append(read_quantized(cache, pages, offsets, "int8"))
            outputs.append(torch.cat(parts))
        return outputs

    class _FakeTriton(SimpleNamespace):
        def gather_decode_kv(self, *args, **kwargs):
            return gather(*args, **kwargs)

    fake_triton = _FakeTriton(READ_TILE=16)
    with (
        patch.dict("sys.modules", {"vllm_ascend.ops.triton.mixed_kv_decode": fake_triton}),
        patch.object(mixed_kv, "_fused_decode_layout", return_value=True),
    ):
        out = torch.zeros_like(query)
        mixed_kv.forward_mixed_kv(impl, step, query, cur_k, cur_v, caches, metadata, out)

    assert step.native_c8_layers == 1
    assert step.native_c8_decode_layers == 1
    assert step.native_c8_legacy_fia_calls == 1
    assert step.fia_calls == 2
    assert step.fused_kv_layers == 1
    assert step.verified_fused_kv_layers == 1
    assert step.native_c8_direct_coverage == 1 / 3
    # Legacy subset only sees local rows [legacy_i8 -> table 0 (page 4), bf16 -> table 1 (page 8)],
    # and BF16 is visited before INT8 in the fused plan.
    assert len(seen_tables) == 1 and len(seen_tables[0]) == 2
    assert sorted(row[0] for row in seen_tables[0]) == [4, 8]
    # Local row 1 is BF16 (page 8) and row 0 is legacy INT8 (page 4); fused order is BF16 then INT8.
    assert seen_orders == [[1, 0]]
    # BF16 row writes row 2 / page 8; legacy INT8 row writes row 0 / page 4.
    assert torch.equal(caches[0][8, 2], cur_k[2])
    assert torch.equal(caches[1][8, 2], cur_v[2])
    expected_i8_k = quantized_roundtrip(torch.cat([i8_hist_k, cur_k[:1]]))
    expected_i8_v = quantized_roundtrip(torch.cat([i8_hist_v, cur_v[:1]]))
    assert torch.equal(
        read_quantized(caches[0], torch.tensor([4, 4, 4]), torch.tensor([0, 1, 2]), "int8"),
        expected_i8_k,
    )
    assert torch.equal(
        read_quantized(caches[1], torch.tensor([4, 4, 4]), torch.tensor([0, 1, 2]), "int8"),
        expected_i8_v,
    )
    # Native request wrote only its sidecar; its legacy row page 0 offset 2 stays untouched.
    assert torch.all(caches[0][0, 2] == -9)
    bf_ref = dense_attention(
        query[2:],
        torch.cat([bf_hist_k, cur_k[2:]]),
        torch.cat([bf_hist_v, cur_v[2:]]),
        [1],
        [3],
        impl.scale,
    )
    i8_ref = dense_attention(query[:1], expected_i8_k, expected_i8_v, [1], [3], impl.scale)
    scal = impl._native_c8_scales
    raw_k = impl._native_c8_pages_cache[0].reshape(-1, KV_HEADS * HEAD_SIZE)
    raw_v = impl._native_c8_pages_cache[1].reshape(-1, KV_HEADS * HEAD_SIZE)
    native_k = (raw_k[:3].float() * scal.k_scale.reshape(-1).float()).reshape(3, KV_HEADS, HEAD_SIZE).to(torch.bfloat16)
    native_v = (raw_v[:3].float() * scal.v_scale.reshape(-1).float()).reshape(3, KV_HEADS, HEAD_SIZE).to(torch.bfloat16)
    native_ref = dense_attention(query[1:2], native_k, native_v, [1], [3], impl.scale)
    assert torch.allclose(out[0], i8_ref, atol=1e-2, rtol=1e-2)
    assert torch.allclose(out[1], native_ref, atol=1e-2, rtol=1e-2)
    assert torch.allclose(out[2], bf_ref, atol=1e-2, rtol=1e-2)
    step.commit_native_layouts()


def test_tp_head_shard_partition_and_replication():
    from vllm_ascend.attention.native_c8_calibration import head_shard_range, shard_layer_entry

    assert head_shard_range(4, 2, 0, 2) == (0, 2)
    assert head_shard_range(4, 2, 1, 2) == (2, 4)
    assert head_shard_range(4, 4, 0, 1) == (0, 4)
    # Replicated heads: TP4 with 2 global KV heads means ranks 0/1 share head 0.
    assert head_shard_range(2, 1, 0, 4) == (0, 1)
    assert head_shard_range(2, 1, 1, 4) == (0, 1)
    assert head_shard_range(2, 1, 2, 4) == (1, 2)
    assert head_shard_range(2, 1, 3, 4) == (1, 2)
    assert head_shard_range(4, 3, 0, 2) is None
    assert head_shard_range(3, 1, 0, 2) is None

    entry = {
        "kv_heads": 4,
        "head_size": HEAD_SIZE,
        "k_scale": [float(h + 1) for h in range(4) for _ in range(HEAD_SIZE)],
        "v_scale": [float(h + 11) for h in range(4) for _ in range(HEAD_SIZE)],
    }
    k0, v0 = shard_layer_entry(entry, 4, 2, HEAD_SIZE, 0, 2)
    k1, v1 = shard_layer_entry(entry, 4, 2, HEAD_SIZE, 1, 2)
    assert len(k0) == 2 * HEAD_SIZE and set(k0) == {1.0, 2.0}
    assert len(k1) == 2 * HEAD_SIZE and set(k1) == {3.0, 4.0}
    assert set(v0) == {11.0, 12.0} and set(v1) == {13.0, 14.0}
    replicated = {
        "kv_heads": 2,
        "head_size": HEAD_SIZE,
        "k_scale": [1.0] * HEAD_SIZE + [2.0] * HEAD_SIZE,
        "v_scale": [3.0] * HEAD_SIZE + [4.0] * HEAD_SIZE,
    }
    assert shard_layer_entry(replicated, 2, 1, HEAD_SIZE, 0, 4)[0] == [1.0] * HEAD_SIZE
    assert shard_layer_entry(replicated, 2, 1, HEAD_SIZE, 1, 4)[0] == [1.0] * HEAD_SIZE
    assert shard_layer_entry(replicated, 2, 1, HEAD_SIZE, 2, 4)[0] == [2.0] * HEAD_SIZE
    assert shard_layer_entry(replicated, 2, 1, HEAD_SIZE, 3, 4)[0] == [2.0] * HEAD_SIZE


def test_prewarm_tp2_shards_global_calibration_and_consensus_fallback(fake_npu, model_dir, tmp_path):
    from unittest.mock import patch

    doc_collector = calib.NativeC8CalibrationCollector()
    global_heads = 4
    k = torch.empty(2, global_heads, HEAD_SIZE, dtype=torch.bfloat16)
    v = torch.empty_like(k)
    for h in range(global_heads):
        k[:, h, :] = float(h + 1)
        v[:, h, :] = float(h + 11)
    doc_collector.observe("layer0", k, v)
    path = tmp_path / "tp2_calibration.json"
    doc_collector.flush(str(path), model_dir)

    def make_tp_impl(rank):
        impl = make_impl(model_dir, calibration_file=path, layer_name="layer0")
        impl.vllm_config.model_config.get_total_num_kv_heads = lambda: global_heads
        impl._native_c8_test_tp_rank = rank
        impl._native_c8_test_tp_size = 2
        return impl

    impl0, impl1 = make_tp_impl(0), make_tp_impl(1)
    layers0 = {"layer0": SimpleNamespace(impl=impl0, layer_name="layer0", kv_cache=make_caches())}
    layers1 = {"layer0": SimpleNamespace(impl=impl1, layer_name="layer0", kv_cache=make_caches())}
    with patch.object(mixed_kv, "_native_c8_gather_reason_codes", side_effect=lambda code, device, tp: [0, 0]):
        mixed_kv.prewarm_native_c8_layers(layers0, max_num_reqs=1, max_num_tokens=8)
        mixed_kv.prewarm_native_c8_layers(layers1, max_num_reqs=1, max_num_tokens=8)
    assert getattr(impl0, "_native_c8_calibration_unavailable_reason", None) is None
    assert getattr(impl1, "_native_c8_calibration_unavailable_reason", None) is None
    doc = json.loads(path.read_text())
    scales0 = impl0._native_c8_fixed_scales_cpu[0]
    scales1 = impl1._native_c8_fixed_scales_cpu[0]
    expected0 = (
        torch.tensor(doc["layers"]["layer0"]["k_scale"], dtype=torch.float32)
        .reshape(global_heads, HEAD_SIZE)[:2]
    )
    expected1 = (
        torch.tensor(doc["layers"]["layer0"]["k_scale"], dtype=torch.float32)
        .reshape(global_heads, HEAD_SIZE)[2:]
    )
    assert torch.equal(scales0, expected0)
    assert torch.equal(scales1, expected1)
    # Consensus fallback: rank1 reports missing calibration while rank0 is valid.
    impl2 = make_tp_impl(0)
    layers2 = {"layer0": SimpleNamespace(impl=impl2, layer_name="layer0", kv_cache=make_caches())}
    with patch.object(
        mixed_kv, "_native_c8_gather_reason_codes", side_effect=lambda code, device, tp: [0, 1]
    ):
        mixed_kv.prewarm_native_c8_layers(layers2, max_num_reqs=1, max_num_tokens=8)
    assert impl2._native_c8_calibration_unavailable_reason == "fixed_calibration_file_missing"
    assert impl2._native_c8_fixed_scales_cpu is None
    registry = NativeC8Layouts()
    q = torch.randn(2, HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    kk = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    vv = torch.randn(2, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    caches = make_caches()
    meta = make_metadata([[0]], [2], [2], slots_for([0], 0, 2))
    step = make_step(["r"], {"r": ("int8", False)}, registry=registry, executed_formats={})
    mixed_kv.forward_mixed_kv(impl2, step, q, kk, vv, caches, meta, torch.zeros_like(q))
    assert step.native_c8_layers == 0
    assert step.native_c8_fallback_reasons.get("fixed_calibration_file_missing", 0) == 1
    assert step.native_c8_layer_events[0]["decisions"] == {"r": "legacy"}


def test_tp_migration_failure_coordination():
    from types import SimpleNamespace
    from unittest.mock import patch

    import vllm.distributed.parallel_state as parallel_state

    device = torch.device("cpu")

    def fake_group(aggregate):
        def all_reduce(flag):
            return flag.clone() * 0.0 + aggregate

        return SimpleNamespace(world_size=2, all_reduce=all_reduce)

    # Rank that did not fail learns peer failure from the FP32 one-element all-reduce.
    with patch.object(parallel_state, "get_tp_group", return_value=fake_group(1.0)):
        assert mixed_kv._native_c8_coordinate_migration_failure(False, device, 2) is True
    # No rank failed: coordination returns False and keeps migration on the fast path.
    with patch.object(parallel_state, "get_tp_group", return_value=fake_group(0.0)):
        assert mixed_kv._native_c8_coordinate_migration_failure(False, device, 2) is False
    # Local failure stays failed even if the collective path is unavailable.
    assert mixed_kv._native_c8_coordinate_migration_failure(True, device, 2) is True
    assert mixed_kv._native_c8_coordinate_migration_failure(False, device, 1) is False


def test_m5_paged_mixed_decode_bf16_direct_and_no_migration(fake_npu, model_dir, monkeypatch):
    def _ref_paged_bf16(impl, query, key_view, value_view, block_table, query_ends, kv_lens, mask, block_size, *, decode=False):
        outputs = []
        q_start = 0
        kv_heads = impl.num_kv_heads
        dim = impl.head_size
        for row, (q_end, kv_len) in enumerate(zip(query_ends, kv_lens, strict=True)):
            pages = block_table[row, : (kv_len + block_size - 1) // block_size].long()
            offsets = torch.arange(kv_len) % block_size
            if pages.numel() > 1:
                offsets = torch.arange(kv_len) % block_size
                pages = block_table[row, torch.arange(kv_len) // block_size].long()
            k = key_view[pages, offsets].float().reshape(kv_len, kv_heads, dim)
            v = value_view[pages, offsets].float().reshape(kv_len, kv_heads, dim)
            q = query[q_start:q_end]
            outputs.append(dense_attention(q, k, v, [q.shape[0]], [kv_len], impl.scale))
            q_start = q_end
        return torch.cat(outputs)
    monkeypatch.setattr(mixed_kv, "_paged_bf16_attention", _ref_paged_bf16)
    impl = make_impl(model_dir, split=True, layer_name="layer0")
    impl.vllm_config.additional_config["mixed_kv_cache_config"]["paged_mixed_decode"] = True
    caches = make_caches()
    formats = {"b0": ("bf16", False), "i1": ("int8", False), "b2": ("bf16", False)}
    query = torch.randn(6, HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    key = torch.randn(6, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    value = torch.randn(6, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    slots = [0, 1, BLOCK_SIZE, BLOCK_SIZE + 1, 2 * BLOCK_SIZE, 2 * BLOCK_SIZE + 1]
    meta = make_metadata([[0], [1], [2]], [2, 2, 2], [2, 2, 2], slots, mask=torch.zeros(1))
    step1 = make_step(["b0", "i1", "b2"], formats, decode_ids=(), executed_formats={})
    out1 = torch.zeros_like(query)
    forward_mixed_kv(impl, step1, query, key, value, caches, meta, out1)
    assert step1.paged_mixed_decode_layers == 1
    assert step1.paged_mixed_decode_fia_calls == 1
    assert step1.paged_mixed_decode_bf16_tokens == 4
    assert step1.native_c8_layers == 1
    assert step1.native_c8_migration_bytes == 0
    assert step1.native_c8_history_gathers == 0
    for row, page in enumerate([0, 1, 2]):
        start = row * 2
        assert torch.equal(caches[0][page, :2], key[start:start + 2])
        assert torch.equal(caches[1][page, :2], value[start:start + 2])
    # Decode step with non-contiguous BF16 rows (0,2) around native INT8 row 1.
    dq = torch.randn(3, HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    dk = torch.randn(3, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    dv = torch.randn(3, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    dmeta = make_metadata(
        [[0], [1], [2]], [3, 3, 3], [1, 1, 1],
        [2, BLOCK_SIZE + 2, 2 * BLOCK_SIZE + 2],
    )
    step2 = make_step(["b0", "i1", "b2"], formats, decode_ids=("b0", "i1", "b2"), executed_formats={})
    out2 = torch.zeros_like(dq)
    forward_mixed_kv(impl, step2, dq, dk, dv, caches, dmeta, out2)
    assert step2.paged_mixed_decode_layers == 1
    assert step2.paged_mixed_decode_fia_calls == 1
    assert step2.paged_mixed_decode_bf16_tokens == 2
    assert step2.native_c8_layers == 1
    assert step2.native_c8_decode_layers == 1
    assert step2.native_c8_mixed_layers == 1
    assert step2.native_c8_migration_bytes == 0
    assert step2.native_c8_history_gathers == 0
    assert step2.fia_calls == 2
    assert step2.attention_layers == 1
    assert step2.executed_formats == {"bf16": 1, "int8": 1}
    scales = impl._native_c8_scales
    assert scales is not None
    raw_k = impl._native_c8_pages_cache[0][1, :3].float().reshape(3, -1)
    raw_v = impl._native_c8_pages_cache[1][1, :3].float().reshape(3, -1)
    int8_k = (raw_k * scales.k_scale.reshape(-1).float()).reshape(3, KV_HEADS, HEAD_SIZE).to(torch.bfloat16)
    int8_v = (raw_v * scales.v_scale.reshape(-1).float()).reshape(3, KV_HEADS, HEAD_SIZE).to(torch.bfloat16)
    refs = {
        0: (caches[0][0, :3], caches[1][0, :3]),
        1: (int8_k, int8_v),
        2: (caches[0][2, :3], caches[1][2, :3]),
    }
    for row in range(3):
        k_hist, v_hist = refs[row]
        ref = dense_attention(dq[row:row + 1], k_hist, v_hist, [1], [3], impl.scale)
        assert torch.allclose(out2[row:row + 1], ref, atol=1e-2, rtol=1e-2)


def test_m6_mixed_graph_capture_step_and_permuted_provider_rows():
    step = mixed_kv.make_mixed_graph_capture_step(None, 8)
    assert len(step.request_ids) == 8
    assert [step.formats[rid][0] for rid in step.request_ids] == [
        "bf16", "bf16", "bf16", "bf16", "int8", "int8", "int8", "int8",
    ]
    fake_step = SimpleNamespace(
        request_ids=("r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"),
        formats={
            "r0": ("bf16", False),
            "r1": ("int8", False),
            "r2": ("bf16", False),
            "r3": ("int8", False),
            "r4": ("bf16", False),
            "r5": ("int8", False),
            "r6": ("bf16", False),
            "r7": ("int8", False),
        },
    )
    metadata = {"layer0": SimpleNamespace(seq_lens_list=[11, 12, 13, 14, 15, 16, 17, 18])}
    token = mixed_kv.active_mixed_kv_step.set(fake_step)
    try:
        bf16 = mixed_kv.MixedGraphParamProvider("layer0", "bf16").resolve(metadata)
        int8 = mixed_kv.MixedGraphParamProvider("layer0", "int8").resolve(metadata)
    finally:
        mixed_kv.active_mixed_kv_step.reset(token)
    assert bf16 == {"actual_seq_lengths_kv": [11, 13, 15, 17]}
    assert int8 == {"actual_seq_lengths_kv": [12, 14, 16, 18]}
    # Different arrival permutation refreshes both subsets.
    fake_step.formats = {rid: ("bf16" if i in (1, 3, 4, 7) else "int8", False)
                         for i, rid in enumerate(fake_step.request_ids)}
    token = mixed_kv.active_mixed_kv_step.set(fake_step)
    try:
        bf16 = mixed_kv.MixedGraphParamProvider("layer0", "bf16").resolve(metadata)
    finally:
        mixed_kv.active_mixed_kv_step.reset(token)
    assert bf16 == {"actual_seq_lengths_kv": [12, 14, 15, 18]}


def test_m6_prepare_mixed_graph_state_persistent_buffers(model_dir):
    impl = make_impl(model_dir, split=True, layer_name="l0")
    caches = tuple(
        torch.zeros(3, BLOCK_SIZE, KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
        for _ in range(2)
    )
    layer = SimpleNamespace(impl=impl, kv_cache=caches, layer_name="l0")
    block_tables = SimpleNamespace(block_tables=[SimpleNamespace(gpu=torch.zeros(8, 4, dtype=torch.int32))])
    kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["l0"])])
    attn_groups = [[SimpleNamespace(layer_names=["l0"], kernel_block_table=torch.zeros(1, 8, 20))]]
    prepared = mixed_kv.prepare_mixed_graph_state(
        {"l0": layer}, block_tables, kv_cache_config, attn_groups
    )
    assert prepared["buffers"]["bf_rows"].tolist() == [0, 1, 2, 3]
    assert prepared["buffers"]["i8_rows"].tolist() == [4, 5, 6, 7]
    state = prepared["layers"]["l0"]
    assert state["bf_table"].shape == (4, 20)
    assert state["bf_slots"].dtype == torch.int32
    assert state["bf_out"].shape == (4, HEADS, HEAD_SIZE)
    graph = SimpleNamespace()
    token = mixed_kv.set_mixed_graph_prepared(prepared)
    try:
        layer_name, buffers, captured_state = mixed_kv._mixed_graph_layer_state(
            graph,
            impl,
            SimpleNamespace(block_tables=torch.zeros(8, 20, dtype=torch.int32)),
            torch.zeros(8, HEADS, HEAD_SIZE, dtype=torch.bfloat16),
            None,
            BLOCK_SIZE,
            None,
        )
    finally:
        mixed_kv.reset_mixed_graph_prepared(token)
    assert layer_name == "l0"
    assert buffers is prepared["buffers"]
    assert captured_state is state
