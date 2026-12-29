# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.attention import mixed_kv
from vllm_ascend.attention.mixed_kv import (
    MixedKVStep,
    _fused_decode_tile_size,
    _has_contiguous_nd_rows,
    _make_fused_decode_plan,
    forward_mixed_kv,
    prepare_paged_qdq,
    read_quantized,
    write_quantized,
)


@pytest.mark.parametrize(("precision", "scale_bits"), [("int8", 1039196611), ("int4", 1074303562)])
def test_quantization_scale_uses_fp32_reciprocal_multiply(precision, scale_bits):
    # INT8 uses the scale bits observed on 910B for this maximum. INT4 also
    # distinguishes reciprocal multiplication from correctly rounded division.
    rows = torch.tensor([[14.9375, 7.46875, -7.46875, 0]], dtype=torch.bfloat16)
    _, scale = mixed_kv._quantize(rows, precision)
    assert scale.view(torch.int32).item() == scale_bits


@pytest.mark.parametrize(
    ("enabled", "count", "last_format", "block_size", "head_size", "expected"),
    [
        (True, 16, ("int8", False), 640, 256, 32),
        (True, 16, ("int8", False), 640, 128, 64),
        (False, 16, ("int8", False), 640, 256, 16),
        (True, 4, ("int8", False), 640, 256, 16),
        (True, 16, ("int8", True), 640, 256, 16),
        (True, 16, ("bf16", False), 640, 256, 16),
        (True, 16, ("int8", False), 48, 256, 16),
    ],
)
def test_wide_decode_tile_requires_large_uniform_int8_batch(
    enabled, count, last_format, block_size, head_size, expected
):
    ids = tuple(str(row) for row in range(count))
    formats = dict.fromkeys(ids, ("int8", False))
    formats[ids[-1]] = last_format
    step = MixedKVStep(ids, formats, ids, fuse_decode_int8_wide=enabled)
    assert _fused_decode_tile_size(step, block_size, head_size) == expected


def test_int8_nd_gather_accepts_page_stride_padding_and_rejects_hnd_rows():
    cache = torch.empty((4, 16, 4, 64), dtype=torch.bfloat16)[1::2]
    assert _has_contiguous_nd_rows(cache)
    hnd = torch.empty((4, 4, 16, 64), dtype=torch.bfloat16).transpose(1, 2)
    assert not _has_contiguous_nd_rows(hnd)


def test_fused_decode_plan_matches_reference_order_and_skips_conversion():
    ids = ("low", "high", "lowest")
    formats = {"low": ("int8", False), "high": ("bf16", False), "lowest": ("int4", False)}
    step = MixedKVStep(ids, formats, decode_request_ids=ids)
    metadata = SimpleNamespace(
        actual_seq_lengths_q=[1, 2, 3],
        seq_lens_list=[18, 3, 1],
        block_tables=torch.tensor([[3, 2], [1, 0], [5, 0]], dtype=torch.int32),
        slot_mapping=torch.tensor([33, 18, 80]),
    )
    plan = _make_fused_decode_plan(step, metadata, block_size=16, tile_size=16)
    assert plan is not None
    assert plan.query_ends == [1, 2, 3]
    assert plan.kv_ends == [3, 21, 22]
    assert plan.request_order == [1, 0, 2]
    assert plan.reordered_rows.tolist() == [1, 0, 2]
    assert [batch.precision for batch in plan.writes] == ["bf16", "int8", "int4"]
    assert [batch.pages.tolist() for batch in plan.writes] == [[1], [2], [5]]
    assert [batch.offsets.tolist() for batch in plan.writes] == [[2], [1], [0]]
    assert plan.descriptors.tolist() == [
        [1, 0, 3, 0, 0, 2],
        [0, 0, 16, 3, 1, -1],
        [0, 16, 2, 19, 1, 1],
        [2, 0, 1, 21, 2, 0],
    ]
    formats["low"] = ("int8", True)
    assert _make_fused_decode_plan(step, metadata, 16, 16) is None
    formats["low"] = ("int8", False)
    step.decode_request_ids = ids[1:]
    assert _make_fused_decode_plan(step, metadata, 16, 16) is None


def test_request_precision_rejects_invalid_values_as_client_errors():
    from vllm import SamplingParams
    from vllm.exceptions import VLLMValidationError

    from vllm_ascend.core.mixed_kv_scheduler import request_precision

    assert request_precision(SamplingParams()) == "bf16"
    for precision in ("bf16", "int8", "int4", "auto"):
        assert request_precision(SamplingParams(extra_args={"kv_cache_precision": precision})) == precision
    with pytest.raises(VLLMValidationError) as exc:
        request_precision(SamplingParams(extra_args={"kv_cache_precision": "fp4"}))
    assert exc.value.parameter == "kv_cache_precision"


@pytest.mark.parametrize("hnd", [False, True])
def test_paged_qdq_matches_quantized_rows_and_converts_only_resident_history(hnd):
    block_size = 4
    ids = ("downshift", "high", "low")
    formats = {"downshift": ("int8", True), "high": ("bf16", False), "low": ("int4", False)}
    step = MixedKVStep(ids, formats, decode_request_ids=ids[:1], executed_formats={}, paged_qdq=True)
    metadata = SimpleNamespace(
        causal=True,
        num_actual_tokens=5,
        actual_seq_lengths_q=[1, 3, 5],
        seq_lens_list=[4, 3, 2],
        block_tables=torch.tensor([[2], [3], [4]], dtype=torch.int32),
        slot_mapping=torch.tensor([11, 13, 14, 16, 17]),
    )
    generator = torch.Generator().manual_seed(8)
    key, value = torch.randn(2, 5, 2, 8, generator=generator, dtype=torch.bfloat16).unbind()
    views = torch.randn(2, 5, block_size, 2, 8, generator=generator, dtype=torch.bfloat16).unbind()
    caches = tuple(cache.transpose(1, 2).contiguous() for cache in views) if hnd else views
    impl = SimpleNamespace(use_bnsd_kv_cache=hnd)
    resident_offsets = torch.arange(3)
    resident_pages = torch.full_like(resident_offsets, 2)
    saved = tuple(cache.clone() for cache in views)
    ref = torch.empty_like(views[0])

    k_qdq, v_qdq = prepare_paged_qdq(impl, step, key, value, caches, metadata)
    for actual, data in zip((k_qdq, v_qdq), (key, value), strict=True):
        assert torch.equal(actual[1:3].view(torch.uint8), data[1:3].view(torch.uint8))
        for start, stop, fmt in ((0, 1, "int8"), (3, 5, "int4")):
            offsets = torch.arange(stop - start)
            pages = torch.zeros_like(offsets)
            write_quantized(ref, pages, offsets, data[start:stop], fmt)
            expected = read_quantized(ref, pages, offsets, fmt)
            assert torch.equal(actual[start:stop].view(torch.uint8), expected.view(torch.uint8))

    for cache, original in zip(caches, saved, strict=True):
        view = cache.transpose(1, 2) if hnd else cache
        expected = original.clone()
        write_quantized(ref, resident_pages, resident_offsets, original[2, :3], "int8")
        expected[2, :3] = read_quantized(ref, resident_pages, resident_offsets, "int8")
        assert torch.equal(view.view(torch.uint8), expected.view(torch.uint8))
    assert step.paged_qdq_layers == step.converted_layers == step.attention_layers == 1
    assert step.executed_formats == {"int8": 1, "bf16": 1, "int4": 1}
    assert step.fused_qdq_layers == step.fia_calls == 0


@pytest.mark.parametrize("hnd", [False, True])
@pytest.mark.parametrize("precision,atol", [("int8", 0.04), ("int4", 0.5)])
def test_quantized_round_trip_preserves_adjacent_bf16_rows(hnd, precision, atol):
    blocks, tokens, heads, width = 4, 4, 2, 8
    shape = (blocks, heads, tokens, width) if hnd else (blocks, tokens, heads, width)
    cache = torch.full(shape, -9, dtype=torch.bfloat16)
    if hnd:
        cache = cache.transpose(1, 2)
    pages = torch.tensor([2, 1, 2])
    offsets = torch.tensor([1, 3, 0])
    data = torch.arange(48, dtype=torch.bfloat16).reshape(3, 2, 8) / 7
    data[0] = -data[0]
    data[1].zero_()

    write_quantized(cache, pages, offsets, data, precision)
    torch.testing.assert_close(read_quantized(cache, pages, offsets, precision), data, atol=atol, rtol=0.01)
    assert torch.all(cache[0] == -9)
    assert torch.all(cache[2, 2:] == -9)


def _reference_fia(*, query, key, value, actual_seq_lengths, actual_seq_lengths_kv, scale, **kwargs):
    outputs = []
    q_start = kv_start = 0
    for q_end, kv_end in zip(actual_seq_lengths, actual_seq_lengths_kv, strict=True):
        q = query[q_start:q_end].float().transpose(0, 1)
        k = key[kv_start:kv_end].float().transpose(0, 1)
        v = value[kv_start:kv_end].float().transpose(0, 1)
        q_len, kv_len = q_end - q_start, kv_end - kv_start
        visible = torch.ones(q_len, kv_len, dtype=torch.bool).tril(kv_len - q_len)
        scores = (q @ k.transpose(-2, -1)) * scale
        output = (scores.masked_fill(~visible, -torch.inf).softmax(-1) @ v).transpose(0, 1)
        outputs.append(output)
        q_start, kv_start = q_end, kv_end
    return torch.cat(outputs).to(query.dtype), None


@pytest.mark.parametrize(
    ("fuse_write", "verify", "corrupt"),
    [
        (False, True, None),
        (False, True, "gather"),
        (True, True, None),
        (True, True, "write"),
        (True, True, "gather"),
        (True, False, None),
    ],
)
def test_fused_decode_matches_reference_and_rejects_bad_kv_before_fia(fuse_write, verify, corrupt):
    ids = ("int4", "bf16", "int8")
    params = {fmt: (fmt, False) for fmt in ids}
    step = MixedKVStep(
        ids,
        params,
        ids,
        executed_formats={},
        optimize_decode=True,
        fuse_decode_kv=True,
        fuse_decode_kv_write=fuse_write,
        verify_fused_decode_kv=verify,
    )
    metadata = SimpleNamespace(
        causal=True,
        actual_seq_lengths_q=[1, 2, 3],
        seq_lens_list=[3, 1, 2],
        block_tables=torch.tensor([[3], [2], [1]], dtype=torch.int32),
        slot_mapping=torch.tensor([50, 32, 17]),
    )
    query, key, value = torch.arange(72, dtype=torch.bfloat16).reshape(3, 3, 1, 8).unbind()
    caches = tuple(torch.full((4, 16, 1, 8), -9, dtype=torch.bfloat16) for _ in range(2))
    for cache, data in zip(caches, (key, value), strict=True):
        write_quantized(cache, torch.tensor([3, 3]), torch.tensor([0, 1]), data[0:1].expand(2, -1, -1), "int4")
        write_quantized(cache, torch.tensor([1]), torch.tensor([0]), data[2:3], "int8")
    baseline_caches = tuple(cache.clone() for cache in caches)
    impl = SimpleNamespace(use_bnsd_kv_cache=False, num_heads=1, num_kv_heads=1, scale=8**-0.5)

    def gather(caches, _views, table, descriptors, _total, *, current_kv, slots, tile_size, poison_output, int8_nd):
        assert (current_kv is not None) == fuse_write
        assert tile_size == 16
        assert poison_output == verify
        assert not int8_nd
        tiles = descriptors.tolist()
        if fuse_write:
            for request, _, _, _, code, current in tiles:
                if current < 0:
                    continue
                slot = slots[request : request + 1]
                for cache, data in zip(caches, current_kv, strict=True):
                    if code:
                        write_quantized(cache, slot // 16, slot % 16, data[request : request + 1], ids[request])
                    else:
                        cache[slot // 16, slot % 16] = data[request : request + 1]
            if corrupt == "write":
                payload, _ = mixed_kv._page_views(caches[1], "int4")
                payload[3, 2, 0, 0].bitwise_xor_(1)
        outputs = []
        for cache in caches:
            parts = []
            for request, start, length, _dest, code, _current in tiles:
                pos = torch.arange(start, start + length)
                pages, offsets = table[request, pos // 16].long(), pos % 16
                part = (
                    read_quantized(cache, pages, offsets, ("bf16", "int8", "int4")[code])
                    if code
                    else cache[pages, offsets]
                )
                parts.append(part)
            outputs.append(torch.cat(parts))
        if corrupt == "gather":
            outputs[1][0].fill_(mixed_kv.GATHER_OUTPUT_SENTINEL)
        return outputs

    fake_triton = SimpleNamespace(gather_decode_kv=gather)
    with patch.dict("sys.modules", {"torch_npu": SimpleNamespace(npu_fused_infer_attention_score=_reference_fia)}):
        baseline = MixedKVStep(ids, params, ids, optimize_decode=True)
        expected = forward_mixed_kv(
            impl, baseline, query, key, value, baseline_caches, metadata, torch.empty_like(query)
        )

    with (
        patch.dict("sys.modules", {"vllm_ascend.ops.triton.mixed_kv_decode": fake_triton}),
        patch.object(mixed_kv, "_fused_decode_layout", return_value=True),
        patch.object(mixed_kv, "_make_fused_decode_plan", wraps=_make_fused_decode_plan) as build_plan,
        patch.object(
            mixed_kv,
            "_attention",
            side_effect=lambda impl, q, k, v, q_end, kv_end, mask: _reference_fia(
                query=q, key=k, value=v, actual_seq_lengths=q_end, actual_seq_lengths_kv=kv_end, scale=impl.scale
            )[0],
        ) as attention,
    ):
        if corrupt:
            error = "V write differs" if corrupt == "write" else "V differs"
            message = f"Fused MixKV {error} from the reference before FIA"
            if corrupt == "gather":
                message += r".*8 mismatched elements equal to the output sentinel"
            with pytest.raises(RuntimeError, match=message):
                forward_mixed_kv(impl, step, query, key, value, caches, metadata, torch.empty_like(query))
            attention.assert_not_called()
            assert step.verified_fused_kv_layers == 0
            return
        for _ in range(2):
            output = forward_mixed_kv(impl, step, query, key, value, caches, metadata, torch.empty_like(query))
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert build_plan.call_count == 1
    assert step.executed_formats == dict.fromkeys(ids, 2)
    assert step.fia_calls == step.fused_kv_layers == step.attention_layers == 2
    assert step.verified_fused_kv_layers == (2 if verify else 0)
    assert step.fused_kv_write_layers == (2 if fuse_write else 0)
    assert not step.plans
    for actual, expected_cache in zip(caches, baseline_caches, strict=True):
        assert torch.equal(actual.view(torch.int16), expected_cache.view(torch.int16))


def test_mixed_forward_downshifts_only_resident_context_and_scatters_outputs():
    generator = torch.Generator().manual_seed(5)

    def activations(count):
        return torch.randn(count, 1, 8, generator=generator).to(torch.bfloat16)

    keys, values = activations(7), activations(7)
    query = activations(3)
    k_cache = torch.full((5, 2, 1, 8), -9, dtype=torch.bfloat16)
    v_cache = torch.full_like(k_cache, -9)
    # Request "low": old tokens at virtual page 3 and first slot of page 1.
    # Request "high": one old token at page 2. Both extend in this forward.
    for cache, data in ((k_cache, keys), (v_cache, values)):
        cache[3] = data[:2]
        cache[1, 0] = data[2]
        cache[2, 0] = data[4]

    inputs = torch.tensor([3, 5, 6])
    metadata = SimpleNamespace(
        causal=True,
        actual_seq_lengths_q=[1, 3],
        seq_lens_list=[4, 3],
        block_tables=torch.tensor([[3, 1], [2, 4]], dtype=torch.int32),
        slot_mapping=torch.tensor([3, 5, 8]),
        attn_mask=torch.ones(2, 2, dtype=torch.bool),
    )
    step = MixedKVStep(
        ("low", "high"),
        {"high": ("bf16", False), "low": ("int8", True)},
        decode_request_ids=("low",),
        executed_formats={},
        optimize_decode=True,
    )
    impl = SimpleNamespace(use_bnsd_kv_cache=False, num_heads=1, num_kv_heads=1, scale=8**-0.5)

    with patch.dict("sys.modules", {"torch_npu": SimpleNamespace(npu_fused_infer_attention_score=_reference_fia)}):
        out = forward_mixed_kv(
            impl,
            step,
            query,
            keys[inputs],
            values[inputs],
            (k_cache, v_cache),
            metadata,
            torch.empty_like(query),
        )

    ref, _ = _reference_fia(
        query=query, key=keys, value=values, actual_seq_lengths=[1, 3], actual_seq_lengths_kv=[4, 7], scale=impl.scale
    )
    torch.testing.assert_close(out[0], ref[0], atol=0.02, rtol=0.02)
    torch.testing.assert_close(out[1:], ref[1:], atol=0, rtol=0)
    torch.testing.assert_close(
        read_quantized(k_cache, torch.tensor([3, 3, 1, 1]), torch.tensor([0, 1, 0, 1]), "int8"),
        keys[:4],
        atol=0.02,
        rtol=0.02,
    )
    assert torch.all(k_cache[0] == -9)
    assert step.attention_layers == 1
    assert step.executed_formats == {"bf16": 1, "int8": 1}
    assert step.converted_layers == 1
    assert step.fia_calls == 2


@pytest.mark.parametrize("hnd", [False, True])
@pytest.mark.parametrize(
    "formats", [("int8", "bf16", "int8"), ("int8", "int8", "int8"), ("int8", "bf16", "int4"), ("int4",) * 3]
)
def test_fixed_decode_optimization_preserves_lengths_order_and_cache(formats, hnd):
    generator = torch.Generator().manual_seed(63)
    query, key, value = torch.randn(3, 3, 2, 8, generator=generator, dtype=torch.bfloat16)
    cache_shape = (6, 2, 2, 8)
    initial = torch.randn(2, *cache_shape, generator=generator, dtype=torch.bfloat16)
    ids = ("first", "second", "third")
    converts = formats[0] == "int8"
    choices = {
        request_id: (fmt, i == 0 and converts) for i, (request_id, fmt) in enumerate(zip(ids, formats, strict=True))
    }
    metadata = SimpleNamespace(
        causal=True,
        actual_seq_lengths_q=[1, 2, 3],
        seq_lens_list=[3, 2, 4],
        block_tables=torch.tensor([[1, 2], [3, 0], [4, 5]], dtype=torch.int32),
        slot_mapping=torch.tensor([4, 7, 11]),
        attn_mask=None,
    )
    impl = SimpleNamespace(use_bnsd_kv_cache=hnd, num_heads=2, num_kv_heads=2, scale=8**-0.5)

    results = []
    for optimize in (False, True):
        caches = initial.clone().unbind(0)
        if hnd:
            caches = tuple(cache.transpose(1, 2).contiguous() for cache in caches)
        for cache in caches:
            view = cache.transpose(1, 2) if hnd else cache
            resident = (((1, 0), (1, 1)), ((3, 0),), ((4, 0), (4, 1), (5, 0)))
            for index, (fmt, positions) in enumerate(zip(formats, resident, strict=True)):
                if fmt == "bf16" or (index == 0 and converts):
                    continue
                pages, offsets = torch.tensor(positions).unbind(-1)
                write_quantized(view, pages, offsets, view[pages, offsets], fmt)
        step = MixedKVStep(ids, choices, decode_request_ids=ids, executed_formats={}, optimize_decode=optimize)
        with patch.dict("sys.modules", {"torch_npu": SimpleNamespace(npu_fused_infer_attention_score=_reference_fia)}):
            output = forward_mixed_kv(impl, step, query, key, value, caches, metadata, torch.empty_like(query))
        assert step.fia_calls == (1 if optimize else len(set(formats)))
        assert step.executed_formats == dict.fromkeys(formats, 1)
        assert step.converted_layers == int(converts)
        results.append((output, *caches))

    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    for baseline, optimized in zip(results[0][1:], results[1][1:], strict=True):
        assert torch.equal(baseline.view(torch.uint8), optimized.view(torch.uint8))
