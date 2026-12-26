# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.attention.mixed_kv import (
    MixedKVStep,
    forward_mixed_kv,
    read_quantized,
    write_quantized,
)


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
    step = MixedKVStep(("low", "high"), {"high": ("bf16", False), "low": ("int8", True)}, executed_formats={})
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
