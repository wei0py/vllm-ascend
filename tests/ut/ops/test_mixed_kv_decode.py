# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.attention.mixed_kv import _page_views, read_quantized, write_quantized
from vllm_ascend.core.mixed_kv_arena import STORAGE_PRECISIONS

ROOT = Path(__file__).resolve().parents[3]


def _cache_pair(hnd, pages=4, block=16, heads=2, dim=8):
    shape = (pages, heads, block, dim) if hnd else (pages, block, heads, dim)
    caches = tuple(torch.full(shape, -9, dtype=torch.bfloat16) for _ in range(2))
    return tuple(cache.transpose(1, 2) if hnd else cache for cache in caches)


def _kernel_store(cache, pages, offsets, data, precision):
    """CPU stand-in for `_append_current`: same quantizer, INT4 nibble order and scale slot."""
    if precision == "bf16":
        cache[pages, offsets] = data
        return data
    limit = 7 if precision == "int4" else 127
    values = data.float()
    scales = (values.abs().amax(dim=-1, keepdim=True) / limit).clamp_min(torch.finfo(torch.float32).tiny)
    codes = (values / scales).round().clamp(-limit, limit).to(torch.int32)
    payload, scale_page = _page_views(cache, precision)
    if precision == "int4":
        packed = (codes[..., 0::2] & 15) | ((codes[..., 1::2] & 15) << 4)
        payload[pages, offsets] = packed.to(torch.int8)
    else:
        payload[pages, offsets] = codes.to(torch.int8)
    scale_page[pages, offsets] = scales
    return read_quantized(cache, pages, offsets, precision)


def _reference_store(cache, pages, offsets, data, precision):
    if precision == "bf16":
        cache[pages, offsets] = data
        return cache[pages, offsets]
    write_quantized(cache, pages, offsets, data, precision)
    return read_quantized(cache, pages, offsets, precision)


@pytest.mark.parametrize("hnd", [False, True])
@pytest.mark.parametrize("precision", STORAGE_PRECISIONS)
def test_current_token_store_matches_reference_cache_bytes(hnd, precision):
    fused = _cache_pair(hnd)
    reference = tuple(cache.clone() for cache in fused)
    pages = torch.tensor([2, 1, 2])
    offsets = torch.tensor([1, 3, 0])
    key = torch.arange(48, dtype=torch.bfloat16).reshape(3, 2, 8) / 7
    value = -key
    key[1].zero_()
    key[0, :, 0] = 7 if precision == "int4" else 127
    for cache, data in zip(fused, (key, value), strict=True):
        _kernel_store(cache, pages, offsets, data, precision)
    for cache, data in zip(reference, (key, value), strict=True):
        _reference_store(cache, pages, offsets, data, precision)
    for actual, expected in zip(fused, reference, strict=True):
        assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
        assert torch.all(actual[0] == -9)
        assert torch.all(actual[2, 2] == -9)


@pytest.mark.parametrize("hnd", [False, True])
def test_fused_write_quantizer_matches_reference_bytes_for_mixed_rows(hnd):
    fused = _cache_pair(hnd, pages=6, block=16, heads=2, dim=8)
    reference = tuple(cache.clone() for cache in fused)
    formats = ("int8", "bf16", "int4")
    slots = torch.tensor([33, 18, 80])
    key = torch.arange(48, dtype=torch.bfloat16).reshape(3, 2, 8) / 5
    value = key.flip(-1)
    key[0, :, 0] = 127
    key[2, :, 0] = 7
    key[1].zero_()
    pages, offsets = slots // 16, slots % 16
    restored = []
    for caches, store in ((fused, _kernel_store), (reference, _reference_store)):
        rows = []
        for cache, data in zip(caches, (key, value), strict=True):
            current = []
            for request, precision in enumerate(formats):
                current.append(
                    store(
                        cache,
                        pages[request : request + 1],
                        offsets[request : request + 1],
                        data[request : request + 1],
                        precision,
                    )
                )
            rows.append(torch.cat(current))
        if caches is fused:
            restored = rows
    for actual, expected in zip(fused, reference, strict=True):
        assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
    for cache, rows, data in zip(reference, restored, (key, value), strict=True):
        for request, precision in enumerate(formats):
            expected = (
                data[request : request + 1]
                if precision == "bf16"
                else read_quantized(cache, pages[request : request + 1], offsets[request : request + 1], precision)
            )
            assert torch.equal(rows[request : request + 1].view(torch.int16), expected.view(torch.int16))


def test_append_decode_kv_launches_write_only_kernel():
    from vllm_ascend.ops.triton import mixed_kv_decode

    caches = _cache_pair(False, pages=3, block=16, heads=2, dim=8)
    key = torch.randn(3, 2, 8, dtype=torch.bfloat16)
    value = torch.randn(3, 2, 8, dtype=torch.bfloat16)
    slots = torch.tensor([1, 17, 32], dtype=torch.int32)
    formats = torch.tensor([1, 0, 2], dtype=torch.int32)
    views = tuple(_page_views(cache, "int8") for cache in caches)
    launched = {}

    class FakeKernel:
        def __getitem__(self, grid):
            launched["grid"] = grid

            def launch(*args):
                launched["args"] = args

            return launch

    with (
        patch.object(mixed_kv_decode, "_append_mixed_kv", FakeKernel()),
        patch("vllm_ascend.ops.triton.triton_utils.get_vectorcore_num", return_value=8),
    ):
        result = mixed_kv_decode.append_decode_kv(caches, views, (key, value), slots, formats, emit_current=True)
    assert result is not None
    assert launched["grid"] == (6,)
    assert launched["args"][8] is slots
    assert launched["args"][9] is formats
    assert launched["args"][-1] is True
    assert result[0].shape == key.shape


def test_mixed_kv_append_probe_dry_run():
    command = [
        sys.executable,
        str(ROOT / "benchmarks" / "mixed_kv_append.py"),
        "--dry-run",
        "--batch-sizes",
        "4",
        "--contexts",
        "129",
        "641",
        "--block-sizes",
        "128",
        "640",
        "--layouts",
        "nd",
        "hnd",
        "--precisions",
        "bf16",
        "int8",
        "int4",
        "mixed",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    result = subprocess.run(command, check=True, capture_output=True, text=True, cwd=ROOT, env=env)
    cases = [json.loads(line) for line in result.stdout.splitlines() if line]
    assert len(cases) == 2 * 2 * 2 * 4
    assert {case["precision"] for case in cases} == {"bf16", "int8", "int4", "mixed"}
    mixed = next(case for case in cases if case["precision"] == "mixed" and case["batch_size"] == 4)
    assert mixed["formats"] == ["bf16", "int8", "int4", "bf16"]
    assert mixed["num_heads"] == 16
    assert mixed["num_kv_heads"] == 4
    assert mixed["head_size"] == 256
    assert "write_only_standalone" in mixed["cost_split"]
    assert "gather_only" in mixed["cost_split"]
    assert "fused_gather_write" in mixed["cost_split"]
    assert "fia_after_fused" in mixed["cost_split"]
    assert mixed["read_tile"] == 32


def test_quantized_write_gate_allows_one_code_and_rejects_two():
    from vllm_ascend.attention.mixed_kv import quantized_write_stats

    expected = torch.zeros(1000, dtype=torch.int8)
    actual = expected.clone()
    actual[0] = 1
    scales = torch.ones(8, 1)
    stats = quantized_write_stats(actual, expected, scales, scales)
    assert stats["within_tolerance"] is True
    actual[0] = 2
    assert quantized_write_stats(actual, expected, scales, scales)["within_tolerance"] is False
