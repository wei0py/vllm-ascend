# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tests.ut.attention.test_mixed_kv import _reference_fia
from vllm_ascend.attention.mixed_kv import (
    MixedKVStep,
    forward_mixed_kv,
    prepare_packed_kv_step,
    read_packed_bf16,
    read_packed_quantized,
    write_packed_bf16,
)
from vllm_ascend.core.mixed_kv_arena import MixedKVArena, units_for_precision


@pytest.mark.parametrize("kernel_block_size", [1, 2])
@pytest.mark.parametrize("bf16_units,new_precision", [(2, "int8"), (2, "int4"), (4, "int4")])
def test_downshift_releases_storage_for_another_request_in_the_same_forward(
    kernel_block_size, bf16_units, new_precision
):
    arena = MixedKVArena(2 * bf16_units, bf16_units)
    int8_units = units_for_precision("int8", bf16_units)
    arena.allocate([1, 2], "bf16")
    original = arena.take_updates().pages
    assert arena.free_pages("int8") == 0

    arena.downshift([1], resident_tokens=1, block_size=2)
    assert arena.free_pages("int8") == 1
    assert arena.free_pages("bf16") == 0
    assert arena.free_pages("int4") == int8_units
    arena.allocate([3], new_precision)
    updates = arena.take_updates()
    assert updates.pages[3][0] in original[1][int8_units:]
    assert arena.used_units == arena.num_units - int8_units + 1

    addresses = torch.full((arena.num_units + 1, bf16_units), -1, dtype=torch.long)
    addresses[1:3] = torch.tensor([original[1], original[2]])
    packed = prepare_packed_kv_step(
        addresses,
        SimpleNamespace(
            page_updates=updates.pages,
            downshifts=updates.downshifts,
            used_units=arena.used_units,
            used_pages=arena.used_pages,
        ),
        kernel_block_size,
    )
    generator = torch.Generator().manual_seed(31)
    keys, values = torch.randn(2, 5, 1, 8, generator=generator, dtype=torch.bfloat16)
    query = torch.randn(3, 1, 8, generator=generator, dtype=torch.bfloat16)
    old_units = torch.tensor([original[1], original[2]])
    offset = torch.zeros(2, dtype=torch.long)
    # Interleaved component planes match the strided NPU backing.
    backing = torch.zeros(arena.num_units, 2, 2, 1, 16 // bf16_units + 4, dtype=torch.uint8)
    for cache, data in zip(backing.unbind(1), (keys, values), strict=True):
        write_packed_bf16(cache, old_units, offset, data[[0, 2]])
        assert torch.equal(read_packed_bf16(cache, old_units, offset), data[[0, 2]])

    block_tables = torch.arange(1, 4, dtype=torch.int32).unsqueeze(-1)
    if kernel_block_size == 1:
        block_tables = block_tables * 2 + torch.arange(2, dtype=torch.int32)
    metadata = SimpleNamespace(
        causal=True,
        actual_seq_lengths_q=[1, 2, 3],
        seq_lens_list=[2, 2, 1],
        block_tables=block_tables,
        slot_mapping=torch.tensor([3, 5, 6]),
        attn_mask=None,
    )
    impl = SimpleNamespace(use_bnsd_kv_cache=False, num_heads=1, num_kv_heads=1, scale=8**-0.5)
    ids = ("downshift", "high", "new-low")
    formats = dict(zip(ids, (("int8", False), ("bf16", False), (new_precision, False)), strict=True))
    results = []
    for optimize in (False, True):
        step = MixedKVStep(ids, formats, ids, packed=packed, executed_formats={}, optimize_decode=optimize)
        current = backing.clone()
        with patch.dict("sys.modules", {"torch_npu": SimpleNamespace(npu_fused_infer_attention_score=_reference_fia)}):
            result = forward_mixed_kv(
                impl,
                step,
                query,
                keys[[1, 3, 4]],
                values[[1, 3, 4]],
                current.unbind(1),
                metadata,
                torch.empty_like(query),
            )
        assert step.attention_layers == 1
        assert step.executed_formats == dict.fromkeys(("bf16", "int8", new_precision), 1)
        assert step.converted_layers == 1
        assert step.fia_calls == (1 if optimize else len(step.executed_formats))
        results.append((result, current))

    torch.testing.assert_close(results[0][0], results[1][0], atol=0, rtol=0)
    assert torch.equal(results[0][1], results[1][1])
    result, current = results[1]
    _, cache_v = current.unbind(1)

    ref, _ = _reference_fia(
        query=query,
        key=keys,
        value=values,
        actual_seq_lengths=[1, 2, 3],
        actual_seq_lengths_kv=[2, 4, 5],
        scale=impl.scale,
    )
    torch.testing.assert_close(result[0], ref[0], atol=0.025, rtol=0.025)
    torch.testing.assert_close(result[1], ref[1], atol=0, rtol=0)
    torch.testing.assert_close(result[2], ref[2], atol=0.24 if new_precision == "int4" else 0.025, rtol=0.025)
    torch.testing.assert_close(
        read_packed_quantized(cache_v, addresses[1:2, :int8_units], offset[:1], "int8", 8),
        values[0:1],
        atol=0.01,
        rtol=0.02,
    )


@pytest.mark.parametrize("resident_tokens", [0, 3])
def test_releasing_logical_block_cancels_pending_conversion(resident_tokens):
    arena = MixedKVArena(2)
    arena.allocate([1], "bf16")
    old = arena.take_updates().pages[1]
    arena.downshift([1], resident_tokens=resident_tokens, block_size=4)
    arena.free([1])
    arena.allocate([1], "bf16")
    updates = arena.take_updates()

    assert updates.downshifts == []
    assert set(updates.pages[1]) == set(old)
    assert arena.used_units == 2


def test_insufficient_capacity_does_not_mutate_the_arena():
    arena = MixedKVArena(3)
    arena.allocate([1], "bf16")
    with pytest.raises(RuntimeError, match="exceeds its admitted capacity"):
        arena.allocate([2], "bf16")
    arena.allocate([2], "int8")
    assert len(arena.take_updates().pages) == 2
    assert arena.used_units == 3


@pytest.mark.parametrize("bf16_units,low_precision", [(2, "int8"), (4, "int4")])
def test_vllm_admission_can_use_a_reclaimed_packed_unit(bf16_units, low_precision):
    from vllm import SamplingParams
    from vllm.v1.core.sched.output import KVCachePackedMetadata, SchedulerOutput
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
    from vllm.v1.request import Request
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    from vllm_ascend.core.mixed_kv_scheduler import PackedKVCacheManager

    spec = AttentionSpec(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    group = KVCacheGroup.from_layers({"layer": FullAttentionManager.layer_config(spec)})
    num_units = 2 * bf16_units
    config = KVCacheConfig(num_blocks=num_units + 1, kv_cache_tensors=[], kv_cache_groups=[group])
    manager = PackedKVCacheManager(
        config, max_model_len=8, scheduler_block_size=4, hash_block_size=4, enable_caching=False, bf16_units=bf16_units
    )

    def request(name, precision):
        params = SamplingParams(max_tokens=4, extra_args={"kv_cache_precision": precision})
        return Request(request_id=name, prompt_token_ids=[1] * 4, sampling_params=params, pooling_params=None)

    auto = request("a", "auto")
    high = request("b", "bf16")
    low = request("c", low_precision)
    assert manager.allocate_slots(auto, 4) is not None
    assert manager.allocate_slots(high, 4) is not None
    assert manager.block_pool.get_num_free_blocks() == num_units - 2
    assert manager.allocate_slots(low, 4, full_sequence_must_fit=True) is None

    first = manager.arena.take_updates()
    auto.num_computed_tokens = 4
    manager.downshift(auto)
    assert manager.allocate_slots(low, 4, full_sequence_must_fit=True) is not None
    second = manager.arena.take_updates()
    auto_page = manager.get_block_ids("a")[0][0]
    low_page = manager.get_block_ids("c")[0][0]
    assert second.pages[low_page][0] in first.pages[auto_page][bf16_units // 2 :]

    output = SchedulerOutput.make_empty()
    payload = KVCachePackedMetadata(second.pages, second.downshifts, manager.arena.used_units, manager.arena.used_pages)
    output.kv_cache_packed_metadata = payload
    decoded = MsgpackDecoder().decode(MsgpackEncoder().encode(output))
    assert decoded["kv_cache_packed_metadata"]["used_pages"] == 3
    assert MsgpackDecoder(KVCachePackedMetadata).decode(MsgpackEncoder().encode(payload)) == payload

    for req in (auto, high, low):
        manager.free(req)
    assert manager.arena.used_units == 0
    assert manager.block_pool.get_num_free_blocks() == num_units


@pytest.mark.parametrize("attention_first", [True, False])
@pytest.mark.parametrize("full_sequence_must_fit", [False, True])
def test_gdn_blocks_use_only_logical_capacity(attention_first, full_sequence_must_fit):
    from vllm import SamplingParams
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, MambaSpec
    from vllm.v1.request import Request

    from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
    from vllm_ascend.core.mixed_kv_scheduler import PackedKVCacheManager

    attention = FullAttentionSpec(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    gdn = MambaSpec(
        block_size=8, shapes=((4,),), dtypes=(torch.float32,), mamba_type=MambaAttentionBackendEnum.GDN_ATTN
    )
    groups = [
        KVCacheGroup.from_layers({"attention": FullAttentionManager.layer_config(attention)}),
        KVCacheGroup.from_layers({"gdn": MambaManager.layer_config(gdn)}),
    ]
    if not attention_first:
        groups.reverse()
    config = KVCacheConfig(num_blocks=9, kv_cache_tensors=[], kv_cache_groups=groups)
    manager = PackedKVCacheManager(
        config, max_model_len=8, scheduler_block_size=8, hash_block_size=4, enable_caching=False
    )

    def request(name, precision, num_tokens):
        return Request(
            request_id=name,
            prompt_token_ids=[1] * num_tokens,
            sampling_params=SamplingParams(max_tokens=4, extra_args={"kv_cache_precision": precision}),
            pooling_params=None,
        )

    auto = request("auto", "auto", 8)
    high = request("high", "bf16", 8)
    new = request("new", "bf16", 4)
    assert manager.allocate_slots(auto, 8) is not None
    assert manager.allocate_slots(high, 8) is not None
    assert manager.arena.used_units == 8
    assert manager.block_pool.get_num_free_blocks() == 2
    assert manager.allocate_slots(new, 4, full_sequence_must_fit=full_sequence_must_fit) is None

    initial = manager.arena.take_updates()
    attention_id = 0 if attention_first else 1
    assignments = manager.get_block_ids("auto")
    released = {initial.pages[page][1] for page in assignments[attention_id]}
    auto.num_computed_tokens = 8
    manager.downshift(auto)
    assert manager.arena.free_pages("bf16") == 1
    assert manager.allocate_slots(new, 4, full_sequence_must_fit=full_sequence_must_fit) is not None
    updates = manager.arena.take_updates()
    (new_page,) = manager.get_block_ids("new")[attention_id]
    assert set(updates.pages[new_page]) == released
    assert manager.get_block_ids("auto")[1 - attention_id] == assignments[1 - attention_id]
    for req in (auto, high, new):
        manager.free(req)
    assert manager.block_pool.get_num_free_blocks() == 8
    assert manager.arena.used_units == 0
