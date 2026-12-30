# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm_ascend.core.mixed_kv_page_pool import (
    KERNEL_BLOCK_SIZE,
    MANAGER_BLOCK_SIZE,
    PagePoolStateError,
    PoolExhausted,
    SharedKVPagePool,
)


def make_pool(capacity=512):
    return SharedKVPagePool(capacity)


def test_on_demand_int8_mapping_matches_native_nd_contract():
    pool = make_pool(32)
    pool.allocate_block(1, format="int8", scale_ref="cal-v1")
    assert pool.used_units == 0
    assert pool.logical_addresses(1) == ((-1,),) * 5

    # Do not preallocate all pages: physical units appear only as tokens arrive.
    pool.write_block(1, 127)
    assert pool.used_units == 1
    subpage = pool.inspect_block(1).subpages[0]
    assert len(subpage.units) == 1
    assert subpage.valid_len == 127
    first_physical = pool.int8_page_ids(1)
    assert len(first_physical) == 1

    pool.write_block(1, 128)
    assert pool.used_units == 1
    assert pool.int8_page_ids(1) == first_physical

    pool.write_block(1, 129)
    assert pool.used_units == 2
    assert pool.inspect_block(1).subpages[0].valid_len == 128
    assert pool.inspect_block(1).subpages[1].valid_len == 1
    ids = pool.int8_page_ids(1)
    assert len(ids) == 2 and len(set(ids)) == 2 and ids[0] == first_physical[0]
    # Native INT8 FIA stores one direct ND unit per kernel page, not packed planes.
    assert all(len(page.units) == 1 for page in pool.inspect_block(1).subpages[:2])
    assert pool.verify_int8_contract(1, expected_scale_ref="cal-v1")
    assert not pool.verify_int8_contract(1, expected_scale_ref="other")

    updates = pool.take_updates()
    assert updates.formats[1] == "int8"
    assert updates.valid_lengths[1] == 129
    assert updates.scale_refs[1] == "cal-v1"
    assert updates.pages[1][0] == ids[:1] and updates.pages[1][1] == ids[1:]


def test_manager_640_and_kernel_128_boundaries():
    assert (MANAGER_BLOCK_SIZE, KERNEL_BLOCK_SIZE) == (640, 128)
    pool = make_pool(256)
    pool.allocate_block(1, format="int8", scale_ref="cal")
    for length, units in ((127, 1), (128, 1), (129, 2), (639, 5)):
        pool.write_block(1, length)
        assert pool.used_units == units
        assert sum(bool(page.units) for page in pool.inspect_block(1).subpages) == units
    pool.seal_block(1)
    assert pool.inspect_block(1).sealed
    assert pool.inspect_block(1).subpages[-1].valid_len == 127
    with pytest.raises(PagePoolStateError):
        pool.write_block(1, 640)

    # A 640-token manager block seals itself and a following block holds the 641st token.
    pool.allocate_block(2, format="int8", scale_ref="cal", valid_len=640)
    pool.allocate_block(3, format="int8", scale_ref="cal", valid_len=1)
    assert pool.inspect_block(2).sealed
    assert len(pool.int8_page_ids(2)) == 5
    assert len(pool.int8_page_ids(3)) == 1
    assert pool.used_units == 5 + 5 + 1
    with pytest.raises(ValueError):
        pool.write_block(3, 641)


def test_chunked_prefill_retains_history_until_last_chunk_and_sync():
    pool = make_pool(64)
    pool.allocate_block(1, format="int8", owner="req", scale_ref="cal", temp_bf16=True)
    pool.write_block(1, 640)
    # Sealed full block still owns its BF16 prefill history while req has another chunk.
    pool.allocate_block(2, format="int8", owner="req", scale_ref="cal", temp_bf16=True)
    pool.write_block(2, 300)
    assert pool.used_units == (5 * 1 + 5 * 2) + (3 * 1 + 3 * 2)
    assert pool.inspect_block(1).sealed
    with pytest.raises(PagePoolStateError, match="chunked-prefill"):
        pool.release_temp(1)

    pool.begin_access(1)
    pool.finish_prefill("req")
    with pytest.raises(PagePoolStateError, match="device accesses"):
        pool.release_temp(1)
    pool.end_access(1)

    released = pool.release_temp(1)
    assert released == 10
    assert pool.used_units == 24 - 10
    assert pool.inspect_block(1).temp_subpages is None
    assert pool.verify_int8_contract(1, expected_scale_ref="cal")

    # The partially filled final block is still open until sealed by the last chunk.
    with pytest.raises(PagePoolStateError, match="sealed"):
        pool.release_temp(2)
    pool.seal_block(2)
    pool.finish_prefill("req")  # idempotent
    assert pool.release_temp(2) == 6
    assert pool.used_units == 8
    assert pool.verify_int8_contract(2, expected_scale_ref="cal")

    # Returned units are immediately reusable by a new request.
    pool.allocate_block(3, format="int8", scale_ref="cal", valid_len=640)
    assert pool.used_units == 13
    assert pool.resident_tokens == 640 + 300 + 640


def test_bf16_to_int8_conversion_reclaims_only_after_sync():
    pool = make_pool(32)
    pool.allocate_block(1, format="bf16", valid_len=300)
    assert pool.used_units == 6
    old_units = [pool.inspect_block(1).subpages[i].units for i in range(3)]
    assert all(len(units) == 2 for units in old_units)

    pool.allocate_block(2, format="bf16", valid_len=100)
    with pytest.raises(PagePoolStateError, match="sealed"):
        pool.convert_format(2, "int8", scale_ref="cal-v2")
    pool.seal_block(2)
    with pytest.raises(ValueError, match="INT8"):
        pool.convert_format(2, "int8")

    pool.seal_block(1)
    pool.begin_access(1)
    with pytest.raises(PagePoolStateError, match="device reads"):
        pool.convert_format(1, "int8", scale_ref="cal-v2")
    pool.end_access(1)
    assert pool.convert_format(1, "int8", scale_ref="cal-v2", reuse_units=True) == 0
    assert pool.inspect_block(1).format == "int8"
    assert pool.used_units == 8  # 2 for block 2 + 6 held before reclaim
    assert pool.reclaimable_units == 3
    assert pool.int8_page_ids(1) == tuple(units[0] for units in old_units)
    assert pool.verify_int8_contract(1, expected_scale_ref="cal-v2")

    pool.begin_access(1)
    with pytest.raises(PagePoolStateError, match="device accesses"):
        pool.release_reclaim(1)
    pool.end_access(1)
    assert pool.release_reclaim(1) == 3
    assert pool.reclaimable_units == 0
    assert pool.used_units == 5
    assert pool.release_reclaim(1) == 0
    # Superseded BF16 units became available to another block.
    assert pool.free_units == 27
    pool.allocate_block(3, format="bf16", valid_len=128)
    assert pool.used_units == 7


def test_bf16_to_int8_fresh_mapping_holds_old_pair_until_reclaim():
    pool = make_pool(32)
    pool.allocate_block(1, format="bf16", valid_len=300)
    old_ids = {unit for page in pool.inspect_block(1).subpages[:3] for unit in page.units}
    pool.seal_block(1)
    assert pool.convert_format(1, "int8", scale_ref="cal", reuse_units=False) == 3
    new_ids = set(pool.int8_page_ids(1))
    assert new_ids.isdisjoint(old_ids)
    assert pool.used_units == 9
    assert pool.reclaimable_units == 6
    assert pool.release_reclaim(1) == 6
    assert pool.used_units == 3
    assert pool.used_units + pool.free_units == pool.capacity_units


def test_fallback_reservation_chooses_legacy_and_supports_conversion():
    # Reservation fails before the first write: the caller cannot pick native INT8.
    small = make_pool(2)
    assert not small.try_reserve_fallback("r", max_tokens=300)
    assert small.reserved_for("r") == 0
    # Legacy BF16 pages need no fallback reservation and are chosen instead.
    small.allocate_block(1, format="bf16", valid_len=128)
    assert small.used_units == 2
    with pytest.raises(PoolExhausted):
        small.allocate_block(2, format="int8", scale_ref="cal", valid_len=1)

    pool = make_pool(12)
    assert pool.try_reserve_fallback("r", max_tokens=300)
    assert pool.reserved_for("r") == 3
    pool.allocate_block(1, format="int8", owner="r", scale_ref="cal", valid_len=300)
    pool.seal_block(1)
    assert pool.used_units == 3
    assert pool.free_units == 9 and pool.reserved_units == 3
    # Another request can consume unreserved units but not the fallback reservation.
    pool.allocate_block(2, format="int8", owner="other", scale_ref="cal", valid_len=640)
    assert pool.used_units == 8 and pool.free_units == 4
    with pytest.raises(PoolExhausted):
        pool.allocate_block(3, format="int8", owner="other", scale_ref="cal", valid_len=640)
    assert pool.used_units == 8

    # INT8 -> BF16 needs one extra unit per active subpage, paid by the reservation.
    pool.begin_access(1)
    with pytest.raises(PagePoolStateError, match="device reads"):
        pool.convert_format(1, "bf16")
    pool.end_access(1)
    assert pool.convert_format(1, "bf16") == 3
    assert pool.reserved_for("r") == 0
    assert pool.inspect_block(1).format == "bf16"
    assert all(len(page.units) == 2 for page in pool.inspect_block(1).subpages[:3])
    assert pool.used_units == 8 + 3
    assert pool.free_units == 1

    # Finish releases both requests and lets a new block grow into the reclaimed space.
    released = pool.finish_request("r")
    assert released == 6
    assert pool.reserved_for("r") == 0
    released += pool.finish_request("other")
    assert released == 11
    assert pool.used_units == 0
    pool.allocate_block(4, format="bf16", valid_len=640)
    assert pool.used_units == 10


def test_under_reserved_fallback_fails_without_partial_mapping():
    pool = make_pool(5)
    assert pool.try_reserve_units("r", 2)
    pool.allocate_block(1, format="int8", owner="r", scale_ref="cal", valid_len=300)
    pool.seal_block(1)
    assert pool.used_units == 3
    before = pool.logical_addresses(1)
    with pytest.raises(PoolExhausted):
        pool.convert_format(1, "bf16")
    assert pool.inspect_block(1).format == "int8"
    assert pool.logical_addresses(1) == before
    assert pool.reserved_for("r") == 2
    assert pool.used_units == 3


def test_capacity_pressure_shared_pool_admits_more_resident_tokens():
    """CPU capacity model at fixed budget: fixed dual pages vs D1 shared pool."""
    # 4100 units is the BF16 payload budget for 16 requests x 16,384 tokens.
    capacity = 4100
    block_tokens = MANAGER_BLOCK_SIZE
    per_request_tokens = 16384
    full_blocks, tail = divmod(per_request_tokens, block_tokens)
    tail_subpages = (tail + KERNEL_BLOCK_SIZE - 1) // KERNEL_BLOCK_SIZE
    fixed_dual_per_request = full_blocks * 15 + tail_subpages * 3
    bf16_per_request = full_blocks * 10 + tail_subpages * 2
    d1_steady_per_request = full_blocks * 5 + tail_subpages
    d1_prefill_per_request = fixed_dual_per_request

    max_fixed_dual = capacity // fixed_dual_per_request
    max_bf16 = capacity // bf16_per_request
    max_d1_steady = capacity // d1_steady_per_request
    assert fixed_dual_per_request == 384
    assert bf16_per_request == 256
    assert d1_steady_per_request == 128
    assert (max_fixed_dual, max_bf16, max_d1_steady) == (10, 16, 32)
    assert max_fixed_dual * per_request_tokens == 163840
    assert max_bf16 * per_request_tokens == 262144
    assert max_d1_steady * per_request_tokens == 524288

    # Long-short interleaving at the fixed budget: 16 long requests cannot all
    # be resident under fixed dual pages, while D1 streams prefill and releases
    # temp BF16 pages before the next request, keeping steady decode at 128 units.
    pool = SharedKVPagePool(capacity)
    peak_used = 0
    for index in range(16):
        owner = f"long-{index}"
        for block_offset in range(full_blocks):
            block_id = index * 64 + block_offset + 1
            pool.allocate_block(
                block_id,
                format="int8",
                owner=owner,
                scale_ref="cal",
                valid_len=block_tokens,
                temp_bf16=True,
            )
        tail_block = index * 64 + full_blocks + 1
        pool.allocate_block(
            tail_block,
            format="int8",
            owner=owner,
            scale_ref="cal",
            valid_len=tail,
            temp_bf16=True,
        )
        pool.seal_block(tail_block)
        pool.finish_prefill(owner)
        peak_used = max(peak_used, pool.used_units)
        for block_offset in range(full_blocks):
            pool.release_temp(index * 64 + block_offset + 1)
        pool.release_temp(tail_block)
        assert pool.used_units == (index + 1) * d1_steady_per_request
    assert pool.used_units == 16 * d1_steady_per_request == 2048
    assert peak_used == 15 * d1_steady_per_request + d1_prefill_per_request == 2304
    assert peak_used <= capacity

    # Burst of short requests after long requests are decoding.
    for index in range(30):
        owner = f"short-{index}"
        block_id = 2000 + index
        pool.allocate_block(
            block_id, format="int8", owner=owner, scale_ref="cal", valid_len=256, temp_bf16=True
        )
        pool.seal_block(block_id)
        pool.finish_prefill(owner)
        pool.release_temp(block_id)
        peak_used = max(peak_used, pool.used_units)
    assert pool.used_units == 2048 + 30 * 2
    assert peak_used == 2304
    assert pool.used_units + pool.free_units == capacity

    # Reclaiming a completed long request returns all of its units for reuse.
    released = pool.finish_request("long-0")
    assert released == d1_steady_per_request
    assert pool.used_units == 2048 - d1_steady_per_request + 60
    assert pool.used_units + pool.free_units == capacity


def test_live_pool_releases_temp_pairs_and_reuses_them():
    from vllm_ascend.core.mixed_kv_page_pool import SharedLivePagePool

    pool = SharedLivePagePool(120, subpages=5)
    assert pool.capacity_units == 120 and pool.capacity_pairs == 60
    block1 = pool.allocate_block(1, owner="A", format="int8", prefill_temp=True)
    assert len(block1.int8_units) == 5
    assert all(unit % 2 == 0 for unit in block1.int8_units)
    assert len(block1.temp_bf16_pages) == 5
    assert len(block1.temp_bf16_pages) == len(set(block1.temp_bf16_pages))
    assert pool.used_pairs == 10
    update = pool.block_update(1)
    assert len(update) == 10
    assert all(unit >= 0 for unit in update)

    temp_pages = set(block1.temp_bf16_pages)
    released = pool.release_prefill_temp(1)
    assert released == 5
    assert pool.used_pairs == 5
    # Mapping update now clears BF16 temp pages while keeping even INT8 units.
    update = pool.block_update(1)
    assert update[5:] == (-1,) * 5 and update[:5] == block1.int8_units
    assert any(event["event"] == "release_prefill_temp" and event["block_id"] == 1 for event in pool.release_events)

    # The next native block reuses the released pairs for its INT8 storage.
    block2 = pool.allocate_block(2, owner="B", format="int8", prefill_temp=True)
    assert {unit // 2 for unit in block2.int8_units} == temp_pages
    assert set(block2.temp_bf16_pages) == {10, 11, 12, 13, 14}
    assert set(block2.int8_units) == {10, 12, 14, 16, 18}

    assert pool.free_block(1) == 5
    freed_pages = {unit // 2 for unit in block1.int8_units}
    bf16 = pool.allocate_block(3, owner="C", format="bf16")
    assert set(bf16.bf16_pages) <= freed_pages
    assert pool.free_owner("B") == 10
    assert pool.free_owner("C") == 5
    assert pool.used_pairs == 0 and pool.free_pairs == 60


def test_live_shared_page_mapping_and_views_alias_the_same_storage():
    import torch

    from vllm_ascend.attention.mixed_kv import (
        MixedKVStep,
        SharedPageStep,
        _shared_page_lookup,
        _shared_page_slots,
        _shared_page_table,
    )

    int8_map = torch.zeros((4, 5), dtype=torch.int32)
    bf16_map = torch.zeros((4, 5), dtype=torch.int32)
    # Logical manager block 1 -> five even INT8 units and five BF16 temp pages.
    int8_map[1] = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int32)
    bf16_map[1] = torch.tensor([5, 6, 7, 8, 9], dtype=torch.int32)
    shared = SharedPageStep(int8_map, bf16_map, 5, 128, 640)
    step = MixedKVStep(("r",), {"r": ("int8", False)}, shared_pages=shared)
    logical_kernel_pages = torch.tensor([5, 6, 7, 8, 9], dtype=torch.int32)  # manager 1, subpages 0..4
    assert _shared_page_lookup(step, logical_kernel_pages, "int8").tolist() == [0, 2, 4, 6, 8]
    assert _shared_page_lookup(step, logical_kernel_pages, "bf16").tolist() == [5, 6, 7, 8, 9]
    # After temp release, fallback BF16 pages derive from the even INT8 unit pair.
    bf16_map[1] = -1
    assert _shared_page_table(step, logical_kernel_pages, "bf16", bf16_fallback=True).tolist() == [0, 1, 2, 3, 4]
    slots = torch.tensor([640, 640 + 127, 640 + 128, 640 + 3], dtype=torch.int64)
    mapped_slots = _shared_page_slots(step, slots, "int8")
    assert mapped_slots.tolist() == [0 * 128, 0 * 128 + 127, 2 * 128, 0 * 128 + 3]
    assert _shared_page_slots(step, torch.tensor([-1], dtype=torch.int32), "int8").tolist() == [-1]

    # Verify the BF16 view of an aligned pair aliases the two even/odd INT8 units.
    from vllm_ascend.core.mixed_kv_page_pool import SharedCacheViews

    capacity_units = 10
    raw = torch.zeros((2, capacity_units, 7, 2, 4), dtype=torch.int8)
    k_bf16 = (
        raw[0].reshape(-1)
        .view(torch.bfloat16)
        .view(capacity_units // 2, 7, 2, 4)
    )
    k_int8 = raw[0].reshape(capacity_units, 7, 2 * 4)
    v_bf16 = raw[1].reshape(-1).view(torch.bfloat16).view(capacity_units // 2, 7, 2, 4)
    v_int8 = raw[1].reshape(capacity_units, 7, 2 * 4)
    views = SharedCacheViews(k_int8, v_int8, k_bf16, v_bf16, capacity_units, 2, 7)
    assert views.k_bf16.data_ptr() == views.k_int8.data_ptr()
    payload = torch.arange(7 * 2 * 4, dtype=torch.bfloat16).view(1, 7, 2, 4)
    k_bf16[1:2] = payload
    assert torch.equal(k_bf16[1:2], payload)
    flat = k_int8[2].reshape(-1).view(torch.bfloat16)
    flat2 = k_int8[3].reshape(-1).view(torch.bfloat16)
    assert torch.equal(torch.cat((flat, flat2)).view(7, 2, 4), payload[0])


def test_shared_page_manager_falls_back_to_legacy_when_native_reservation_fails():
    import torch
    from vllm import SamplingParams
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup
    from vllm.v1.request import Request

    from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
    from vllm_ascend.core.mixed_kv_scheduler import SharedPageKVCacheManager

    spec = FullAttentionSpec(block_size=640, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    group = KVCacheGroup.from_layers({"attn": FullAttentionManager.layer_config(spec)})
    # num_blocks=4 -> capacity_units=30 -> capacity_pairs=15.
    config = KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[group])
    manager = SharedPageKVCacheManager(
        config,
        max_model_len=1280,
        scheduler_block_size=640,
        hash_block_size=640,
        enable_caching=False,
    )

    def request(name, precision, tokens):
        params = SamplingParams(max_tokens=4, extra_args={"kv_cache_precision": precision})
        return Request(request_id=name, prompt_token_ids=[1] * tokens, sampling_params=params, pooling_params=None)

    long_native = request("long", "int8", 1280)
    # Native prefill of 2 blocks needs 2*5*2=20 pairs; only 15 exist, but
    # legacy BF16 needs 2*5=10 pairs, so the manager must choose legacy before
    # the first write instead of failing midway.
    assert manager.has_storage_for_request(long_native, 1280)
    assert manager.layout("long") == "legacy_int8"
    blocks = manager.allocate_slots(long_native, 1280)
    assert blocks is not None
    block_ids = blocks.get_block_ids()[manager.attention_group_id]
    assert len(block_ids) == 2
    assert all(manager.pool.get_block(block_id).format == "bf16" for block_id in block_ids)
    assert manager.pool.used_pairs == 10
    manager.free(long_native)
    assert manager.pool.used_pairs == 0

    short_native = request("short", "int8", 640)
    # One prefill block needs 10 pairs, so this one fits native with reservation.
    assert manager.has_storage_for_request(short_native, 640)
    assert manager.layout("short") == "native"
    manager.allocate_slots(short_native, 640)
    assert manager.pool.used_pairs == 10
    manager.mark_prefill_complete("short")
    manager.release_pending_prefills()
    assert manager.pool.used_pairs == 5
    update = manager.take_updates()
    assert update[2][5:] == (-1,) * 5  # second block is the released tail? all temp cleared
    manager.free(short_native)
    assert manager.pool.used_pairs == 0
