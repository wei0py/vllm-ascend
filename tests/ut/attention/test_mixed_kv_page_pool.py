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
