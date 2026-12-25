# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Allocation of one or two equally sized storage units per logical page."""

from dataclasses import dataclass


def use_packed_kv(vllm_config) -> bool:
    config = (vllm_config.additional_config or {}).get("mixed_kv_cache_config", {})
    return config.get("enabled") is True and config.get("packed_pages") is True


def packed_page_bytes(spec) -> int:
    return 2 * spec.block_size * spec.num_kv_heads * (spec.head_size + 4)


@dataclass(slots=True)
class ArenaUpdates:
    pages: dict[int, tuple[int, int]]
    downshifts: list[tuple[int, int, int]]


class MixedKVArena:
    def __init__(self, num_units: int) -> None:
        if num_units < 2:
            raise ValueError("The packed KV arena needs at least two storage units.")
        self.num_units = num_units
        self._free_units = list(reversed(range(num_units)))
        self._pages: dict[int, tuple[int, int]] = {}
        self._updates: dict[int, tuple[int, int]] = {}
        self._downshifts: dict[int, tuple[int, int, int]] = {}

    @property
    def used_pages(self) -> int:
        return len(self._pages)

    @property
    def used_units(self) -> int:
        return self.num_units - len(self._free_units)

    def free_pages(self, precision: str) -> int:
        return len(self._free_units) // (2 if precision == "bf16" else 1)

    def allocate(self, block_ids: list[int], precision: str) -> None:
        if len(block_ids) > self.free_pages(precision):
            raise RuntimeError("Packed KV allocation exceeds its admitted capacity.")
        if len(set(block_ids)) != len(block_ids) or any(
            block_id <= 0 or block_id in self._pages for block_id in block_ids
        ):
            raise RuntimeError("Packed KV allocation needs distinct unallocated logical blocks.")
        for block_id in block_ids:
            base = self._free_units.pop()
            extra = self._free_units.pop() if precision == "bf16" else -1
            self._pages[block_id] = self._updates[block_id] = (base, extra)

    def free(self, block_ids: list[int]) -> None:
        for block_id in block_ids:
            base, extra = self._pages.pop(block_id)
            self._updates.pop(block_id, None)
            self._downshifts.pop(block_id, None)
            self._free_units.append(base)
            if extra >= 0:
                self._free_units.append(extra)

    def downshift(self, block_ids: list[int], resident_tokens: int, block_size: int) -> None:
        for offset, block_id in enumerate(block_ids):
            base, extra = self._pages[block_id]
            if extra < 0:
                continue
            valid = min(block_size, resident_tokens - offset * block_size)
            if valid > 0:
                self._downshifts[block_id] = (base, extra, valid)
            self._pages[block_id] = self._updates[block_id] = (base, -1)
            self._free_units.append(extra)

    def take_updates(self) -> ArenaUpdates:
        updates = ArenaUpdates(self._updates, list(self._downshifts.values()))
        self._updates = {}
        self._downshifts.clear()
        return updates
