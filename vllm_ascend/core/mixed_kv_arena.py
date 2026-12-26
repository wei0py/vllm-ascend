# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Allocation of one or two equally sized storage units per logical page."""

from dataclasses import dataclass

from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec


def use_packed_kv(vllm_config) -> bool:
    config = (vllm_config.additional_config or {}).get("mixed_kv_cache_config", {})
    return config.get("enabled") is True and config.get("packed_pages") is True


def supports_mixed_kv_attention(spec) -> bool:
    return (
        type(spec) in (AttentionSpec, FullAttentionSpec)
        and spec.tokens_per_state == 1
        and spec.head_size_v == spec.head_size
        and 4 <= spec.head_size <= 256
        and spec.head_size % 4 == 0
        and not getattr(spec, "non_causal", False)
        and getattr(spec, "sliding_window", None) is None
        and getattr(spec, "attention_chunk_size", None) is None
    )


def packed_attention_group_id(groups) -> int:
    attention_groups = [i for i, group in enumerate(groups) if group.manager_cls is FullAttentionManager]
    if len(attention_groups) != 1:
        raise ValueError("Packed KV requires one standard full-attention cache group.")
    (attention_id,) = attention_groups
    for group_id, group in enumerate(groups):
        if group_id == attention_id:
            if not group.kv_cache_specs or any(
                not supports_mixed_kv_attention(spec) for spec in group.kv_cache_specs.values()
            ):
                raise ValueError("Packed KV requires causal full attention with equal K/V head widths aligned to four.")
        elif group.manager_cls is not MambaManager or any(
            not isinstance(spec, MambaSpec) or spec.mamba_type is not MambaAttentionBackendEnum.GDN_ATTN
            for spec in group.kv_cache_specs.values()
        ):
            raise ValueError("Packed KV supports only native GDN groups alongside full attention.")
    return attention_id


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
