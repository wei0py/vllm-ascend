# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""On-demand shared physical page pool for D1 MixKV page mapping.

The pool follows the unit geometry of :class:`MixedKVArena` (one BF16 kernel
page uses two units, one INT8 kernel page uses one unit) but maps logical
manager blocks to physical kernel-page units lazily.

A logical manager block may contain several 128-token operator pages (five for
a 640-token hybrid page).  Physical units are allocated only for subpages that
have received tokens, and a sealed block's temporary BF16 prefill pages are
returned to the same pool only after:

* the whole manager block is sealed,
* the owning request has finished its chunked prefill (history no longer read),
* every device access to the block has completed, and
* no sibling subpage still references the units being reclaimed.

Native INT8 requests can reserve free units for a possible INT8 -> BF16
fallback conversion before their first write.  If the reservation cannot be
made, the caller must choose the legacy BF16 layout up front.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from typing import Any, Hashable

from vllm_ascend.core.mixed_kv_arena import units_for_precision

MANAGER_BLOCK_SIZE = 640
KERNEL_BLOCK_SIZE = 128
SUBPAGES_PER_MANAGER_BLOCK = MANAGER_BLOCK_SIZE // KERNEL_BLOCK_SIZE
POOL_PRECISIONS = ("bf16", "int8")


class PagePoolError(RuntimeError):
    """Base error for shared MixKV page-pool state violations."""


class PoolExhausted(PagePoolError):
    """The shared page pool cannot satisfy an allocation or reservation."""


class PagePoolStateError(PagePoolError):
    """A block or request is not in a state that permits the operation."""


@dataclass(slots=True)
class Subpage:
    """Physical mapping and valid token count for one kernel subpage."""

    units: tuple[int, ...] = ()
    valid_len: int = 0


@dataclass(slots=True)
class BlockEntry:
    """Per-logical-block mapping metadata owned by the D1 shared page pool."""

    block_id: int
    owner: str | None = None
    format: str = "bf16"
    scale_ref: Hashable | None = None
    subpages: list[Subpage] = field(default_factory=list)
    temp_format: str | None = None
    temp_subpages: list[Subpage] | None = None
    valid_len: int = 0
    sealed: bool = False
    reclaimable: list[int] = field(default_factory=list)
    inflight: int = 0


@dataclass(slots=True)
class PagePoolUpdates:
    """Metadata delta for updating logical block addresses in a worker."""

    pages: dict[int, tuple[tuple[int, ...], ...]]
    formats: dict[int, str]
    valid_lengths: dict[int, int]
    scale_refs: dict[int, Hashable | None]
    released: tuple[int, ...]


class SharedKVPagePool:
    """Fixed-capacity physical pool shared by BF16 and INT8 KV pages."""

    def __init__(
        self,
        capacity_units: int,
        *,
        manager_block_size: int = MANAGER_BLOCK_SIZE,
        kernel_block_size: int = KERNEL_BLOCK_SIZE,
        bf16_units: int = 2,
    ) -> None:
        if capacity_units <= 0:
            raise ValueError("The shared KV page pool needs a positive capacity.")
        if kernel_block_size <= 0 or manager_block_size % kernel_block_size:
            raise ValueError("Manager block size must be a positive multiple of the kernel block size.")
        if bf16_units < 2 or bf16_units % 2:
            raise ValueError("BF16 pages need an even number of units so INT8 uses half as many.")
        self.capacity_units = capacity_units
        self.manager_block_size = manager_block_size
        self.kernel_block_size = kernel_block_size
        self.subpages_per_block = manager_block_size // kernel_block_size
        self.bf16_units = bf16_units
        self.int8_units = units_for_precision("int8", bf16_units)
        self._free_units: list[int] = list(reversed(range(capacity_units)))
        self._blocks: dict[int, BlockEntry] = {}
        self._reservations: dict[str, int] = {}
        self._open_prefill: set[str] = set()
        self._dirty: set[int] = set()
        self._released: list[int] = []

    # ------------------------------------------------------------------
    # Accounting
    # ------------------------------------------------------------------
    @property
    def used_units(self) -> int:
        return self.capacity_units - len(self._free_units)

    @property
    def free_units(self) -> int:
        return len(self._free_units)

    @property
    def reserved_units(self) -> int:
        return sum(self._reservations.values())

    @property
    def available_units(self) -> int:
        return len(self._free_units) - self.reserved_units

    @property
    def reclaimable_units(self) -> int:
        return sum(len(block.reclaimable) for block in self._blocks.values())

    @property
    def resident_tokens(self) -> int:
        return sum(block.valid_len for block in self._blocks.values())

    def reserved_for(self, request_id: str) -> int:
        return self._reservations.get(request_id, 0)

    def _units_per_subpage(self, precision: str) -> int:
        if precision not in POOL_PRECISIONS:
            raise ValueError(f"D1 shared page pool stores BF16 and INT8 pages, not {precision!r}.")
        return self.int8_units if precision == "int8" else units_for_precision(precision, self.bf16_units)

    def _active_subpages(self, valid_len: int) -> int:
        if valid_len < 0 or valid_len > self.manager_block_size:
            raise ValueError(f"valid_len {valid_len} is outside one manager block.")
        return ceil(valid_len / self.kernel_block_size) if valid_len else 0

    # ------------------------------------------------------------------
    # Reservations and low-level unit movement
    # ------------------------------------------------------------------
    def try_reserve_units(self, request_id: str, units: int) -> bool:
        """Reserve fallback-conversion space without moving physical pages."""
        if units < 0:
            raise ValueError("Reservation size cannot be negative.")
        if self.available_units < units:
            return False
        if units:
            self._reservations[request_id] = self._reservations.get(request_id, 0) + units
        return True

    def reserve_units(self, request_id: str, units: int) -> None:
        if not self.try_reserve_units(request_id, units):
            raise PoolExhausted(
                f"Cannot reserve {units} fallback units for request {request_id!r}; "
                f"only {self.available_units} units are unreserved."
            )

    def release_reservation(self, request_id: str, units: int | None = None) -> int:
        reserved = self._reservations.get(request_id, 0)
        if units is None:
            released = reserved
            self._reservations.pop(request_id, None)
            return released
        if units < 0 or units > reserved:
            raise PagePoolStateError("Cannot release more reserved units than the request owns.")
        remaining = reserved - units
        if remaining:
            self._reservations[request_id] = remaining
        else:
            self._reservations.pop(request_id, None)
        return units

    def _check_take(self, count: int, request_id: str | None = None) -> tuple[int, int]:
        if count < 0:
            raise ValueError("Unit count cannot be negative.")
        own = self._reservations.get(request_id, 0) if request_id is not None else 0
        other = self.reserved_units - own
        if count > self.free_units - other:
            raise PoolExhausted(
                f"Shared page pool needs {count} units but only {max(0, self.free_units - other)} are available."
            )
        consume = min(count, own) if request_id is not None else 0
        return own - consume, consume

    def _take_units(self, count: int, request_id: str | None = None) -> list[int]:
        _, consume = self._check_take(count, request_id)
        if consume:
            self.release_reservation(request_id, consume)  # type: ignore[arg-type]
        return [self._free_units.pop() for _ in range(count)]

    def _return_units(self, units: list[int]) -> None:
        if len(set(units)) != len(units):
            raise PagePoolStateError("A physical unit cannot be freed twice in one operation.")
        for unit in units:
            if unit < 0 or unit >= self.capacity_units:
                raise PagePoolStateError(f"Physical unit {unit} is outside the pool.")
        self._free_units.extend(units)

    # ------------------------------------------------------------------
    # Block allocation and chunked-prefill lifecycle
    # ------------------------------------------------------------------
    def allocate_block(
        self,
        block_id: int,
        *,
        format: str = "bf16",
        owner: str | None = None,
        scale_ref: Hashable | None = None,
        valid_len: int = 0,
        temp_bf16: bool = False,
    ) -> None:
        """Create a logical block; physical units are mapped on demand by writes."""
        if format not in POOL_PRECISIONS:
            raise ValueError(f"Unsupported page format {format!r}.")
        if block_id <= 0 or block_id in self._blocks:
            raise PagePoolStateError("D1 allocation needs a distinct positive logical block id.")
        if temp_bf16 and format != "int8":
            raise ValueError("Temporary BF16 prefill pages are only needed beside native INT8 pages.")
        if temp_bf16 and owner is None:
            raise ValueError("Temporary BF16 prefill pages must identify their owning request.")
        if format == "int8" and scale_ref is None:
            raise ValueError("INT8 pages must reference their calibration scales.")
        entry = BlockEntry(
            block_id=block_id,
            owner=owner,
            format=format,
            scale_ref=scale_ref,
            subpages=[Subpage() for _ in range(self.subpages_per_block)],
            temp_format="bf16" if temp_bf16 else None,
            temp_subpages=[Subpage() for _ in range(self.subpages_per_block)] if temp_bf16 else None,
        )
        self._blocks[block_id] = entry
        opened_prefill = False
        if temp_bf16:
            assert owner is not None
            opened_prefill = owner not in self._open_prefill
            self._open_prefill.add(owner)
        if valid_len:
            try:
                self.write_block(block_id, valid_len)
            except Exception:
                self._blocks.pop(block_id, None)
                if temp_bf16 and opened_prefill:
                    self._open_prefill.discard(owner)  # type: ignore[arg-type]
                raise

    def write_block(self, block_id: int, valid_len: int) -> None:
        """Grow the valid length of a chunked-prefill block and map needed subpages."""
        entry = self._blocks.get(block_id)
        if entry is None:
            raise PagePoolStateError(f"Unknown logical block {block_id}.")
        if entry.sealed:
            raise PagePoolStateError(f"Sealed logical block {block_id} cannot accept more tokens.")
        if valid_len < entry.valid_len:
            raise PagePoolStateError("Chunked prefill cannot shrink a logical block.")
        if valid_len > self.manager_block_size:
            raise ValueError("A manager block cannot hold more than manager_block_size tokens.")

        old_auth_active = self._active_subpages(entry.valid_len)
        new_auth_active = self._active_subpages(valid_len)
        new_temp_active = 0
        old_temp_active = 0
        if entry.temp_subpages is not None:
            old_temp_active = self._active_subpages(entry.valid_len)
            new_temp_active = new_auth_active
        auth_units = self._units_per_subpage(entry.format)
        temp_units = self._units_per_subpage("bf16") if entry.temp_subpages is not None else 0
        need = (new_auth_active - old_auth_active) * auth_units
        need += (new_temp_active - old_temp_active) * temp_units
        self._check_take(need, None)
        new_auth_units = self._take_units(need, None)

        cursor = 0
        for index in range(old_auth_active, new_auth_active):
            units = tuple(new_auth_units[cursor : cursor + auth_units])
            cursor += auth_units
            entry.subpages[index] = Subpage(units=units)
        if entry.temp_subpages is not None:
            for index in range(old_temp_active, new_temp_active):
                units = tuple(new_auth_units[cursor : cursor + temp_units])
                cursor += temp_units
                entry.temp_subpages[index] = Subpage(units=units)
        assert cursor == len(new_auth_units)

        entry.valid_len = valid_len
        active = self._active_subpages(valid_len)
        for index in range(active):
            start = index * self.kernel_block_size
            length = min(self.kernel_block_size, valid_len - start)
            entry.subpages[index].valid_len = length
            if entry.temp_subpages is not None:
                entry.temp_subpages[index].valid_len = length
        if valid_len == self.manager_block_size:
            entry.sealed = True
        self._dirty.add(block_id)

    def seal_block(self, block_id: int, valid_len: int | None = None) -> None:
        """Seal a manager block so no more subpages may be written."""
        entry = self._blocks.get(block_id)
        if entry is None:
            raise PagePoolStateError(f"Unknown logical block {block_id}.")
        if valid_len is not None:
            if valid_len < entry.valid_len:
                raise PagePoolStateError("Cannot seal with fewer tokens than already written.")
            if valid_len > entry.valid_len:
                self.write_block(block_id, valid_len)
        entry.sealed = True
        self._dirty.add(block_id)

    def finish_prefill(self, request_id: str) -> None:
        """Mark the request's last prefill chunk complete so temp history may drain."""
        self._open_prefill.discard(request_id)

    def release_temp(self, block_id: int, *, require_synced: bool = True) -> int:
        """Return temporary BF16 prefill pages after the request and device release them."""
        entry = self._blocks.get(block_id)
        if entry is None:
            raise PagePoolStateError(f"Unknown logical block {block_id}.")
        if entry.temp_subpages is None:
            return 0
        if not entry.sealed:
            raise PagePoolStateError("Temporary BF16 prefill pages stay resident until the manager block is sealed.")
        if entry.owner is not None and entry.owner in self._open_prefill:
            raise PagePoolStateError(
                "Temporary BF16 history is still needed by a later chunked-prefill chunk."
            )
        if require_synced and entry.inflight:
            raise PagePoolStateError("Temporary BF16 pages cannot be reclaimed before device accesses finish.")
        released = [unit for page in entry.temp_subpages for unit in page.units]
        self._return_units(released)
        entry.temp_subpages = None
        entry.temp_format = None
        self._dirty.add(block_id)
        return len(released)

    def begin_access(self, block_id: int, count: int = 1) -> None:
        entry = self._require_block(block_id)
        if count <= 0:
            raise ValueError("Device access count must be positive.")
        entry.inflight += count

    def end_access(self, block_id: int, count: int = 1) -> None:
        entry = self._require_block(block_id)
        if count <= 0 or count > entry.inflight:
            raise PagePoolStateError("Device access count does not match an active access.")
        entry.inflight -= count

    # ------------------------------------------------------------------
    # Format conversion, fallback reservation and reclamation
    # ------------------------------------------------------------------
    def convert_format(
        self,
        block_id: int,
        target_format: str,
        *,
        scale_ref: Hashable | None = None,
        reuse_units: bool = True,
    ) -> int:
        """Convert one sealed manager block and return newly mapped unit count.

        Converted pages do not free the superseded BF16 units until
        :meth:`release_reclaim` confirms all device accesses completed.  An
        INT8 -> BF16 fallback consumes the owning request's reservation first.
        """
        entry = self._require_block(block_id)
        if target_format not in POOL_PRECISIONS:
            raise ValueError(f"Unsupported target format {target_format!r}.")
        if target_format == entry.format:
            raise PagePoolStateError(f"Block {block_id} already uses {target_format}.")
        if not entry.sealed:
            raise PagePoolStateError("D1 converts only sealed manager blocks.")
        if entry.inflight:
            raise PagePoolStateError("Wait for device reads and writes to finish before changing a block format.")
        if target_format == "int8" and scale_ref is None:
            raise ValueError("Converting to INT8 requires a scale reference.")

        active = self._active_subpages(entry.valid_len)
        source_units_per = self._units_per_subpage(entry.format)
        target_units_per = self._units_per_subpage(target_format)
        reclaimed: list[int] = []
        new_subpages = [Subpage() for _ in range(self.subpages_per_block)]
        # Compute the extra units required either for a fresh mapping or for
        # growing INT8 (one unit) into BF16 (two units).
        extra_needed = 0
        for index in range(active):
            old = entry.subpages[index]
            if len(old.units) != source_units_per:
                raise PagePoolStateError("Logical subpage mapping does not match its recorded format.")
            if target_units_per == source_units_per:
                extra_needed += 0 if reuse_units else target_units_per
            elif target_units_per < source_units_per:
                extra_needed += 0 if reuse_units else target_units_per
            else:
                extra_needed += target_units_per - len(old.units) if reuse_units else target_units_per

        owner_for_reservation = entry.owner if entry.format == "int8" and target_format == "bf16" else None
        self._check_take(extra_needed, owner_for_reservation)
        extra_units = self._take_units(extra_needed, owner_for_reservation) if extra_needed else []
        cursor = 0
        for index in range(active):
            old = entry.subpages[index]
            length = old.valid_len or min(
                self.kernel_block_size,
                max(0, entry.valid_len - index * self.kernel_block_size),
            )
            if target_units_per == source_units_per:
                if reuse_units:
                    mapped = old.units
                else:
                    mapped = tuple(extra_units[cursor : cursor + target_units_per])
                    cursor += target_units_per
                    reclaimed.extend(old.units)
            elif target_units_per < source_units_per:
                if reuse_units:
                    mapped = old.units[:target_units_per]
                    reclaimed.extend(old.units[target_units_per:])
                else:
                    mapped = tuple(extra_units[cursor : cursor + target_units_per])
                    cursor += target_units_per
                    reclaimed.extend(old.units)
            else:
                if reuse_units:
                    added = tuple(extra_units[cursor : cursor + (target_units_per - len(old.units))])
                    cursor += target_units_per - len(old.units)
                    mapped = (*old.units, *added)
                else:
                    mapped = tuple(extra_units[cursor : cursor + target_units_per])
                    cursor += target_units_per
                    reclaimed.extend(old.units)
            new_subpages[index] = Subpage(units=tuple(mapped), valid_len=length)
        assert cursor == len(extra_units)
        entry.subpages = new_subpages
        entry.format = target_format
        entry.scale_ref = scale_ref
        entry.reclaimable.extend(reclaimed)
        self._dirty.add(block_id)
        return len(extra_units)

    def release_reclaim(self, block_id: int, *, require_synced: bool = True) -> int:
        """Return superseded BF16 units after conversion and device synchronization."""
        entry = self._require_block(block_id)
        if not entry.reclaimable:
            return 0
        if not entry.sealed:
            raise PagePoolStateError("A live manager block cannot return conversion units.")
        if require_synced and entry.inflight:
            raise PagePoolStateError("Converted BF16 pages cannot be reclaimed before device accesses finish.")
        active_referenced = {unit for page in entry.subpages for unit in page.units}
        if entry.temp_subpages is not None:
            active_referenced.update(unit for page in entry.temp_subpages for unit in page.units)
        if set(entry.reclaimable) & active_referenced:
            raise PagePoolStateError(
                "Refusing to reclaim units still referenced by another subpage of the same manager block."
            )
        released = list(entry.reclaimable)
        self._return_units(released)
        entry.reclaimable.clear()
        self._dirty.add(block_id)
        return len(released)

    # ------------------------------------------------------------------
    # Legacy fallback planning and block/request teardown
    # ------------------------------------------------------------------
    def fallback_units(self, block_id_or_tokens: int, *, is_tokens: bool = False) -> int:
        """Units needed to grow INT8 pages into two-unit BF16 pages on fallback."""
        if is_tokens:
            active = self._active_subpages(block_id_or_tokens)
        else:
            active = self._active_subpages(self._require_block(block_id_or_tokens).valid_len)
        return active * (self.bf16_units - self.int8_units)

    def try_reserve_fallback(self, request_id: str, max_tokens: int) -> bool:
        """Reserve the worst-case INT8 -> BF16 growth before a request's first write."""
        return self.try_reserve_units(request_id, self.fallback_units(max_tokens, is_tokens=True))

    def free_block(self, block_id: int, *, require_synced: bool = True) -> int:
        entry = self._blocks.get(block_id)
        if entry is None:
            raise PagePoolStateError(f"Unknown logical block {block_id}.")
        if require_synced and entry.inflight:
            raise PagePoolStateError("Cannot free KV pages while device accesses are pending.")
        units = [unit for page in entry.subpages for unit in page.units]
        if entry.temp_subpages is not None:
            units.extend(unit for page in entry.temp_subpages for unit in page.units)
        units.extend(entry.reclaimable)
        self._return_units(units)
        self._blocks.pop(block_id)
        self._dirty.discard(block_id)
        self._released.append(block_id)
        return len(units)

    def finish_request(self, request_id: str, *, require_synced: bool = True) -> int:
        blocks = sorted(block_id for block_id, entry in self._blocks.items() if entry.owner == request_id)
        released = 0
        for block_id in blocks:
            released += self.free_block(block_id, require_synced=require_synced)
        self._open_prefill.discard(request_id)
        self.release_reservation(request_id)
        return released

    # ------------------------------------------------------------------
    # Logical address and native INT8 layout contract
    # ------------------------------------------------------------------
    def _require_block(self, block_id: int) -> BlockEntry:
        entry = self._blocks.get(block_id)
        if entry is None:
            raise PagePoolStateError(f"Unknown logical block {block_id}.")
        return entry

    def logical_addresses(self, block_id: int) -> tuple[tuple[int, ...], ...]:
        """Current per-subpage unit tuples, padded with ``(-1,)`` for unmapped pages."""
        entry = self._require_block(block_id)
        return tuple(
            page.units if page.units else (-1,) for page in entry.subpages
        )

    def int8_page_ids(self, block_id: int) -> tuple[int, ...]:
        """Physical INT8 ND kernel-page ids for direct FIA block tables."""
        entry = self._require_block(block_id)
        if entry.format != "int8":
            raise PagePoolStateError(f"Block {block_id} is not resident in INT8.")
        active = self._active_subpages(entry.valid_len)
        ids: list[int] = []
        for index in range(active):
            units = entry.subpages[index].units
            if len(units) != 1:
                raise PagePoolStateError(
                    "Native INT8 FIA needs one contiguous ND unit per 128-token kernel page, not a packed plane."
                )
            ids.append(units[0])
        return tuple(ids)

    def verify_int8_contract(self, block_id: int, expected_scale_ref: Hashable | None = None) -> bool:
        entry = self._require_block(block_id)
        if entry.format != "int8" or entry.scale_ref is None:
            return False
        if expected_scale_ref is not None and entry.scale_ref != expected_scale_ref:
            return False
        if entry.temp_subpages is not None and any(page.units for page in entry.temp_subpages):
            return False
        ids = self.int8_page_ids(block_id)
        return len(set(ids)) == len(ids)

    def inspect_block(self, block_id: int) -> BlockEntry:
        return self._require_block(block_id)

    def take_updates(self) -> PagePoolUpdates:
        pages = {block_id: self.logical_addresses(block_id) for block_id in self._blocks}
        updates = PagePoolUpdates(
            pages,
            {block_id: entry.format for block_id, entry in self._blocks.items()},
            {block_id: entry.valid_len for block_id, entry in self._blocks.items()},
            {block_id: entry.scale_ref for block_id, entry in self._blocks.items()},
            tuple(self._released),
        )
        self._dirty.clear()
        self._released.clear()
        return updates


@dataclass(slots=True)
class SharedCacheViews:
    """Views of one attention layer over the shared BF16/INT8 backing buffer."""

    k_int8: Any
    v_int8: Any
    k_bf16: Any
    v_bf16: Any
    capacity_units: int
    subpages: int
    kernel_block_size: int = KERNEL_BLOCK_SIZE


# ---------------------------------------------------------------------------
# Live scheduler allocator used by the D1 engine path
# ---------------------------------------------------------------------------


def use_shared_page_pool(vllm_config) -> bool:
    config = (getattr(vllm_config, "additional_config", None) or {}).get("mixed_kv_cache_config", {})
    return config.get("enabled") is True and config.get("shared_page_pool") is True


def shared_subpages_per_manager_block(block_size: int, kernel_block_size: int = KERNEL_BLOCK_SIZE) -> int:
    if block_size <= 0 or kernel_block_size <= 0 or block_size % kernel_block_size:
        raise ValueError("Shared KV page pool needs a manager block size divisible by the kernel block size.")
    return block_size // kernel_block_size


def shared_int8_manager_bytes(spec) -> int:
    """Bytes of one INT8 manager block (half of its BF16 page payload)."""
    return spec.page_size_bytes // 2


def shared_manager_block_bytes(spec) -> int:
    """Bytes of one BF16 manager block shared by both formats in D1."""
    return spec.page_size_bytes


@dataclass(slots=True)
class LiveBlock:
    """Physical mapping for one logical manager block in the live D1 pool."""

    block_id: int
    owner: str
    format: str
    int8_units: tuple[int, ...] = ()
    bf16_pages: tuple[int, ...] = ()
    temp_bf16_pages: tuple[int, ...] = ()


class SharedLivePagePool:
    """Pair-granular physical pool for the D1 scheduler path.

    A physical pair owns two contiguous storage subunits: an even subunit for
    an INT8 ND kernel page and the odd partner reserved for an in-place
    INT8 -> BF16 fallback.  A BF16 kernel page uses the same aligned pair.
    The pair therefore maps directly to the BF16 page view and to the even
    subunit of the INT8 ND page view of the shared backing buffer.
    """

    def __init__(
        self,
        capacity_units: int,
        subpages: int = SUBPAGES_PER_MANAGER_BLOCK,
        kernel_block_size: int = KERNEL_BLOCK_SIZE,
    ) -> None:
        if capacity_units <= 0 or subpages <= 0:
            raise ValueError("The live shared KV pool needs a positive capacity and subpage count.")
        self.capacity_units = capacity_units
        self.capacity_pairs = capacity_units // 2
        if self.capacity_pairs < subpages:
            raise ValueError("The live shared KV pool is smaller than one manager page.")
        self.subpages = subpages
        self.kernel_block_size = kernel_block_size
        self._free_pairs: list[int] = list(reversed(range(self.capacity_pairs)))
        self._blocks: dict[int, LiveBlock] = {}
        self._dirty: dict[int, tuple[int, ...]] = {}
        self.release_events: list[dict] = []

    @property
    def free_pairs(self) -> int:
        return len(self._free_pairs)

    @property
    def used_pairs(self) -> int:
        return self.capacity_pairs - len(self._free_pairs)

    @property
    def used_units(self) -> int:
        return self.used_pairs * 2

    @property
    def reclaimable_units(self) -> int:
        # The odd partner of each native INT8 pair is held for fallback and is
        # not returned to the free list until the block is freed.
        return sum(
            len(block.int8_units) for block in self._blocks.values() if block.format == "int8"
        )

    def pairs_needed(self, format: str, blocks: int = 1, prefill_temp: bool = False) -> int:
        return blocks * self.subpages * (2 if format == "int8" and prefill_temp else 1)

    def allocate_block(
        self,
        block_id: int,
        *,
        owner: str,
        format: str,
        prefill_temp: bool = False,
    ) -> LiveBlock:
        if format not in ("bf16", "int8"):
            raise ValueError(f"Unsupported D1 live page format {format!r}.")
        if block_id <= 0 or block_id in self._blocks:
            raise PagePoolStateError("Live D1 allocation needs a distinct positive logical block id.")
        if prefill_temp and format != "int8":
            raise ValueError("Temporary BF16 prefill pages are only needed beside native INT8 pages.")
        needed = self.pairs_needed(format, 1, prefill_temp)
        if needed > self.free_pairs:
            raise PoolExhausted(
                f"Live shared KV pool needs {needed} pairs but only {self.free_pairs} are free."
            )
        auth_pages = tuple(self._free_pairs.pop() for _ in range(self.subpages))
        if format == "int8":
            int8_units = tuple(2 * pair for pair in auth_pages)
            temp_pages: tuple[int, ...] = ()
            if prefill_temp:
                temp_pages = tuple(self._free_pairs.pop() for _ in range(self.subpages))
            block = LiveBlock(
                block_id=block_id,
                owner=owner,
                format="int8",
                int8_units=int8_units,
                bf16_pages=temp_pages,
                temp_bf16_pages=temp_pages,
            )
        else:
            block = LiveBlock(
                block_id=block_id,
                owner=owner,
                format="bf16",
                bf16_pages=auth_pages,
            )
        self._blocks[block_id] = block
        self._dirty[block_id] = self.block_update(block_id)
        return block

    def _page_update(self, block: LiveBlock) -> tuple[int, ...]:
        int8 = block.int8_units or (-1,) * self.subpages
        bf16 = block.bf16_pages or (-1,) * self.subpages
        # int8 is already length subpages when present; normalize defensively.
        if len(int8) != self.subpages:
            int8 = tuple(int8) + (-1,) * (self.subpages - len(int8))
        if len(bf16) != self.subpages:
            bf16 = tuple(bf16) + (-1,) * (self.subpages - len(bf16))
        return (*int8, *bf16)

    def block_update(self, block_id: int) -> tuple[int, ...]:
        return self._page_update(self._blocks[block_id])

    def release_prefill_temp(self, block_id: int) -> int:
        block = self._blocks.get(block_id)
        if block is None or not block.temp_bf16_pages:
            return 0
        released = block.temp_bf16_pages
        self._free_pairs.extend(released)
        block.temp_bf16_pages = ()
        block.bf16_pages = ()
        self._dirty[block_id] = self.block_update(block_id)
        self.release_events.append(
            {
                "event": "release_prefill_temp",
                "block_id": block_id,
                "owner": block.owner,
                "physical_pairs": list(released),
                "int8_units": list(block.int8_units),
            }
        )
        return len(released)

    def release_prefill_temp_for_owner(self, owner: str) -> int:
        released = 0
        for block_id in sorted(self._blocks):
            block = self._blocks[block_id]
            if block.owner == owner and block.temp_bf16_pages:
                released += self.release_prefill_temp(block_id)
        return released

    def free_block(self, block_id: int) -> int:
        block = self._blocks.pop(block_id, None)
        if block is None:
            return 0
        pairs = list(block.int8_units and [unit // 2 for unit in block.int8_units] or [])
        pairs.extend(block.bf16_pages)
        pairs.extend(block.temp_bf16_pages)
        # bf16_pages and temp_bf16_pages alias for native blocks; deduplicate.
        unique_pairs = list(dict.fromkeys(pairs))
        self._free_pairs.extend(unique_pairs)
        self._dirty[block_id] = (-1,) * (self.subpages * 2)
        self.release_events.append(
            {
                "event": "free_block",
                "block_id": block_id,
                "owner": block.owner,
                "format": block.format,
                "physical_pairs": unique_pairs,
                "int8_units": list(block.int8_units),
            }
        )
        return len(unique_pairs)

    def free_owner(self, owner: str) -> int:
        released = 0
        for block_id in sorted(block_id for block_id, block in self._blocks.items() if block.owner == owner):
            released += self.free_block(block_id)
        return released

    def block_format(self, block_id: int) -> str | None:
        block = self._blocks.get(block_id)
        return None if block is None else block.format

    def get_block(self, block_id: int) -> LiveBlock | None:
        return self._blocks.get(block_id)

    def take_updates(self) -> dict[int, tuple[int, ...]]:
        updates = self._dirty
        self._dirty = {}
        return updates
