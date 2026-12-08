"""Spectrometer sample-card engine.

A :class:`SpectraCard` manages 16 slots of 4000 bytes each on top of a raw
:class:`~spectracard.card.Card` (24 pages x 4 KiB = 96 KiB total).

Durability model
----------------
* Every slot correction (``put``) is appended as a checksummed record to a
  fresh data page; old versions become obsolete and are physically erased only
  by :meth:`SpectraCard.compact`.
* The mutable engine state (sequence numbers, sealed snapshot, acknowledge
  cursor, generation) lives in two overwritable pages (22 and 23) as
  alternating checksummed snapshots, so a crash always leaves at least one
  intact snapshot.
* A torn write (a page holding only an arbitrary byte prefix) fails checksum
  validation on the next cold open and is reclaimed by the next ``compact``.
* Successful operations are synchronously durable; failed operations never
  change the committed business state.
"""

from __future__ import annotations

import os
import struct
import threading
import time
import zlib
from collections.abc import Callable, Iterable

from .card import Card, PAGE_COUNT, PAGE_SIZE, OVERWRITABLE_FIRST

SLOT_COUNT = 16
VALUE_SIZE = 4000
DATA_PAGE_COUNT = OVERWRITABLE_FIRST  # pages 0..21
META_PAGES = (22, 23)

_RECORD_MAGIC = b"SPREC"
_RECORD_VERSION = 1
# <magic 5s><version H><slot B><flags B><payload_len H><seq Q> = 19 bytes,
# followed by 9 reserved bytes, a CRC32, then padding to 32 bytes.
_RECORD_FIELDS = struct.Struct("<5sHBBHQ")
_RECORD_HEADER = 32
_RECORD_CRC_AT = 28
_RECORD_NCRC = 28

_META_MAGIC = b"SPSNP"
_META_VERSION = 1
_META_NCRC = 300
_META_CRC_AT = 300
_META_FIELDS = struct.Struct("<5sHIHHH")  # magic, version, gen, slot_count, ack_next, flags
_META_FLAG_SEALED = 1

_ERASED_PAGE = b"\xff" * PAGE_SIZE

# Page states for the data region.
FREE = "free"        # all 0xFF, available for a new record
DATA = "data"        # holds a valid record referenced by engine state
GARBAGE = "garbage"  # obsolete valid record or torn/invalid page; compact-only


def _check_slot(i: object) -> int:
    if not isinstance(i, int) or isinstance(i, bool):
        raise ValueError(f"slot index must be an integer, got {type(i).__name__}")
    if not 0 <= i < SLOT_COUNT:
        raise ValueError(f"slot index {i} out of range 0..{SLOT_COUNT - 1}")
    return i


def _check_value(b: object) -> bytes:
    if isinstance(b, str) or not isinstance(b, (bytes, bytearray, memoryview)):
        raise ValueError(f"slot value must be bytes-like, got {type(b).__name__}")
    if len(b) != VALUE_SIZE:
        raise ValueError(f"slot value must be exactly {VALUE_SIZE} bytes")
    return bytes(b)


def build_record(slot: int, seq: int, payload: bytes) -> bytes:
    """Serialize one slot record into a full 4096-byte page."""
    head = _RECORD_FIELDS.pack(
        _RECORD_MAGIC, _RECORD_VERSION, slot, 0, VALUE_SIZE, seq
    )
    head = head + b"\xff" * (_RECORD_NCRC - len(head))
    crc = zlib.crc32(head + payload) & 0xFFFFFFFF
    page = (
        head
        + struct.pack("<I", crc)
        + b"\xff" * (_RECORD_HEADER - (_RECORD_NCRC + 4))
        + payload
    )
    page += b"\xff" * (PAGE_SIZE - len(page))
    return page


def parse_record(page: bytes):
    """Return ``(slot, seq, payload)`` or ``None`` if the page is invalid."""
    if len(page) != PAGE_SIZE or page == _ERASED_PAGE:
        return None
    try:
        magic, version, slot, flags, payload_len, seq = _RECORD_FIELDS.unpack(
            page[: _RECORD_FIELDS.size]
        )
        (stored_crc,) = struct.unpack(
            "<I", page[_RECORD_CRC_AT:_RECORD_CRC_AT + 4]
        )
    except struct.error:
        return None
    if magic != _RECORD_MAGIC or version != _RECORD_VERSION or flags != 0:
        return None
    if payload_len != VALUE_SIZE or not 0 <= slot < SLOT_COUNT:
        return None
    payload = page[_RECORD_HEADER : _RECORD_HEADER + VALUE_SIZE]
    if (
        zlib.crc32(page[:_RECORD_NCRC] + payload) & 0xFFFFFFFF
    ) != stored_crc:
        return None
    return slot, seq, payload


def build_meta(
    generation: int,
    ack_next: int,
    sealed: bool,
    sealed_seq: list[int],
    current_seq: list[int],
) -> bytes:
    head = _META_FIELDS.pack(
        _META_MAGIC,
        _META_VERSION,
        generation,
        SLOT_COUNT,
        ack_next,
        _META_FLAG_SEALED if sealed else 0,
    )
    head += struct.pack("<16q", *sealed_seq)
    head += struct.pack("<16Q", *current_seq)
    head += b"\xff" * (_META_NCRC - len(head))
    crc = zlib.crc32(head) & 0xFFFFFFFF
    page = head + struct.pack("<I", crc)
    page += b"\xff" * (PAGE_SIZE - len(page))
    return page


def parse_meta(page: bytes):
    """Return a meta state tuple or ``None`` if the snapshot is invalid."""
    if len(page) != PAGE_SIZE or page == _ERASED_PAGE:
        return None
    try:
        (stored_crc,) = struct.unpack(
            "<I", page[_META_CRC_AT:_META_CRC_AT + 4]
        )
        if (zlib.crc32(page[:_META_NCRC]) & 0xFFFFFFFF) != stored_crc:
            return None
        magic, version, generation, slot_count, ack_next, flags = (
            _META_FIELDS.unpack(page[: _META_FIELDS.size])
        )
        off = _META_FIELDS.size
        sealed_seq = list(struct.unpack("<16q", page[off : off + 128]))
        off += 128
        current_seq = list(struct.unpack("<16Q", page[off : off + 128]))
    except struct.error:
        return None
    if magic != _META_MAGIC or version != _META_VERSION:
        return None
    if slot_count != SLOT_COUNT:
        return None
    if not 0 <= ack_next <= SLOT_COUNT:
        return None
    return generation, ack_next, bool(flags & _META_FLAG_SEALED), list(
        sealed_seq
    ), list(current_seq)


def _open_card(d: "str | os.PathLike[str] | Card") -> tuple[Card, bool]:
    if isinstance(d, Card):
        return d, False
    if isinstance(d, (str, os.PathLike)):
        return Card(os.fspath(d)), True
    raise ValueError(f"unsupported card reference: {type(d).__name__}")


class SpectraCard:
    """Engine managing the 16 sealed-sample slots of one card."""

    SLOT_COUNT = SLOT_COUNT
    VALUE_SIZE = VALUE_SIZE

    def __init__(
        self, card: Card, owns_card: bool = False, *, recover: bool = True
    ) -> None:
        self._card = card
        self._owns_card = owns_card
        self._fg_lock = threading.RLock()
        self._compact_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._compact_cv = threading.Condition()
        self._compactions_active = 0
        self._compact_workers = 0
        self._hooks: dict[str, list[Callable[..., None]]] = {}
        if recover:
            self._recover()

    # ------------------------------------------------------ compact workers
    class CompactWorker:
        """Context manager marking a compaction loop as present.

        While a worker is registered, foreground ``put`` calls that find the
        data region full wait for reclamation instead of failing, even during
        the brief gaps between the worker's individual compactions.
        """

        def __init__(self, engine: "SpectraCard") -> None:
            self._engine = engine

        def __enter__(self) -> "SpectraCard.CompactWorker":
            with self._engine._compact_cv:
                self._engine._compact_workers += 1
            return self

        def __exit__(self, *exc: object) -> None:
            with self._engine._compact_cv:
                self._engine._compact_workers -= 1
                self._engine._compact_cv.notify_all()

    def compact_worker(self) -> "SpectraCard.CompactWorker":
        """Return a context manager for a long-running compaction loop."""
        return SpectraCard.CompactWorker(self)

    # ------------------------------------------------------------------ hooks
    def add_hook(self, event: str, hook: Callable[..., None]) -> None:
        """Register a test/observability callback for *event*."""
        self._hooks.setdefault(event, []).append(hook)

    def _emit(self, event: str, **info: object) -> None:
        for hook in list(self._hooks.get(event, ())):
            hook(self, event=event, **info)

    # --------------------------------------------------------------- recovery
    def _recover(self) -> None:
        # Scan the data region, keeping every valid record keyed by
        # (slot, seq) so sealed versions that have since been corrected can
        # still be located.
        records: dict[tuple[int, int], tuple[int, bytes]] = {}
        page_state = [GARBAGE] * DATA_PAGE_COUNT
        for page_no in range(DATA_PAGE_COUNT):
            raw = self._card.read(page_no)
            if raw == _ERASED_PAGE:
                page_state[page_no] = FREE
                continue
            parsed = parse_record(raw)
            if parsed is None:
                page_state[page_no] = GARBAGE  # torn or unrecognised page
                continue
            slot, seq, payload = parsed
            page_state[page_no] = DATA
            key = (slot, seq)
            if key in records:
                # Two different pages claiming the same slot version:
                # genuine ambiguity, refuse rather than guess.
                prev_page, prev_payload = records[key]
                if prev_payload != payload or raw != self._card.read(prev_page):
                    raise ValueError(
                        "corrupt card: duplicate conflicting records"
                    )
            else:
                records[key] = (page_no, payload)

        # Read the two alternating meta snapshots and take the newest valid.
        snapshots = []
        for meta_page in META_PAGES:
            parsed = parse_meta(self._card.read(meta_page))
            if parsed is not None:
                snapshots.append((parsed[0], meta_page, parsed))
        if not snapshots:
            raise ValueError("card is not formatted (no valid metadata snapshot)")
        snapshots.sort(key=lambda item: item[0])
        generation, meta_page, meta = snapshots[-1]
        _gen, ack_next, sealed, sealed_seq, current_seq = meta

        current_page = [-1] * SLOT_COUNT
        current_payload: list[bytes | None] = [None] * SLOT_COUNT
        # Per-slot valid versions, highest first, for whole-or-nothing
        # fallback when a committed page was left torn by a crash.
        slot_versions: dict[int, list[int]] = {}
        for r_slot, r_seq in records:
            slot_versions.setdefault(r_slot, []).append(r_seq)
        for versions in slot_versions.values():
            versions.sort(reverse=True)

        for slot in range(SLOT_COUNT):
            wanted = current_seq[slot]
            if (slot, wanted) in records:
                page_no, payload = records[(slot, wanted)]
            else:
                # The committed page was torn/lost: fall back to the newest
                # still-valid older version. The lost last update is simply
                # absent (whole-or-nothing); never expose a half record.
                available = [
                    s
                    for s in slot_versions.get(slot, [])
                    if s <= wanted
                ]
                if not available:
                    raise ValueError(
                        f"corrupt card: no readable record for slot {slot}"
                    )
                fallback_seq = available[0]
                page_no, payload = records[(slot, fallback_seq)]
            current_page[slot] = page_no
            current_payload[slot] = payload

        sealed_page = [-1] * SLOT_COUNT
        if sealed:
            for slot in range(SLOT_COUNT):
                target = sealed_seq[slot]
                if target < 0:
                    raise ValueError(
                        "corrupt card: sealed snapshot missing a slot"
                    )
                if (slot, target) not in records:
                    # Acknowledged slots may have had their sealed page
                    # physically reclaimed; unacknowledged slots may not.
                    if slot < ack_next:
                        continue
                    raise ValueError(
                        "corrupt card: sealed snapshot references a missing page"
                    )
                sealed_page[slot], _ = records[(slot, target)]

        # Live = every committed current page plus the sealed pages of slots
        # not yet acknowledged. Everything else (old versions, orphaned
        # records of an uncommitted put, torn pages) is compact-only garbage.
        live = set(current_page)
        for slot in range(SLOT_COUNT):
            if slot >= ack_next and sealed_page[slot] >= 0:
                live.add(sealed_page[slot])
        for page_no in range(DATA_PAGE_COUNT):
            if page_state[page_no] == DATA and page_no not in live:
                page_state[page_no] = GARBAGE

        self._generation = generation
        self._meta_page = meta_page
        self._page_state = page_state
        self._current_page = current_page
        self._current_seq = list(current_seq)
        self._current_payload = current_payload
        self._sealed = sealed
        self._sealed_seq = list(sealed_seq)
        self._sealed_page = sealed_page
        self._ack_next = ack_next

    # ------------------------------------------------------------- properties
    @property
    def card(self) -> Card:
        return self._card

    @property
    def sealed(self) -> bool:
        return self._sealed

    @property
    def ack_next(self) -> int:
        return self._ack_next

    def free_pages(self) -> int:
        """Number of erased data pages currently available for corrections."""
        with self._state_lock:
            return sum(1 for state in self._page_state if state == FREE)

    def garbage_pages(self) -> int:
        """Number of obsolete pages the next compaction would physically erase."""
        with self._state_lock:
            return sum(1 for state in self._page_state if state == GARBAGE)

    # ------------------------------------------------------------------ state
    def _commit_meta(self) -> None:
        target = META_PAGES[0] if self._meta_page != META_PAGES[0] else META_PAGES[1]
        self._generation += 1
        page = build_meta(
            self._generation,
            self._ack_next,
            self._sealed,
            self._sealed_seq,
            self._current_seq,
        )
        self._emit("before_meta_write", page=target, generation=self._generation)
        self._card.write(target, page)  # overwritable page; fsynced inside
        self._meta_page = target
        self._emit("after_meta_write", page=target, generation=self._generation)

    # ------------------------------------------------------------ public API
    def begin(self) -> None:
        """Fix the unique sealed sample of this card.

        Idempotent: re-invocation after sealing does not change the sample.
        """
        with self._fg_lock:
            with self._state_lock:
                if self._sealed:
                    return
                self._sealed_seq = list(self._current_seq)
                self._sealed_page = list(self._current_page)
                self._sealed = True
            self._commit_meta()

    def peek(self):
        """Return ``(slot, sealed_bytes)`` for the earliest unacknowledged slot.

        Returns ``None`` once every slot has been acknowledged.  Raises
        ``ValueError`` before sealing.
        """
        with self._fg_lock:
            if not self._sealed:
                raise ValueError("cannot peek before the sample is sealed")
            with self._state_lock:
                if self._ack_next >= SLOT_COUNT:
                    return None
                i = self._ack_next
                page_no = self._sealed_page[i]
            parsed = parse_record(self._card.read(page_no))
            if parsed is None:
                raise ValueError(
                    "sealed sample page is unreadable; card needs recovery"
                )
            _slot, _seq, payload = parsed
            return i, payload

    def ack(self, i: int) -> None:
        """Acknowledge slot *i*.  Only the next expected slot is accepted.

        A repeated acknowledgment (including a redelivered old one) is out of
        order and therefore rejected with ``ValueError``.
        """
        i = _check_slot(i)
        with self._fg_lock:
            if not self._sealed:
                raise ValueError("cannot acknowledge before the sample is sealed")
            with self._state_lock:
                if self._ack_next >= SLOT_COUNT:
                    raise ValueError("all slots are already acknowledged")
                if i != self._ack_next:
                    raise ValueError(
                        f"acknowledgment out of order: expected slot "
                        f"{self._ack_next}, got {i}"
                    )
                sealed_page = self._sealed_page[i]
                current_page = self._current_page[i]
                if sealed_page != current_page:
                    # The sealed version was corrected; its page is now
                    # obsolete and waits for the next physical compaction.
                    self._page_state[sealed_page] = GARBAGE
                self._ack_next += 1
            self._commit_meta()

    def put(self, i: int, b: bytes) -> None:
        """Correct slot *i* to value *b* (durable before return).

        If every data page is momentarily occupied but obsolete pages exist,
        the call waits for a concurrent compaction to physically reclaim one;
        with no reclaimable page it raises ``BufferError`` without changing
        business state.
        """
        i = _check_slot(i)
        b = _check_value(b)
        with self._fg_lock:
            with self._compact_cv:
                while True:
                    with self._state_lock:
                        free_page = next(
                            (
                                p
                                for p, state in enumerate(self._page_state)
                                if state == FREE
                            ),
                            -1,
                        )
                        if free_page >= 0:
                            break
                        has_garbage = any(
                            state == GARBAGE for state in self._page_state
                        )
                        # Fail fast when nothing can make room: either there
                        # is no obsolete page, or no compaction is running
                        # and no compaction worker loop is present.
                        if not has_garbage or (
                            self._compactions_active == 0
                            and self._compact_workers == 0
                        ):
                            raise BufferError(
                                "no free data page; run compact() first"
                            )
                    self._compact_cv.wait(timeout=5.0)
            with self._state_lock:
                seq = self._current_seq[i] + 1
            page = build_record(i, seq, b)
            self._emit("before_put_write", slot=i, seq=seq, page=free_page)
            # The page is erased, so the raw write is legal; a failure here
            # leaves at most a torn garbage page and no engine-state change.
            self._card.write(free_page, page)
            self._emit("after_put_write", slot=i, seq=seq, page=free_page)
            with self._state_lock:
                old_page = self._current_page[i]
                self._page_state[free_page] = DATA
                # The old page is garbage as a *current* page.  It stays
                # physically live until acknowledgment only because recovery
                # and the live-set logic keep sealed pages of unacknowledged
                # slots; compact never erases a page the sealed snapshot
                # still needs.
                self._page_state[old_page] = GARBAGE
                self._current_page[i] = free_page
                self._current_seq[i] = seq
                self._current_payload[i] = b
                became_garbage = True
            if became_garbage:
                with self._compact_cv:
                    self._compact_cv.notify_all()
            self._commit_meta()
            self._emit("after_put", slot=i, seq=seq, page=free_page)

    def read(self, i: int) -> bytes:
        """Return the current value of slot *i*."""
        i = _check_slot(i)
        with self._fg_lock:
            with self._state_lock:
                return bytes(self._current_payload[i])  # type: ignore[arg-type]

    def compact(
        self,
        wait: bool = False,
        timeout: float = 5.0,
        gate: "threading.Event | None" = None,
    ) -> int:
        """Physically erase pages that were already obsolete on entry.

        Returns the number of pages erased.  With ``wait=False`` (default) an
        immediate compaction with nothing obsolete returns 0 at once.  With
        ``wait=True`` the call parks until obsolete pages appear, so a
        compaction started just before a correction catches its garbage.
        If *gate* is given, the compaction parks on it immediately before
        each physical erase (used to hold an erase while foreground work is
        verified).  Compactions are serialized while snapshotting candidates
        but the actual erases run concurrently with foreground corrections.
        """
        with self._compact_cv:
            self._compactions_active += 1
        try:
            deadline = time.monotonic() + timeout
            while True:
                with self._compact_lock:
                    with self._state_lock:
                        candidates = [
                            p
                            for p, state in enumerate(self._page_state)
                            if state == GARBAGE
                        ]
                if candidates or not wait:
                    break
                with self._compact_cv:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return 0
                    self._compact_cv.wait(timeout=min(0.05, remaining))
            erased = 0
            for page_no in candidates:
                self._emit("compact_before_erase", page=page_no)
                if gate is not None:
                    gate.wait()
                with self._state_lock:
                    if self._page_state[page_no] != GARBAGE:
                        continue
                    # Never physically reclaim a page the sealed snapshot
                    # still needs for an unacknowledged slot.
                    sealed_protected = (
                        self._sealed
                        and page_no in self._sealed_page
                        and self._sealed_page.index(page_no) >= self._ack_next
                    )
                    if sealed_protected:
                        # Keep it as live data; it becomes reclaimable once
                        # the owning slot is acknowledged.
                        self._page_state[page_no] = DATA
                        continue
                self._card.erase(page_no)
                with self._state_lock:
                    if self._page_state[page_no] == GARBAGE:
                        self._page_state[page_no] = FREE
                        erased += 1
                self._emit("compact_after_erase", page=page_no)
                with self._compact_cv:
                    self._compact_cv.notify_all()
            return erased
        finally:
            with self._compact_cv:
                self._compactions_active -= 1
                self._compact_cv.notify_all()

    def close(self) -> None:
        if self._owns_card:
            self._card.close()

    def __enter__(self) -> "SpectraCard":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# --------------------------------------------------------------------- module
def format(d, blocks=SLOT_COUNT):  # noqa: A001 - required library name
    """Format an empty card and return a :class:`SpectraCard`.

    *blocks* is the fixed slot count (16); for convenience it may instead be a
    sequence of 16 initial 4000-byte values.  Formatting a non-empty card
    raises ``ValueError``.
    """
    card, owns = _open_card(d)
    try:
        initial: list[bytes]
        if isinstance(blocks, int) and not isinstance(blocks, bool):
            if blocks != SLOT_COUNT:
                raise ValueError(
                    f"this card model holds {SLOT_COUNT} slots, got {blocks}"
                )
            initial = [b"\xff" * VALUE_SIZE for _ in range(SLOT_COUNT)]
        elif isinstance(blocks, Iterable) and not isinstance(blocks, (bytes, str)):
            initial = [_check_value(b) for b in blocks]
            if len(initial) != SLOT_COUNT:
                raise ValueError(
                    f"expected {SLOT_COUNT} initial blocks, got {len(initial)}"
                )
        else:
            raise ValueError("blocks must be the slot count 16 or 16 values")

        if not card.all_erased():
            raise ValueError("cannot format a non-empty card")

        for slot, payload in enumerate(initial):
            card.write(slot, build_record(slot, 0, payload))
        engine = SpectraCard(card, owns, recover=False)
        engine._sealed = False
        engine._sealed_seq = [-1] * SLOT_COUNT
        engine._sealed_page = [-1] * SLOT_COUNT
        engine._ack_next = 0
        engine._current_seq = [0] * SLOT_COUNT
        engine._current_page = list(range(SLOT_COUNT))
        engine._current_payload = list(initial)
        engine._page_state = (
            [DATA] * SLOT_COUNT + [FREE] * (DATA_PAGE_COUNT - SLOT_COUNT)
        )
        engine._generation = 0
        engine._meta_page = META_PAGES[1]  # first commit lands on page 22
        engine._commit_meta()
        return engine
    except BaseException:
        if owns:
            card.close()
        raise


def open(d):  # noqa: A001 - required library name
    """Cold-open a previously formatted card and return its engine."""
    card, owns = _open_card(d)
    try:
        return SpectraCard(card, owns)
    except BaseException:
        if owns:
            card.close()
        raise
