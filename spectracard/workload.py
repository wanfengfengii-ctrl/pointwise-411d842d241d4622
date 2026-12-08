"""The prescribed post-sealing workload.

Four groups of four slots.  For every group:

1. each of the four slots is corrected once, every correction followed by a
   compaction;
2. the first slot of the group is corrected twice more, with the compaction
   triggered in between held *inside its physical erase*; before that
   compaction is released, the correction must be durable and both the current
   value and the sealed sample must read back correctly;
3. after release, the four slots are checked against their sealed samples one
   by one, acknowledged in order and compacted.

The whole class completes inside the 22 data pages (the card's 96 KiB).
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from .engine import SLOT_COUNT, VALUE_SIZE, SpectraCard


def make_value(slot: int, version: int, marker: int = 0) -> bytes:
    """Deterministic 4000-byte slot value."""
    head = bytes(
        [
            slot & 0xFF,
            version & 0xFF,
            (version >> 8) & 0xFF,
            marker & 0xFF,
        ]
    )
    body = bytes(((slot * 31 + version * 17 + i * 7 + marker) & 0xFF) for i in range(256))
    value = (head + body)
    value = (value * ((VALUE_SIZE // len(value)) + 1))[:VALUE_SIZE]
    return value


def sealed_value(slot: int) -> bytes:
    """The value sealed by :func:`prime_card` for *slot*."""
    return make_value(slot, 0)


def prime_card(card: SpectraCard) -> None:
    """Ensure the 16 slots hold their sealed values and seal the sample.

    Freshly formatted cards carry all-0xFF slots; the sealed values are
    applied as corrections (compacting along the way to keep a spare page for
    later held compactions), then the unique sample is fixed.
    """
    for slot in range(SLOT_COUNT):
        if card.read(slot) != sealed_value(slot):
            card.put(slot, sealed_value(slot))
        if card.free_pages() <= 1:
            card.compact()
    card.compact()
    card.begin()


class HeldCompaction:
    """Hold a compaction inside its first physical erase.

    Start the holder *before* the correction that makes a page obsolete: the
    compaction waits until that garbage exists, then parks on its gate before
    the first erase until :meth:`release`.
    """

    def __init__(self, card: SpectraCard) -> None:
        self._card = card
        self.gate = threading.Event()
        self.entered = threading.Event()
        self.done = threading.Event()
        self.error: BaseException | None = None
        self.erased_page: int | None = None

    def _hook(self, _card: SpectraCard, event: str, **info: object) -> None:
        if event == "compact_before_erase" and not self.entered.is_set():
            self.erased_page = int(info["page"])  # type: ignore[arg-type]
            self.entered.set()

    def start(self) -> None:
        self._card.add_hook("compact_before_erase", self._hook)
        self._thread = threading.Thread(
            target=self._run, name="held-compaction", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        try:
            # Wait until a correction makes a page obsolete, then park on the
            # gate immediately before the first physical erase.
            self._card.compact(wait=True, gate=self.gate)
        except BaseException as exc:  # pragma: no cover - surfaced via join
            self.error = exc
        finally:
            self.done.set()

    def wait_entered(self, timeout: float = 10.0) -> None:
        if not self.entered.wait(timeout):
            raise TimeoutError("held compaction never reached an erase")

    def release(self) -> None:
        self.gate.set()

    def join(self, timeout: float = 10.0) -> None:
        self.done.wait(timeout)
        if not self.done.is_set():
            raise TimeoutError("held compaction did not finish after release")
        if self._thread.is_alive():
            self._thread.join(timeout)
        if self.error is not None:
            raise self.error


def run_sealed_workload(
    card: SpectraCard,
    value_builder: Callable[[int, int], bytes] = make_value,
) -> dict:
    """Execute the full prescribed workflow on an already-sealed card."""
    journal: dict = {"groups": [], "held": []}
    for group in range(4):
        base = group * 4
        slots = [base, base + 1, base + 2, base + 3]

        # Step 1: one correction per slot, compaction after each.
        for slot in slots:
            value = value_builder(slot, 1)
            card.put(slot, value)
            card.compact()

        # Step 2: the first slot of the group is corrected twice more.  The
        # compaction between the two corrections is held *inside its physical
        # erase*.  It starts before the first correction and, once that
        # correction makes a page obsolete, parks in the erase.  Before it is
        # released the correction must be durable (readable current value)
        # and the sealed sample must still read back; releasing the erase
        # frees the page needed for the second correction.
        first = slots[0]
        held = HeldCompaction(card)
        held.start()
        card.put(first, value_builder(first, 2))
        held.wait_entered()
        # The erase is held here: foreground work must stay correct.
        assert card.read(first) == value_builder(first, 2)
        slot_no, sealed = card.peek()
        assert slot_no == base
        assert sealed == sealed_value(first)
        held.release()
        held.join()
        # Once the held erase completes, the second correction has room.
        card.put(first, value_builder(first, 3))
        assert card.read(first) == value_builder(first, 3)
        journal["held"].append(
            {"group": group, "erased_page": held.erased_page}
        )

        # Step 3: verify sealed sample per slot, acknowledge in order,
        # compact after each acknowledgment.
        for slot in slots:
            slot_no, sealed = card.peek()
            assert slot_no == slot
            assert sealed == sealed_value(slot)
            card.ack(slot)
            card.compact()

        assert card.read(first) == value_builder(first, 3)
        for slot in slots[1:]:
            assert card.read(slot) == value_builder(slot, 1)
        journal["groups"].append(group)

    assert card.peek() is None
    journal["free_pages"] = card.free_pages()
    return journal
