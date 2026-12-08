"""Runnable demonstration of the sealed-sample correction workflow.

It formats a fresh file card, seals the sample, runs the prescribed four-group
workload (including physically held compactions), forces a crash-style torn
write, reopens the same data directory cold and prints the real values read
back from the 96 KiB card.

Usage:
    python3 demo.py [data_directory]
"""

from __future__ import annotations

import builtins
import os
import sys

from spectracard import Card, format, open
from spectracard.card import CARD_SIZE
from spectracard.engine import GARBAGE
from spectracard.workload import (
    make_value,
    prime_card,
    run_sealed_workload,
    sealed_value,
)


def header(title: str) -> None:
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def main(argv: list[str]) -> int:
    directory = argv[1] if len(argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "demo-data"
    )
    os.makedirs(directory, exist_ok=True)
    card_path = os.path.join(directory, "card.bin")
    if os.path.exists(card_path):
        os.remove(card_path)

    header("1. format an empty 16-slot card (single 96 KiB file)")
    card = format(Card.create(card_path))
    print(f"card file : {card_path}")
    print(f"file size : {os.path.getsize(card_path)} bytes ({CARD_SIZE})")
    print(f"free data pages after format: {card.free_pages()}")

    header("2. prime the 16 slots and fix the unique sealed sample")
    prime_card(card)
    slot, sealed = card.peek()
    print(f"first peek -> slot {slot}, sealed head {sealed[:4].hex()}")

    header("3. sealed bytes are immutable even after a correction")
    card.put(0, b"\x01" * 4000)
    slot, sealed = card.peek()
    print(
        f"after put(0, 0x01...): current head {card.read(0)[:4].hex()}, "
        f"peek still returns sealed head {sealed[:4].hex()}"
    )
    card.compact()

    header("4. prescribed four-group workload with held physical erases")
    journal = run_sealed_workload(card)
    for entry in journal["held"]:
        print(
            f"group {entry['group']}: compaction held before erasing data "
            f"page {entry['erased_page']}"
        )
    print(f"all slots acknowledged; peek() -> {card.peek()}")
    print(f"free data pages after final compact: {card.free_pages()}")
    card.close()

    header("5. simulate a torn prefix write, then cold-open the same card")
    with builtins.open(card_path, "r+b") as f:
        # Corrupt a prefix of a data page; checksum validation must reject it
        # on open and the next compact must reclaim the page.
        f.seek(7 * 4096 + 64)
        f.write(b"\x00" * 128)
        f.flush()
        os.fsync(f.fileno())
    reopened = open(card_path)
    torn = [p for p, s in enumerate(reopened._page_state) if s == GARBAGE]
    print(f"torn page(s) classified as garbage on cold open: {torn}")
    reclaimed = reopened.compact()
    print(f"compaction reclaimed {reclaimed} page(s); garbage now "
          f"{reopened.garbage_pages()}")

    header("6. real values read back after recovery")
    for group in range(4):
        first = group * 4
        print(
            f"slot {first:2d} current head: "
            f"{reopened.read(first)[:4].hex()} (version 3)"
        )
        print(
            f"slot {first + 1:2d} current head: "
            f"{reopened.read(first + 1)[:4].hex()} (version 1)"
        )
    print(f"acknowledgment cursor: {reopened.ack_next}/16; peek() -> "
          f"{reopened.peek()}")
    # Business continues on the recovered card.
    reopened.put(15, make_value(15, 42))
    print(
        "new correction after recovery, slot 15 head:",
        reopened.read(15)[:4].hex(),
    )
    reopened.close()

    reopened2 = open(card_path)
    assert reopened2.read(15) == make_value(15, 42)
    reopened2.close()

    header("RESULT")
    files = sorted(os.listdir(directory))
    print(f"directory contents: {files}")
    print(f"card size: {os.path.getsize(card_path)} bytes (only 96 KiB used)")
    print("demo completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
