"""Helper process used by test_crash.py.

Usage: python3 tests/crash_worker.py SCENARIO CARD_PATH

The worker drives the engine up to a precise I/O point, reports progress on
stdout and then kills itself with SIGKILL (not catchable), leaving the card
file in whatever prefix the kernel had persisted at that instant.
"""

import os
import signal
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spectracard import Card, format, open  # noqa: E402
from spectracard.workload import make_value, prime_card  # noqa: E402


def die() -> None:
    sys.stdout.write("READY\n")
    sys.stdout.flush()
    os.kill(os.getpid(), signal.SIGKILL)


def main() -> int:
    scenario = sys.argv[1]
    card_path = sys.argv[2]

    if scenario == "during_put":
        # Killed after the data page write but BEFORE the meta commit: the
        # last record must be entirely absent on cold open (whole-or-nothing).
        card = format(Card.create(card_path))
        prime_card(card)
        card.begin()

        def hook(_engine, event, **info):
            if event == "after_put_write" and info.get("slot") == 0:
                die()

        card.add_hook("after_put_write", hook)
        card.put(0, make_value(0, 7))

    elif scenario == "after_put_commit":
        # Killed AFTER the meta commit of the put: the whole record must be
        # present on cold open.
        card = format(Card.create(card_path))
        prime_card(card)
        card.begin()

        def hook(_engine, event, **info):
            if event == "after_put" and info.get("slot") == 0:
                die()

        card.add_hook("after_put", hook)
        card.put(0, make_value(0, 7))

    elif scenario == "during_meta":
        card = format(Card.create(card_path))
        prime_card(card)
        card.begin()
        card.add_hook("before_meta_write", lambda *a, **k: die())
        card.ack(0)

    elif scenario == "during_compact":
        card = format(Card.create(card_path))
        prime_card(card)
        card.begin()
        card.put(0, make_value(0, 4))
        card.add_hook("compact_before_erase", lambda *a, **k: die())
        card.compact()

    elif scenario == "threaded":
        import threading

        card = format(Card.create(card_path))
        prime_card(card)
        card.begin()
        stop = threading.Event()

        def burst(slot):
            version = 0
            while not stop.is_set():
                version += 1
                card.put(slot, make_value(slot, version))

        threads = [
            threading.Thread(target=burst, args=(slot,), daemon=True)
            for slot in (1, 2, 3)
        ]
        for t in threads:
            t.start()

        def compact_loop():
            with card.compact_worker():
                while not stop.is_set():
                    card.compact(wait=True, timeout=0.1)

        comp = threading.Thread(target=compact_loop, daemon=True)
        comp.start()
        die()

    else:
        print(f"unknown scenario {scenario}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
