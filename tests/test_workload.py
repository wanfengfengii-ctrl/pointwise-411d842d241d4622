"""The prescribed four-group sealed-sample workload, end to end."""

import os
import tempfile
import threading
import unittest

from spectracard import Card, format, open
from spectracard.engine import DATA
from spectracard.workload import (
    HeldCompaction,
    make_value,
    prime_card,
    run_sealed_workload,
    sealed_value,
)


class PrescribedWorkloadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "card.bin")
        self.card = format(Card.create(self.path))
        prime_card(self.card)

    def tearDown(self) -> None:
        self.card.close()

    def test_full_workload_succeeds_inside_96kib(self) -> None:
        journal = run_sealed_workload(self.card)
        self.assertEqual(journal["groups"], [0, 1, 2, 3])
        self.assertEqual(len(journal["held"]), 4)
        for entry in journal["held"]:
            self.assertIsInstance(entry["erased_page"], int)
            self.assertLess(entry["erased_page"], 22)

        # All slots acknowledged, current values match expected versions.
        self.assertIsNone(self.card.peek())
        self.assertEqual(self.card.ack_next, 16)
        for group in range(4):
            first = group * 4
            self.assertEqual(self.card.read(first), make_value(first, 3))
            for slot in range(first + 1, first + 4):
                self.assertEqual(self.card.read(slot), make_value(slot, 1))

        # Only the single 96 KiB file exists on disk.
        self.card.close()
        self.assertEqual(os.listdir(self.dir), ["card.bin"])
        self.assertEqual(os.path.getsize(self.path), 96 * 1024)

        # Cold open preserves the fully acknowledged result.
        reopened = open(self.path)
        self.assertIsNone(reopened.peek())
        self.assertEqual(reopened.ack_next, 16)
        self.assertEqual(reopened.read(0), make_value(0, 3))
        self.assertEqual(reopened.read(15), make_value(15, 1))
        reopened.close()

    def test_held_compaction_blocks_physical_erase_until_release(self) -> None:
        # Recreate one held-compaction step on an *acknowledged* slot, whose
        # obsolete page is safe to erase, and observe the foreground
        # proceeding while the erase is parked.
        target = 1
        # Acknowledge slot 0 first so the sealed cursor advances; then
        # correct slot 1 twice so it owns a reclaimable obsolete page.
        self.card.ack(0)
        self.card.compact()
        self.card.put(target, make_value(target, 2))
        self.card.put(target, make_value(target, 3))
        obsolete = [
            p for p, s in enumerate(self.card._page_state) if s == "garbage"
        ]
        self.assertTrue(obsolete)

        held = HeldCompaction(self.card)
        held.start()
        held.wait_entered()

        erased_page = held.erased_page
        self.assertIsNotNone(erased_page)
        self.assertIn(erased_page, obsolete)
        # Foreground reads remain correct while erase is held.
        self.assertEqual(self.card.read(target), make_value(target, 3))

        # The held compaction thread is genuinely parked.
        self.assertFalse(held.done.is_set())
        held.release()
        held.join()
        self.assertTrue(held.done.is_set())
        # The erased page is now free for reuse.
        self.assertEqual(
            self.card._page_state[erased_page], "free"
        )

    def test_foreground_and_compaction_run_concurrently(self) -> None:
        # Foreground puts on one slot while a compaction runs; foreground
        # must never observe a half-erased page.
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                for version in range(1, 7):
                    self.card.put(5, make_value(5, 100 + version))
                    self.assertEqual(
                        self.card.read(5), make_value(5, 100 + version)
                    )
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        thread = threading.Thread(target=worker)
        thread.start()
        with self.card.compact_worker():
            for _ in range(20):
                self.card.compact(wait=True, timeout=0.5)
        thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(self.card.read(5), make_value(5, 106))

    def test_no_obsolete_data_pages_left_after_final_compact(self) -> None:
        run_sealed_workload(self.card)
        self.card.compact()
        self.assertEqual(self.card.garbage_pages(), 0)
        data_pages = [
            i for i, state in enumerate(self.card._page_state) if state == DATA
        ]
        self.assertEqual(len(data_pages), 16)


if __name__ == "__main__":
    unittest.main()
