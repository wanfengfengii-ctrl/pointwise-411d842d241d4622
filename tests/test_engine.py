"""Unit tests for the 16-slot sealed-sample engine contract."""

import builtins
import os
import tempfile
import unittest

from spectracard import Card, format, open
from spectracard.engine import SLOT_COUNT, VALUE_SIZE

V = VALUE_SIZE


def fill(v: int) -> bytes:
    return bytes([v]) * V


class EngineContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "card.bin")
        self.card = format(Card.create(self.path))

    def tearDown(self) -> None:
        self.card.close()

    # ------------------------------------------------------------- formatting
    def test_format_returns_engine_with_16_slots(self) -> None:
        self.assertEqual(self.card.SLOT_COUNT, 16)
        for i in range(SLOT_COUNT):
            self.assertEqual(self.card.read(i), b"\xff" * V)
        # format() also accepts a path directly.
        path2 = os.path.join(self.dir, "other.bin")
        engine2 = format(Card.create(path2))
        engine2.close()

    def test_format_with_initial_blocks(self) -> None:
        path = os.path.join(self.dir, "blocks.bin")
        blocks = [fill(i + 1) for i in range(16)]
        engine = format(Card.create(path), blocks)
        for i in range(16):
            self.assertEqual(engine.read(i), blocks[i])
        engine.close()

    def test_format_rejects_nonempty_card_and_bad_blocks(self) -> None:
        with self.assertRaises(ValueError):
            format(self.card.card)  # already formatted
        path = os.path.join(self.dir, "x.bin")
        raw = Card.create(path)
        raw.write(5, b"\x00" * 4096)
        with self.assertRaises(ValueError):
            format(raw)
        raw.close()
        with self.assertRaises(ValueError):
            format(Card.create(os.path.join(self.dir, "y.bin")), 15)
        with self.assertRaises(ValueError):
            format(Card.create(os.path.join(self.dir, "z.bin")), [b"x"] * 16)

    # --------------------------------------------------------------- sealing
    def test_peek_ack_before_seal_raise(self) -> None:
        with self.assertRaises(ValueError):
            self.card.peek()
        with self.assertRaises(ValueError):
            self.card.ack(0)

    def test_seal_is_unique_and_immutable(self) -> None:
        for i in range(SLOT_COUNT):
            self.card.put(i, fill(i + 1))
            self.card.compact()
        self.card.begin()
        sealed = [fill(i + 1) for i in range(SLOT_COUNT)]
        # Re-invoking begin changes nothing.
        self.card.put(3, fill(99))
        self.card.begin()
        slot, value = self.card.peek()
        self.assertEqual((slot, value), (0, sealed[0]))

    def test_correction_after_seal_keeps_peek_on_sealed_bytes(self) -> None:
        zero, one = fill(0), fill(1)
        self.card.put(0, zero)
        self.card.compact()
        self.card.begin()
        self.card.put(0, one)
        slot, value = self.card.peek()
        self.assertEqual(slot, 0)
        self.assertEqual(value, zero)
        self.assertEqual(self.card.read(0), one)

    def test_explicit_zero_then_one_sealed_sample_contract(self) -> None:
        # The contract's headline example: slot 0 holds all-00 at seal time,
        # is corrected to all-01 afterwards, yet peek still returns all-00,
        # including across a cold open.
        zero = b"\x00" * V
        one = b"\x01" * V
        self.card.put(0, zero)
        self.card.compact()
        self.card.begin()
        # Re-sealing must not replace the fixed sample.
        self.card.put(0, one)
        self.card.begin()
        slot, sealed = self.card.peek()
        self.assertEqual(slot, 0)
        self.assertEqual(sealed, zero)
        self.assertEqual(self.card.read(0), one)
        self.card.close()

        reopened = open(self.path)
        slot, sealed = reopened.peek()
        self.assertEqual((slot, sealed), (0, zero))
        self.assertEqual(reopened.read(0), one)
        reopened.close()

    # --------------------------------------------------------- ack / ordering
    def test_peek_ack_ordering_and_completion(self) -> None:
        self.card.begin()
        with self.assertRaises(ValueError):
            self.card.ack(1)  # out of order
        self.card.ack(0)
        with self.assertRaises(ValueError):
            self.card.ack(0)  # old redelivery is invalid
        self.assertEqual(self.card.ack_next, 1)
        slot, _ = self.card.peek()
        self.assertEqual(slot, 1)
        for i in range(1, SLOT_COUNT):
            slot, _ = self.card.peek()
            self.assertEqual(slot, i)
            self.card.ack(i)
        self.assertIsNone(self.card.peek())
        with self.assertRaises(ValueError):
            self.card.ack(0)

    def test_bad_parameters(self) -> None:
        self.card.begin()
        for bad in (-1, 16, 1.0, "0", True, None):
            with self.assertRaises(ValueError):
                self.card.read(bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                self.card.put(bad, fill(0))  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                self.card.ack(bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.card.put(0, b"short")
        with self.assertRaises(ValueError):
            self.card.put(0, "x" * V)  # type: ignore[arg-type]

    # ------------------------------------------------------------- compaction
    def test_compact_erases_only_obsolete_pages(self) -> None:
        self.card.begin()
        # Correct slot 0 twice; sealed page must stay readable and both
        # superseded versions become compact-only garbage.
        self.card.put(0, fill(10))
        self.card.put(0, fill(11))
        self.assertGreaterEqual(self.card.garbage_pages(), 1)
        erased = self.card.compact()
        self.assertGreaterEqual(erased, 1)
        self.assertEqual(self.card.garbage_pages(), 0)
        _, sealed = self.card.peek()
        self.assertEqual(sealed, b"\xff" * V)
        self.assertEqual(self.card.read(0), fill(11))

    def test_buffer_error_changes_no_state(self) -> None:
        self.card.begin()
        # Six free data pages on a fresh card; exhaust them.
        for k in range(6):
            self.card.put(0, fill(20 + k))
        self.assertEqual(self.card.free_pages(), 0)
        seq_before = self.card._current_seq[0]
        with self.assertRaises(BufferError):
            self.card.put(0, fill(99))
        self.assertEqual(self.card._current_seq[0], seq_before)
        self.assertEqual(self.card.read(0), fill(25))
        # Compact reclaims and business resumes.
        self.assertGreater(self.card.compact(), 0)
        self.card.put(0, fill(99))
        self.assertEqual(self.card.read(0), fill(99))

    def test_failed_put_keeps_business_state(self) -> None:
        self.card.begin()
        before = self.card.read(7)
        with self.assertRaises(ValueError):
            self.card.put(7, b"bad")
        self.assertEqual(self.card.read(7), before)

    # ------------------------------------------------------------- durability
    def test_cold_open_restores_committed_state(self) -> None:
        for i in range(SLOT_COUNT):
            self.card.put(i, fill(i + 2))
            self.card.compact()
        self.card.begin()
        self.card.put(0, fill(77))
        self.card.ack(0)
        self.card.compact()
        self.card.close()

        reopened = open(self.path)
        self.assertTrue(reopened.sealed)
        self.assertEqual(reopened.ack_next, 1)
        slot, sealed = reopened.peek()
        self.assertEqual((slot, sealed), (1, fill(3)))
        self.assertEqual(reopened.read(0), fill(77))
        reopened.close()

    def test_single_96kib_file_only(self) -> None:
        self.card.put(0, fill(1))
        self.card.compact()
        self.card.begin()
        self.card.close()
        self.assertEqual(os.listdir(self.dir), ["card.bin"])
        self.assertEqual(os.path.getsize(self.path), 96 * 1024)

    def test_torn_meta_cannot_corrupt_newest_snapshot(self) -> None:
        self.card.begin()
        # Force an extra meta commit so both meta pages hold valid snapshots.
        self.card.ack(0)
        newest = self.card._meta_page
        older = 22 if newest == 23 else 23
        raw = self.card.card
        newest_snapshot = raw.read(newest)
        older_snapshot = raw.read(older)

        def tear_page(page_no: int, prefix: int) -> None:
            with builtins.open(self.path, "r+b") as f:
                f.seek(page_no * 4096)
                f.write(b"\x00" * prefix)
                f.flush()
                os.fsync(f.fileno())

        # Torn inactive page: the newest valid snapshot still opens.
        tear_page(older, 50)
        reopened = open(self.path)
        self.assertTrue(reopened.sealed)
        self.assertEqual(reopened.ack_next, 1)
        self.assertEqual(reopened._meta_page, newest)
        reopened.close()

        # Restore the older page and tear the newest instead: cold open must
        # fall back to the older valid snapshot.
        with builtins.open(self.path, "r+b") as f:
            f.seek(older * 4096)
            f.write(older_snapshot)
            f.flush()
            os.fsync(f.fileno())
        tear_page(newest, 37)
        reopened = open(self.path)
        self.assertTrue(reopened.sealed)
        # The fallback snapshot predates the ack, so the cursor is 0.
        self.assertEqual(reopened.ack_next, 0)
        self.assertEqual(reopened._meta_page, older)
        reopened.close()

        # Both pages intact again reselects the newest snapshot.
        with builtins.open(self.path, "r+b") as f:
            f.seek(newest * 4096)
            f.write(newest_snapshot)
            f.flush()
            os.fsync(f.fileno())
        reopened = open(self.path)
        self.assertEqual(reopened._meta_page, newest)
        reopened.close()


if __name__ == "__main__":
    unittest.main()
