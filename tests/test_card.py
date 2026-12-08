"""Unit tests for the raw card device."""

import builtins
import os
import tempfile
import unittest

from spectracard import Card
from spectracard.card import CARD_SIZE, PAGE_COUNT, PAGE_SIZE


class CardDeviceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "card.bin")
        self.card = Card.create(self.path)

    def tearDown(self) -> None:
        self.card.close()

    def test_new_card_is_96kib_all_ff(self) -> None:
        self.assertEqual(os.path.getsize(self.path), CARD_SIZE)
        self.assertEqual(PAGE_COUNT, 24)
        self.assertEqual(PAGE_SIZE, 4096)
        self.assertTrue(self.card.all_erased())
        for i in range(PAGE_COUNT):
            self.assertEqual(self.card.read(i), b"\xff" * PAGE_SIZE)
        self.assertEqual(os.listdir(self.dir), ["card.bin"])

    def test_data_pages_require_erase(self) -> None:
        page = bytes([0x10]) * PAGE_SIZE
        self.card.write(0, page)
        self.assertEqual(self.card.read(0), page)
        self.assertFalse(self.card.is_erased(0))
        with self.assertRaises(ValueError):
            self.card.write(0, bytes([0x20]) * PAGE_SIZE)
        self.card.erase(0)
        self.assertTrue(self.card.is_erased(0))
        self.assertEqual(self.card.read(0), b"\xff" * PAGE_SIZE)
        self.card.write(0, bytes([0x30]) * PAGE_SIZE)
        self.assertEqual(self.card.read(0)[0], 0x30)

    def test_last_two_pages_are_overwritable(self) -> None:
        for page_no in (22, 23):
            self.card.write(page_no, bytes([page_no]) * PAGE_SIZE)
            self.card.write(page_no, bytes([255 - page_no]) * PAGE_SIZE)
            self.assertEqual(
                self.card.read(page_no), bytes([255 - page_no]) * PAGE_SIZE
            )

    def test_bad_indices_and_sizes(self) -> None:
        for bad in (-1, 24, 1.0, "0", True, None):
            with self.assertRaises(ValueError):
                self.card.read(bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                self.card.erase(bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.card.write(0, b"\x00" * 10)
        with self.assertRaises(ValueError):
            self.card.write(0, "x" * PAGE_SIZE)  # type: ignore[arg-type]

    def test_cold_open_preserves_bytes(self) -> None:
        self.card.write(3, b"\x7e" * PAGE_SIZE)
        self.card.write(22, b"\x55" * PAGE_SIZE)
        self.card.close()
        reopened = Card(self.path)
        self.assertEqual(reopened.read(3), b"\x7e" * PAGE_SIZE)
        self.assertEqual(reopened.read(22), b"\x55" * PAGE_SIZE)
        self.assertFalse(reopened.is_erased(3))
        self.assertFalse(reopened.is_erased(22))
        reopened.close()

    def test_reject_truncated_card(self) -> None:
        with builtins.open(self.path, "r+b") as f:
            f.truncate(1024)
        with self.assertRaises(ValueError):
            Card(self.path)

    def test_create_refuses_existing_file(self) -> None:
        with self.assertRaises(FileExistsError):
            Card.create(self.path)


if __name__ == "__main__":
    unittest.main()
