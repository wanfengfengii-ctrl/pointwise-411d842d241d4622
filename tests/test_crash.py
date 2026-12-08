"""Subprocess SIGKILL crash tests (real forced termination on the file card)."""

import builtins
import os
import subprocess
import sys
import tempfile
import unittest

from spectracard import Card, format, open
from spectracard.engine import GARBAGE
from spectracard.workload import make_value, prime_card, sealed_value

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crash_worker.py")


class CrashRecoveryTests(unittest.TestCase):
    def _run_worker(self, scenario: str) -> tuple[int, bytes, str]:
        directory = tempfile.mkdtemp()
        card_path = os.path.join(directory, "card.bin")
        proc = subprocess.run(
            [sys.executable, WORKER, scenario, card_path],
            capture_output=True,
            timeout=30,
        )
        # SIGKILL produces a negative return code on POSIX.
        self.assertLess(proc.returncode, 0)
        self.assertIn(b"READY", proc.stdout)
        return proc.returncode, proc.stdout, card_path

    def test_kill_during_put_last_whole_record_absent(self) -> None:
        _, _, card_path = self._run_worker("during_put")
        # The card file must still be exactly 96 KiB.
        self.assertEqual(os.path.getsize(card_path), 96 * 1024)
        engine = open(card_path)
        self.assertTrue(engine.sealed)
        # Data page landed but the meta commit did not: the last correction
        # is entirely absent from the committed view (no half record).
        self.assertEqual(engine.read(0), sealed_value(0))
        # The committed current version is still the sealed one (seq 1);
        # the orphaned seq-2 record never entered the meta snapshot.
        self.assertEqual(engine._current_seq[0], 1)
        # The orphaned record page is classified garbage and reclaimed.
        engine.compact()
        self.assertEqual(engine.garbage_pages(), 0)
        # Sealed sample is intact and business resumes.
        slot, sealed = engine.peek()
        self.assertEqual((slot, sealed), (0, sealed_value(0)))
        engine.put(0, make_value(0, 8))
        self.assertEqual(engine.read(0), make_value(0, 8))
        engine.close()

        reopened = open(card_path)
        self.assertEqual(reopened.read(0), make_value(0, 8))
        reopened.close()

    def test_kill_after_put_commit_whole_record_present(self) -> None:
        _, _, card_path = self._run_worker("after_put_commit")
        engine = open(card_path)
        self.assertTrue(engine.sealed)
        # The whole correction committed before the kill.
        self.assertEqual(engine.read(0), make_value(0, 7))
        slot, sealed = engine.peek()
        self.assertEqual((slot, sealed), (0, sealed_value(0)))
        engine.close()

    def test_kill_during_meta_write_keeps_last_ack_committed(self) -> None:
        _, _, path = self._run_worker("during_meta")
        engine = open(path)
        self.assertTrue(engine.sealed)
        # The ack's meta write never completed: ack cursor stays at 0, while
        # all previously committed data remains readable.
        self.assertEqual(engine.ack_next, 0)
        slot, sealed = engine.peek()
        self.assertEqual((slot, sealed), (0, sealed_value(0)))
        # Re-issuing the lost acknowledgment works and then survives a reopen.
        engine.ack(0)
        engine.close()
        reopened = open(path)
        self.assertEqual(reopened.ack_next, 1)
        slot, _ = reopened.peek()
        self.assertEqual(slot, 1)
        reopened.close()

    def test_kill_during_compact_erase_is_harmless(self) -> None:
        _, _, path = self._run_worker("during_compact")
        engine = open(path)
        self.assertTrue(engine.sealed)
        # Current and sealed values both survive; a torn page is garbage.
        self.assertEqual(engine.read(0), make_value(0, 4))
        slot, sealed = engine.peek()
        self.assertEqual((slot, sealed), (0, sealed_value(0)))
        engine.compact()
        self.assertEqual(engine.garbage_pages(), 0)
        engine.close()
        reopened = open(path)
        self.assertEqual(reopened.read(0), make_value(0, 4))
        reopened.close()

    def test_kill_under_threaded_load_rebuilds_committed_state(self) -> None:
        _, _, path = self._run_worker("threaded")
        self.assertEqual(os.path.getsize(path), 96 * 1024)
        engine = open(path)
        self.assertTrue(engine.sealed)
        # Every readable slot value is exactly one of the committed versions.
        for slot in (1, 2, 3):
            value = engine.read(slot)
            self.assertEqual(len(value), 4000)
            expected = {make_value(slot, v) for v in range(1, 100000)}
            self.assertIn(value, expected)
        # Sealed samples for unacknowledged slots remain addressable.
        slot, sealed = engine.peek()
        self.assertEqual(slot, 0)
        self.assertEqual(sealed, sealed_value(0))
        engine.compact()
        self.assertEqual(engine.garbage_pages(), 0)
        engine.close()

    def test_arbitrary_torn_prefix_on_data_page_is_reclaimed(self) -> None:
        # Directly truncate a data page write to an arbitrary prefix and
        # confirm cold open classifies it as garbage and compact reclaims it.
        directory = tempfile.mkdtemp()
        card_path2 = os.path.join(directory, "card.bin")
        engine = format(Card.create(card_path2))
        prime_card(engine)
        engine.begin()
        engine.put(4, make_value(4, 2))
        torn_page = engine._current_page[4]
        engine.close()

        with builtins.open(card_path2, "r+b") as f:
            f.seek(torn_page * 4096 + 123)
            f.write(b"\x00" * 41)
            f.flush()
            os.fsync(f.fileno())

        reopened = open(card_path2)
        self.assertEqual(
            reopened._page_state[torn_page], GARBAGE
        )
        reopened.compact()
        self.assertEqual(reopened._page_state[torn_page], "free")
        reopened.close()


if __name__ == "__main__":
    unittest.main()
