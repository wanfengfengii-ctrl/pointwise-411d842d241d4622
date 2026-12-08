"""Thread-level concurrency and in-process forced-abort tests."""

import ctypes
import os
import tempfile
import threading
import unittest

from spectracard import Card, format, open
from spectracard.workload import make_value, prime_card, sealed_value


def _async_raise(thread_id: int, exc_type: type[BaseException]) -> None:
    ctypes.pythonapi.PyThreadState_SetAsyncExc(
        ctypes.c_long(thread_id), ctypes.py_object(exc_type)
    )


class ThreadConcurrencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "card.bin")
        self.card = format(Card.create(self.path))
        prime_card(self.card)

    def tearDown(self) -> None:
        self.card.close()

    def test_concurrent_corrections_and_compactions_stay_consistent(self) -> None:
        errors: list[BaseException] = []
        stop = threading.Event()

        def corrector(slot: int) -> None:
            try:
                version = 1
                while not stop.is_set():
                    try:
                        self.card.put(slot, make_value(slot, version))
                    except BufferError:
                        # Transient fullness while reclamation is in flight;
                        # the compaction worker will free a page shortly.
                        if stop.wait(0.01):
                            return
                        continue
                    got = self.card.read(slot)
                    self.assertEqual(got, make_value(slot, version))
                    version += 1
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        def compactor() -> None:
            try:
                with self.card.compact_worker():
                    while not stop.is_set():
                        self.card.compact(wait=True, timeout=0.2)
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [
            threading.Thread(target=corrector, args=(slot,), daemon=True)
            for slot in (0, 5, 10, 15)
        ]
        comp = threading.Thread(target=compactor, daemon=True)
        for t in threads:
            t.start()
        comp.start()
        # Let the mixed load run briefly.
        timer = threading.Timer(2.0, stop.set)
        timer.start()
        for t in threads:
            t.join(10)
        comp.join(10)
        timer.join()
        self.assertEqual(errors, [])

        # A cold open must rebuild exactly the committed state.
        self.card.close()
        reopened = open(self.path)
        for slot in (0, 5, 10, 15):
            value = reopened.read(slot)
            self.assertEqual(len(value), 4000)
        reopened.close()

    def test_forced_thread_abort_leaves_consistent_state(self) -> None:
        # Abort a worker mid-flight; the engine must still expose committed
        # state and accept further work after the abort unwinds.
        barrier = threading.Event()
        stop_compactor = threading.Event()

        def compactor() -> None:
            with self.card.compact_worker():
                while not stop_compactor.is_set():
                    self.card.compact(wait=True, timeout=0.1)

        comp = threading.Thread(target=compactor, daemon=True)
        comp.start()

        def burst() -> None:
            for version in range(1, 200):
                self.card.put(7, make_value(7, version))
                if version == 50:
                    barrier.set()

        worker = threading.Thread(target=burst, daemon=True)
        worker.start()
        self.assertTrue(barrier.wait(10))
        _async_raise(worker.ident, SystemExit)  # type: ignore[arg-type]
        worker.join(10)
        self.assertFalse(worker.is_alive())
        stop_compactor.set()

        # Committed value remains readable, sealed sample unchanged, and the
        # engine keeps serving requests.
        value = self.card.read(7)
        self.assertEqual(len(value), 4000)
        slot, sealed = self.card.peek()
        self.assertEqual(slot, 0)
        self.assertEqual(sealed, sealed_value(0))

        self.card.compact()
        self.card.put(7, make_value(7, 999))
        self.assertEqual(self.card.read(7), make_value(7, 999))

        self.card.close()
        reopened = open(self.path)
        self.assertEqual(reopened.read(7), make_value(7, 999))
        reopened.close()


if __name__ == "__main__":
    unittest.main()
