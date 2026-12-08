"""Raw flash-like card device.

24 pages, each 4096 bytes, numbered 0..23, backed by exactly one file of
24 * 4096 = 98304 bytes (96 KiB).  A freshly created card is all 0xFF.

Pages 0..21 must be erased before they can be (re)written; only an explicit
:meth:`Card.erase` returns them to 0xFF.  Pages 22..23 are overwritable at any
time.  Every write/erase is flushed and fsynced before returning, so successful
operations are synchronously durable.

A crash may leave a page with only an arbitrary byte prefix of a write; readers
therefore see exactly the bytes on disk and upper layers validate page
contents with checksums.
"""

from __future__ import annotations

import os
import threading

PAGE_SIZE = 4096
PAGE_COUNT = 24
CARD_SIZE = PAGE_SIZE * PAGE_COUNT
OVERWRITABLE_FIRST = 22  # pages 22 and 23 may be overwritten without erase

_ERASED_PAGE = b"\xff" * PAGE_SIZE


def _fsync_directory(path: str) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Card:
    """A mounted card file.  Use :meth:`create` for a new empty card."""

    PAGE_SIZE = PAGE_SIZE
    PAGE_COUNT = PAGE_COUNT

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._path = os.fspath(path)
        self._lock = threading.RLock()
        try:
            self._file = open(self._path, "r+b", buffering=0)
        except FileNotFoundError:
            raise ValueError(f"card file does not exist: {self._path}") from None
        try:
            size = os.fstat(self._file.fileno()).st_size
            if size != CARD_SIZE:
                raise ValueError(
                    f"card file {self._path} has size {size}, expected {CARD_SIZE}"
                )
            self._erased = bytearray(PAGE_COUNT)
            for i in range(PAGE_COUNT):
                self._erased[i] = 1 if self._raw_read(i) == _ERASED_PAGE else 0
        except BaseException:
            self._file.close()
            raise

    # ------------------------------------------------------------------ setup
    @classmethod
    def create(cls, path: "str | os.PathLike[str]") -> "Card":
        """Create a brand new, all-0xFF card file and mount it."""
        path = os.fspath(path)
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
        fd = os.open(path, flags, 0o600)
        try:
            os.write(fd, _ERASED_PAGE)
            for _ in range(PAGE_COUNT - 1):
                os.write(fd, _ERASED_PAGE)
            os.fsync(fd)
        finally:
            os.close(fd)
        _fsync_directory(path)
        return cls(path)

    # ------------------------------------------------------------------ basic
    @property
    def path(self) -> str:
        return self._path

    def _check_index(self, i: object) -> int:
        if not isinstance(i, int) or isinstance(i, bool):
            raise ValueError(f"page index must be an integer, got {type(i).__name__}")
        if not 0 <= i < PAGE_COUNT:
            raise ValueError(f"page index {i} out of range 0..{PAGE_COUNT - 1}")
        return i

    def _raw_read(self, i: int) -> bytes:
        self._file.seek(i * PAGE_SIZE)
        data = self._file.read(PAGE_SIZE)
        if len(data) != PAGE_SIZE:
            raise ValueError(f"short read on page {i}: card file truncated")
        return data

    def read(self, i: int) -> bytes:
        """Return the full 4096-byte content of page *i*."""
        i = self._check_index(i)
        with self._lock:
            return self._raw_read(i)

    def write(self, i: int, page: bytes) -> None:
        """Write a full page.

        Pages below :data:`OVERWRITABLE_FIRST` must currently be erased.
        Overwritable pages may be written at any time.  The write and the
        fsync complete before this method returns.
        """
        i = self._check_index(i)
        if not isinstance(page, (bytes, bytearray, memoryview)):
            raise ValueError("page data must be bytes-like")
        if len(page) != PAGE_SIZE:
            raise ValueError(f"page data must be exactly {PAGE_SIZE} bytes")
        with self._lock:
            if i < OVERWRITABLE_FIRST and not self._erased[i]:
                raise ValueError(f"page {i} must be erased before writing")
            self._file.seek(i * PAGE_SIZE)
            self._file.write(page)
            self._file.flush()
            os.fsync(self._file.fileno())
            self._erased[i] = 1 if page == _ERASED_PAGE else 0

    def erase(self, i: int) -> None:
        """Erase page *i* back to all 0xFF (durable before return)."""
        i = self._check_index(i)
        with self._lock:
            self._file.seek(i * PAGE_SIZE)
            self._file.write(_ERASED_PAGE)
            self._file.flush()
            os.fsync(self._file.fileno())
            self._erased[i] = 1

    def is_erased(self, i: int) -> bool:
        i = self._check_index(i)
        with self._lock:
            return bool(self._erased[i])

    def all_erased(self) -> bool:
        with self._lock:
            return all(self._erased)

    def close(self) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.close()

    def __enter__(self) -> "Card":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
