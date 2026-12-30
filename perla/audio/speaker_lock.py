"""Only one Perla process speaks at a time (the main app, or a screen lesson started from the shell).

This is an operating-system file lock: the system frees it when its process ends, however it ends.
Waiting is short, and a caller that waited too long speaks anyway, so Perla can never go silent.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from pathlib import Path
from typing import IO, Any, Callable, Iterator, Optional

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

MAX_WAIT_SECONDS = 8.0
# After one full wait the holder is probably stuck, so do not wait that long for every sentence
MAX_WAIT_AFTER_TIMEOUT_SECONDS = 0.5
_POLL_SECONDS = 0.04


def _never() -> bool:
    return False


def _try_lock(handle: IO[Any], *, shared: bool = False) -> bool:
    if fcntl is not None:
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        try:
            fcntl.flock(handle.fileno(), mode | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True
    import msvcrt

    try:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
    except OSError:
        return False
    return True


class SpeakerLock:
    """Shared by everything that speaks inside one process; other processes have to wait."""

    def __init__(self, path: Optional[Path] = None, *, max_wait: float = MAX_WAIT_SECONDS) -> None:
        self._path = path
        self._max_wait = max_wait
        self._mutex = threading.Lock()
        self._owners: set[str] = set()
        self._handle: Optional[IO[Any]] = None
        self._timed_out = False

    @property
    def path(self) -> Path:
        return self._path or (Path.home() / ".perla" / "speaker.lock")

    def _open(self, suffix: str = "") -> IO[Any]:
        path = self.path.with_name(self.path.name + suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Python opens files as non-inheritable, so a program started by Perla never keeps the lock
        return open(os.open(path, os.O_RDWR | os.O_CREAT, 0o600), "r+b", buffering=0)

    def _try_acquire(self, owner: str) -> bool:
        with self._mutex:
            if self._handle is None:
                handle = self._open()
                if not _try_lock(handle):
                    handle.close()
                    return False
                self._handle = handle
            self._owners.add(owner)
            self._timed_out = False
            return True

    def acquire(self, owner: str, cancelled: Callable[[], bool] = _never) -> bool:
        """Wait for our turn to speak. False means cancelled, or that the wait was too long."""
        waiting: Optional[IO[Any]] = None
        try:
            if self._try_acquire(owner):
                return True
            wait = min(self._max_wait, MAX_WAIT_AFTER_TIMEOUT_SECONDS) if self._timed_out else self._max_wait
            deadline = time.monotonic() + wait
            waiting = self._open(".waiting")
            marked = False
            while not cancelled():
                # Tells the holder that somebody is waiting; see `wanted`
                marked = marked or _try_lock(waiting, shared=True)
                if self._try_acquire(owner):
                    return True
                if time.monotonic() >= deadline:
                    self._timed_out = True
                    logger.warning("Another Perla process kept speaking for %.1fs; not waiting longer", wait)
                    return False
                time.sleep(_POLL_SECONDS)
            return False
        except OSError as exc:
            logger.debug("Speaker lock unavailable, speaking without it: %s", exc)
            return False
        finally:
            if waiting is not None:
                waiting.close()

    def release(self, owner: str) -> None:
        """Give up our turn. Safe to call when it is not ours."""
        with self._mutex:
            self._owners.discard(owner)
            if not self._owners and self._handle is not None:
                if fcntl is not None:
                    fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
                self._handle.close()
                self._handle = None

    def wanted(self) -> bool:
        """True while another process waits for its turn to speak."""
        if fcntl is None or self._handle is None:
            return False
        try:
            with self._open(".waiting") as handle:
                return not _try_lock(handle)
        except OSError:
            return False

    @contextlib.contextmanager
    def held(self, owner: str, cancelled: Callable[[], bool] = _never) -> Iterator[bool]:
        got_it = self.acquire(owner, cancelled)
        try:
            yield got_it
        finally:
            self.release(owner)


SPEAKER = SpeakerLock()
