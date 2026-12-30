"""Say who really answered on Telegram, why the main chat did not, and send its late answer once."""

from __future__ import annotations

import errno
import socket
import threading
import urllib.error
from typing import Callable

from perla.gateway.remote_turns import quote

# Reasons returned by `PerlaLivePTY.dispatch_remote_agy_query`
TIMED_OUT = "agy session timeout/unavailable"
BUSY = "agy busy with an earlier message"
NO_ANSWER = "agy turn ended without an answer"
CANCELLED = "agy query cancelled"

# Waits between tries when the laptop has no network, for example just after it woke up
RETRY_DELAYS: tuple[float, ...] = (5.0, 15.0, 45.0, 120.0, 300.0)

_OFFLINE_ERRNOS = {errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN, errno.ECONNREFUSED}


def shown_name(backend: str) -> str:
    return "Claude" if (backend or "").strip().lower() == "claude" else (backend or "agy")


def why_no_answer(
    name: str, reply: str, *, seconds: float, comes_later: bool, is_error_text: Callable[[str], bool]
) -> str:
    """Explain in one plain sentence why the main chat's answer is missing."""
    low = reply.lower()
    if reply == BUSY:
        return f"{name} pichhle kaam mein busy hai, isliye ye message us tak pahuncha hi nahi."
    if reply == NO_ANSWER:
        return f"{name} ne bina jawab diye kaam khatam kar diya."
    if reply == TIMED_OUT or "timed out" in low:
        text = f"{name} ne {int(seconds)} second mein jawab nahi diya"
        if comes_later:
            return f"{text}, woh abhi bhi kaam kar raha hai. Uska jawab aaya toh alag se bhej dungi."
        return f"{text}."
    if "transcript path" in low:
        return f"{name} mein abhi koi chat shuru nahi hui."
    if "not active" in low or "not found" in low or "not configured" in low or "shutting down" in low:
        return f"{name} abhi chal nahi raha."
    if reply and is_error_text(reply):
        return f"{name} ne ye error diya: {quote(reply, 200)}."
    return f"{name} se jawab nahi mila."


def label_backup(name: str, reason: str, answer: str) -> str:
    return f"⚠️ Backup ka jawab ({name} ka nahi): {reason}\n\n{answer}"


def label_document(name: str, answer: str) -> str:
    return f"ℹ️ Backup ka jawab ({name} ka nahi): safety ke liye documents {name} ko nahi diye jaate.\n\n{answer}"


def nobody_answered(reason: str, error: str = "") -> str:
    return f"⚠️ {reason} Backup model bhi jawab nahi de paya{f': {error}' if error else '.'}"


def label_late(name: str, question: str, answer: str) -> str:
    return f"📩 Late jawab ({name} ka), is sawaal ka: {quote(question)}\n\n{answer}"


class LateAnswer:
    """The main chat's answer to one question, if it comes after we stopped waiting for it."""

    def __init__(self, send: Callable[[str], None]) -> None:
        self._send = send
        self._lock = threading.Lock()
        self._text = ""
        self._backup_used = False
        self._done = False

    def arrived(self, text: str) -> None:
        with self._lock:
            if self._done:
                return
            if not self._backup_used:
                self._text = self._text or text
                return
            self._done = True
        self._send(text)

    def take_or_wait(self) -> str:
        """Call just before the backup is used: the real answer if it is here by now, else empty."""
        with self._lock:
            self._backup_used = True
            self._done = bool(self._text)
            return self._text

    def drop(self) -> None:
        with self._lock:
            self._done = True


def never_left_laptop(exc: BaseException) -> bool:
    """True only if the message cannot have reached Telegram, so sending again cannot repeat it."""
    cause = exc.__cause__ or exc
    if isinstance(cause, urllib.error.URLError) and not isinstance(cause, urllib.error.HTTPError):
        reason = cause.reason
        return isinstance(reason, socket.gaierror) or (
            isinstance(reason, OSError) and reason.errno in _OFFLINE_ERRNOS
        )
    return False


def send_when_online(send: Callable[[], object], stop: threading.Event) -> None:
    """Send once; try again only while the laptop is offline."""
    for delay in (*RETRY_DELAYS, None):
        try:
            send()
            return
        except Exception as exc:
            if delay is None or not never_left_laptop(exc) or stop.wait(delay):
                raise
