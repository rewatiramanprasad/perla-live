"""Hold Telegram messages that waited too long, instead of running them when the Mac wakes up.

Telegram keeps unread messages for up to 24 hours. A command that old may no longer be wanted, so it
is held in memory and the user is told once how to run it. Its number is Telegram's own message
number, so after a restart an old number can never point to a different message.
"""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from email.utils import format_datetime, parsedate_to_datetime
from typing import Any, Callable, Optional

from perla.gateway.remote_turns import quote
from perla.utils.logging_manager import redact_secrets

# `getUpdates` returns at most this many at once, so a full batch means that more are waiting
FULL_BATCH = 100
_MAX_HELD = 200
_MAX_CALL_SECONDS = 120.0
_SHOWN = 10

# Read-only commands whose answer is about now, so it does not matter when they were sent
_HARMLESS_RE = re.compile(
    r"^(?:/start|/help|/?jobs|/sessions|/travel|travel(?:\s+mode)?(?:\s+status)?|/travel\s+status)$",
    re.IGNORECASE,
)
_RUN_RE = re.compile(r"^(?:/)?purana\s+chalao(?:\s+#?(\d+))?$", re.IGNORECASE)


def http_date(epoch: float) -> str:
    return format_datetime(datetime.fromtimestamp(epoch, timezone.utc), usegmt=True)


def steady_seconds() -> float:
    """A clock that nobody can set and that, unlike `time.monotonic` on macOS, counts sleep too."""
    clock_id = getattr(time, "CLOCK_BOOTTIME", getattr(time, "CLOCK_MONOTONIC", None))
    return time.monotonic() if clock_id is None else time.clock_gettime(clock_id)


class ServerClock:
    """Telegram's time, taken from its last response, so a wrong laptop clock does not matter."""

    def __init__(
        self, *, wall: Callable[[], float] = time.time, steady: Callable[[], float] = steady_seconds
    ) -> None:
        self._wall = wall
        self.steady = steady
        self._ahead: Optional[float] = None

    def note(self, date_header: Optional[str], *, took: float = 0.0) -> None:
        if took > _MAX_CALL_SECONDS:  # the Mac slept during the call, so this time is long gone
            return
        try:
            self._ahead = parsedate_to_datetime(date_header or "").timestamp() - self.steady()
        except (TypeError, ValueError):
            pass

    def now(self) -> float:
        return self._wall() if self._ahead is None else self.steady() + self._ahead


def _ago(seconds: float) -> str:
    minutes = max(1, int(seconds // 60))
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m" if hours else f"{minutes}m"


def _describe(message: dict[str, Any]) -> str:
    if isinstance(message.get("text"), str) and message["text"].strip():
        return message["text"]
    caption = str(message.get("caption") or "").strip()
    if message.get("voice"):
        return "Voice note"
    if message.get("document"):
        document = message["document"]
        name = str(document.get("file_name") or "") if isinstance(document, dict) else ""
        return ": ".join(part for part in ("File", name, caption) if part)
    return f"Photo: {caption}" if caption else "Photo"


class HeldMessages:
    def __init__(self, *, max_age_seconds: float, clock: ServerClock) -> None:
        self.max_age_seconds = max_age_seconds
        self.clock = clock
        self._lock = threading.Lock()
        self._held: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._untold: list[int] = []

    def is_old(self, message: dict[str, Any]) -> bool:
        """True if this message must wait. A date that cannot be read counts as old."""
        sent_at = message.get("date")
        if sent_at is None:  # Telegram always sends it
            return False
        if not isinstance(sent_at, (int, float)) or isinstance(sent_at, bool):
            return True
        if self.clock.now() - sent_at <= self.max_age_seconds:
            return False
        text = message.get("text")
        return not (isinstance(text, str) and _HARMLESS_RE.match(text.strip(" .,!?")))

    def hold(self, update: dict[str, Any]) -> None:
        message = update["message"]
        number = message.get("message_id")
        if not isinstance(number, int):
            number = int(update.get("update_id") or 0)
        with self._lock:
            self._held[number] = update
            self._untold.append(number)
            while len(self._held) > _MAX_HELD:
                self._held.popitem(last=False)

    def _lines(self, numbers: list[int]) -> str:
        now = self.clock.now()
        lines = []
        for number in numbers[-_SHOWN:]:
            message = self._held[number]["message"]
            sent_at = message.get("date")
            age = f" ({_ago(now - sent_at)} pehle)" if isinstance(sent_at, (int, float)) else ""
            lines.append(f"• {number}: {quote(redact_secrets(_describe(message)), 80)}{age}")
        if len(numbers) > _SHOWN:
            lines.append(f"• aur {len(numbers) - _SHOWN} messages")
        return "\n".join(lines)

    def summary(self) -> str:
        """One message about everything held since the last one that was sent, or an empty string."""
        with self._lock:
            total = len(self._untold)
            numbers = [n for n in self._untold if n in self._held]
            if not numbers:
                return ""
            if total == 1:
                head = "⏸ Ye message purana tha, isliye maine chalaya nahi:"
            else:
                head = f"⏸ {total} purane messages maine chalaye nahi:"
            how = f"'purana chalao {numbers[-1]}' bhejo" + ("" if total == 1 else " (number badal sakte ho)")
            return f"{head}\n{self._lines(numbers)}\n\nChalana hai toh {how}. Nahi toh kuch mat karo."

    def told(self) -> None:
        """The summary reached the phone."""
        with self._lock:
            self._untold.clear()

    def take(self, text: str) -> Optional[tuple[Optional[dict[str, Any]], str]]:
        """Handle `purana chalao [number]`: (update to run, "") or (None, reply). None: some other text."""
        match = _RUN_RE.match((text or "").strip(" .,!?"))
        if match is None:
            return None
        with self._lock:
            if match.group(1):
                number = int(match.group(1))
                if number in self._held:
                    return (self._held.pop(number), "")
                return (
                    None,
                    f"Message {number} ab ruka hua nahi hai (ya toh chal chuka, ya Perla restart hui). "
                    "Chalana hai toh use dobara bhejo.",
                )
            if len(self._held) == 1:
                return (self._held.popitem()[1], "")
            if not self._held:
                return (None, "Koi purana message ruka hua nahi hai. Chalana hai toh use dobara bhejo.")
            return (None, f"Kaunsa? Number ke saath bhejo:\n{self._lines(list(self._held))}")
