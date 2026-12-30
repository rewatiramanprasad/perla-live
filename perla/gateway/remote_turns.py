"""Match each Telegram question to the CLI turn that answers it, even if the answer comes late.

`RemoteTurns` remembers the questions typed into `claude`/`agy`. A `TurnFollower` reads one chat's
transcript in order and hands the final text of a turn to the question that started it.
"""

from __future__ import annotations

import logging
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Optional

from perla.utils.logging_manager import log_event

logger = logging.getLogger(__name__)

TELEGRAM_TAG = "[Telegram]"

WAITING = "waiting"  # someone is waiting for the answer right now
LATE = "late"  # nobody waits any more, but the answer is still wanted
DROPPED = "dropped"  # cancelled: its answer must be thrown away, not given to another question
CLOSED = "closed"

_MAX_OPEN = 50
_MAX_AGE_SECONDS = 24 * 3600.0
# A transcript text at least this long may be the start of a longer question that the CLI cut short
_MIN_PREFIX = 40

_INCOMPLETE_NOTE = "(⚠️ Ye poora jawab nahi hai: kaam beech mein ruk gaya tha.)"


def quote(text: str, limit: int = 100) -> str:
    """Shorten a question so it can be named inside a message."""
    clean = " ".join((text or "").split())
    return f"“{clean if len(clean) <= limit else clean[:limit].rstrip() + '…'}”"


def _plain(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").split())


@dataclass(eq=False)
class RemoteQuestion:
    text: str
    on_late: Optional[Callable[[str], None]] = None
    state: str = WAITING
    reply: str = ""
    event: threading.Event = field(default_factory=threading.Event)
    asked_at: float = field(default_factory=time.monotonic)
    in_turn: bool = False


def _asked_in(prompt: str) -> list[str]:
    """Return every text that follows a [Telegram] tag. Perla always types a question on one line."""
    found: list[str] = []
    for line in (prompt or "").splitlines():
        parts = line.split(TELEGRAM_TAG)
        found.extend(_plain(part) for part in parts[1:])
        if len(parts) > 2:  # a question may itself contain the tag
            found.append(_plain(line.split(TELEGRAM_TAG, 1)[1]))
    return [text for text in found if text]


class RemoteTurns:
    """The Telegram questions that have been typed but not answered yet."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._open: list[RemoteQuestion] = []

    def ask(self, text: str, *, on_late: Optional[Callable[[str], None]] = None) -> RemoteQuestion:
        question = RemoteQuestion(text=text, on_late=on_late)
        with self._lock:
            oldest = question.asked_at - _MAX_AGE_SECONDS
            self._open = [q for q in self._open if q.asked_at >= oldest][-(_MAX_OPEN - 1):]
            self._open.append(question)
        return question

    def stop_waiting(self, question: RemoteQuestion, *, keep: bool = True) -> str:
        """End the wait. Returns the answer if it is already here; otherwise it may still come late."""
        with self._lock:
            if question.state == WAITING:
                question.state = LATE if keep and question.on_late is not None else DROPPED
            return question.reply

    def match(self, prompt: str) -> list[RemoteQuestion]:
        """Return the open questions named in one user record of the transcript."""
        order = {WAITING: 0, LATE: 1, DROPPED: 2}
        asked = _asked_in(prompt)
        matched: list[RemoteQuestion] = []
        with self._lock:
            # The same text can be open twice; prefer one that no turn has picked up yet
            waiting = sorted(self._open, key=lambda q: (q.in_turn, order.get(q.state, 3), q.asked_at))
            for text in asked:
                left = [q for q in waiting if q not in matched]
                same = [q for q in left if _plain(q.text) == text][:1]
                if not same:
                    cut = [
                        q
                        for q in left
                        if len(text) >= _MIN_PREFIX and _plain(q.text).startswith(text.rstrip("…."))
                    ]
                    same = cut if len(cut) == 1 else []
                matched.extend(same)
            for question in matched:
                question.in_turn = True
        if asked and not matched:
            log_event("telegram_turn_unmatched")
        return matched

    def is_open(self, prompt: str) -> bool:
        """True if this user record names a question that still has no answer."""
        asked = _asked_in(prompt)
        with self._lock:
            return any(_plain(q.text) in asked for q in self._open)

    def only_open(self) -> list[RemoteQuestion]:
        """Return the one question somebody waits for, or nothing if there is any doubt."""
        with self._lock:
            return list(self._open) if len(self._open) == 1 and self._open[0].state == WAITING else []

    def answer(self, questions: list[RemoteQuestion], text: str) -> None:
        """Give one turn's text to its questions, once. Empty text means the turn ended without an answer."""
        with self._lock:
            wanted = [q for q in questions if q in self._open and q.state in (WAITING, LATE)]
            self._open = [q for q in self._open if q not in questions]
            wanted.sort(key=lambda q: q.state != WAITING)
            was_late = bool(wanted) and wanted[0].state == LATE
            for question in wanted:
                question.state = CLOSED
            if wanted and text:
                others = " aur ".join(quote(q.text) for q in wanted[1:])
                note = f"\n\n(Isi mein tumhare is message ka jawab bhi hai: {others})" if others else ""
                text = wanted[0].reply = f"{text}{note}"
            for question in wanted:
                question.event.set()
        if was_late and text and wanted[0].on_late is not None:
            # Sending goes over the network, so it must not hold up the transcript reader
            threading.Thread(target=wanted[0].on_late, args=(text,), name="perla-tg-late", daemon=True).start()


class TurnFollower:
    """Follows one chat, record by record, and knows which question the current turn answers."""

    def __init__(self, turns: RemoteTurns, *, may_guess: bool = False) -> None:
        self._turns = turns
        self._may_guess = may_guess
        self._questions: list[RemoteQuestion] = []
        self._text = ""
        self._message_id = ""
        # True/False: whether the latest user turn came from Telegram. None: no user turn seen yet
        self.remote: Optional[bool] = None
        # What the latest user turn answered (a drill card or a practice turn), if anything
        self.answered: Optional[int | str] = None

    def start(self, prompt: str) -> None:
        """A new user turn. Whatever the turn before it left unfinished will not get any more text."""
        matched = self._turns.match(prompt) if TELEGRAM_TAG in prompt else []
        unfinished = [q for q in self._questions if q not in matched]
        if unfinished:
            self._turns.answer(unfinished, f"{self._text}\n\n{_INCOMPLETE_NOTE}" if self._text else "")
        self._questions, self._text, self._message_id = matched, "", ""
        self.remote = TELEGRAM_TAG in prompt

    def join(self, prompt: str) -> None:
        """A prompt typed while the CLI was busy: the running turn answers it too."""
        if TELEGRAM_TAG in prompt:
            self._questions += [q for q in self._turns.match(prompt) if q not in self._questions]

    def add(self, text: str, *, final: bool, message_id: str = "") -> bool:
        """Take reply text. True means it belongs to Telegram only, so it must not be spoken."""
        if self.remote is None and self._may_guess and not self._questions:
            self._questions = self._turns.only_open()
        for_telegram = self.remote is True or (self.remote is None and bool(self._questions))
        if self._questions:
            same_message = bool(message_id) and message_id == self._message_id
            self._text = f"{self._text}\n{text}" if same_message else text
            self._message_id = message_id
            if final:
                self.finish()
        return for_telegram

    def finish(self) -> None:
        """The turn is over: its last text is the answer."""
        if self._questions and self._text:
            self._turns.answer(self._questions, self._text)
            self._questions, self._text = [], ""
