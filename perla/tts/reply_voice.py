"""One reply, one voice: what happens when a voice engine fails while Perla is speaking.

Words that may already have been heard are never said again, and a reply that moved to a fallback
voice keeps it until the reply ends.
"""

from __future__ import annotations

import math
import re
import time
from typing import Any, Callable, Iterable, Iterator, Optional

import numpy as np

# Which voice a reply is using. A reply only ever moves to the right.
MAIN, EDGE, OFFLINE, SAY = "main", "edge", "offline", "say"
_ORDER = (MAIN, EDGE, OFFLINE, SAY)

# Engines do not say which word they reached. No voice here talks faster than this, so everything
# after `heard seconds x this` is certainly unheard. A few words may be lost, none is said twice.
_FASTEST_CHARS_PER_SECOND = 18.0
_PAUSE_WITHIN_CHARS = 40
_SHORTEST_REST_CHARS = 8

_PAUSE_RE = re.compile(r"[,;:.!?।]+\s+|\s+[—–-]\s+")
_FASTER_RATE_RE = re.compile(r"^\+(\d+(?:\.\d+)?)%$")

_ENGINE_NAMES = {
    "EdgeTTSEngine": "edge",
    "SarvamTTSEngine": "sarvam",
    "ChatterboxTTSEngine": "chatterbox",
    "Qwen3TTSEngine": "qwen3",
    "KokoroTTSEngine": "kokoro",
    "SherpaOfflineTTSEngine": "sherpa",
}


def engine_name(engine: Any) -> str:
    """Short engine name for the delay log."""
    return _ENGINE_NAMES.get(type(engine).__name__, "other")


def unheard_text(text: str, heard_seconds: float, rate: Optional[str] = None) -> str:
    """The end of `text` that cannot have been heard yet, starting at a pause or a whole word."""
    if heard_seconds <= 0.0:
        return text
    faster = _FASTER_RATE_RE.match(rate or "")
    speed = 1.0 + (float(faster.group(1)) / 100.0 if faster else 0.0)
    position = math.ceil(heard_seconds * _FASTEST_CHARS_PER_SECOND * speed)
    if position >= len(text):
        return ""
    pause = _PAUSE_RE.search(text, position)
    if pause is not None and pause.end() - position <= _PAUSE_WITHIN_CHARS:
        start = pause.end()
    else:
        start = text.find(" ", position) + 1
        if start == 0:
            return ""
    rest = text[start:].strip()
    return rest if len(rest) >= _SHORTEST_REST_CHARS else ""


class ReplyVoice:
    """Follows one reply: the voice it uses, and how much of the current piece was heard."""

    def __init__(self) -> None:
        self.using = MAIN
        self.engine = ""  # the normal voice, by name
        self.fallback = ""  # the voice that took over and was heard, by name
        self.error: Optional[Exception] = None
        self.first_sound_ts = 0.0  # when the first audio reached the sound device
        self._last_heard_voice = MAIN
        self._retry_left = True
        self._edge_voices: dict[int, Optional[str]] = {}
        self._text = ""
        self._then = ""
        self._rate: Optional[str] = None
        self._heard_seconds = 0.0

    def begin(self, text: str, then: str = "", *, rate: Optional[str] = None) -> None:
        """Start one piece of the reply; `then` is what still follows it."""
        self._text, self._then, self._rate = text, then, rate
        self._heard_seconds, self.error = 0.0, None

    def finished(self) -> None:
        """The current piece was said completely."""
        self._text = ""

    @property
    def left(self) -> str:
        """What still has to be said, without anything that may have been heard."""
        rest = unheard_text(self._text, self._heard_seconds, self._rate)
        return f"{rest} {self._then}".strip()

    def listen(
        self, engine: Any, chunks: Iterable[Any], cancelled: Callable[[], bool]
    ) -> Iterator[Any]:
        """Pass audio on to the player, counting what it took and keeping any engine error."""
        got_audio = False
        try:
            for item in chunks:
                samples, sample_rate = item if isinstance(item, tuple) else (item, 24000)
                size = int(np.asarray(samples).size)
                yield item
                # The player asks for more only after it took this chunk
                if size:
                    got_audio = True
                    self._heard_seconds += size / max(1, int(sample_rate or 24000))
                    self.spoke(engine_name(engine))
            if not got_audio and not cancelled() and re.search(r"\w", self._text):
                raise RuntimeError("the voice engine returned no audio")
        except Exception as exc:
            self.error = exc
            raise
        finally:
            close = getattr(chunks, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def sound_started(self) -> None:
        if not self.first_sound_ts:
            self.first_sound_ts = time.monotonic()

    def spoke(self, name: str) -> None:
        """Note that this voice was really heard."""
        self.sound_started()
        self._last_heard_voice = self.using
        if self.using != MAIN:
            self.fallback = name

    @property
    def heard(self) -> bool:
        """True once some of the current piece was played."""
        return self._heard_seconds > 0.0

    def attempts(self, text: str, engine: Any, *, to_edge: bool = False) -> Iterator[str]:
        """What the main voice should say: `text`, then once more only what a cut left over.

        The caller stops the loop when the text was spoken; coming back for more means it failed.
        """
        self.begin(text)
        if engine is None:
            self.fall_back(to_edge=False)
            return
        self.engine = engine_name(engine)
        while self.using == MAIN and text:
            yield text
            text = self.left
            if self.heard and self._retry_left:
                self._retry_left = False
                self.begin(text)
            else:
                self.fall_back(to_edge=to_edge)

    def fall_back(self, *, to_edge: bool) -> None:
        """Leave the main voice for the rest of this reply."""
        if self.using == MAIN:
            self.using = EDGE if to_edge else OFFLINE

    def next_voice(self) -> bool:
        """Move to the next fallback. False when there is none left."""
        position = _ORDER.index(self.using) + 1
        if position < len(_ORDER):
            self.using = _ORDER[position]
            return True
        # Nothing could speak this piece: let the next one start from the voice that last worked
        self.using = self._last_heard_voice
        return False

    def edge_voice(self, engine: Any, text: str) -> Optional[str]:
        """The one Edge voice for this reply, chosen from the first text it is asked about."""
        if id(engine) not in self._edge_voices:
            choose = getattr(engine, "choose_voice", None)
            voice = choose(text) if callable(choose) else None
            self._edge_voices[id(engine)] = voice if isinstance(voice, str) else None
        return self._edge_voices[id(engine)]
