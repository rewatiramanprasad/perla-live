"""One fixed speech recogniser for practice: English, neutral prompt, long answers in pieces.

The shared engine is never changed. Language and prompt are passed per call, so there is nothing to restore.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

NEUTRAL_PROMPT = "A person answers an interview question in English."
REPLY_PROMPT = "Haan. Nahi. Sahi suna. Galat suna. Stop practice. Practice band karo."
# The neutral prompt turns "bas itna hi" into "Just so", so control phrases get their own listen
COMMAND_PROMPT = (
    "Stop practice. English practice band karo. Bas itna hi. That's my answer. Question dobara bolo. Phir se bolo."
)

_FRAME_SECONDS = 0.03
_MAX_PIECE_SECONDS = 28.0
_LONG_PAUSE_SECONDS = 1.2
_KEEP_AROUND_SPEECH_SECONDS = 0.3
_LAST_WORDS_PAUSE_SECONDS = 0.4
_LAST_WORDS_MAX_SECONDS = 3.0


@dataclass(frozen=True)
class Transcript:
    text: str
    complete: bool = True  # False when some of the audio gave no usable text


def _voiced_frames(audio: np.ndarray, sample_rate: int) -> tuple[int, np.ndarray]:
    """Frame size, and the numbers of the frames with speech in them."""
    frame = max(1, int(_FRAME_SECONDS * sample_rate))
    count = len(audio) // frame
    if count == 0:
        return frame, np.zeros(0, dtype=np.intp)
    frames = audio[: count * frame].astype(np.float32).reshape(count, frame)
    level = np.sqrt(np.mean(frames**2, axis=1))
    loud = float(np.percentile(level, 95))
    limit = float(np.clip(np.percentile(level, 20) * 2.5, loud * 0.05, loud * 0.15))
    return frame, np.flatnonzero(level > limit)


def _speech_spans(audio: np.ndarray, sample_rate: int) -> list[tuple[int, int]]:
    """Sample ranges to keep: everything except the middle of long pauses."""
    frame, voiced = _voiced_frames(audio, sample_rate)
    if voiced.size == 0:
        return [(0, len(audio))]
    pad = int(_KEEP_AROUND_SPEECH_SECONDS * sample_rate)
    long_pause = _LONG_PAUSE_SECONDS * sample_rate
    spans: list[tuple[int, int]] = []
    start = 0 if voiced[0] * frame < long_pause else int(voiced[0]) * frame - pad
    for left, right in zip(voiced[:-1], voiced[1:]):
        if (right - left - 1) * frame >= long_pause:
            spans.append((start, (int(left) + 1) * frame + pad))
            start = int(right) * frame - pad
    end = (int(voiced[-1]) + 1) * frame
    spans.append((start, len(audio) if len(audio) - end < long_pause else end + pad))
    return spans


def _split_span(audio: np.ndarray, start: int, end: int, sample_rate: int) -> list[tuple[int, int]]:
    """Cut a span that is too long for one pass at its quietest moment."""
    limit = int(_MAX_PIECE_SECONDS * sample_rate)
    frame = max(1, int(0.2 * sample_rate))
    out: list[tuple[int, int]] = []
    while end - start > limit:
        window = audio[start + int(limit * 0.6) : start + limit].astype(np.float32)
        count = len(window) // frame
        level = np.mean(window[: count * frame].reshape(count, frame) ** 2, axis=1)
        cut = start + int(limit * 0.6) + int(np.argmin(level)) * frame + frame // 2
        out.append((start, cut))
        start = cut
    out.append((start, end))
    return out


def speech_pieces(audio: np.ndarray, sample_rate: int) -> list[np.ndarray]:
    """Shorten long pauses and split into pieces a recogniser can take in one pass."""
    audio = np.asarray(audio).reshape(-1)
    limit = _MAX_PIECE_SECONDS * sample_rate
    pieces: list[list[np.ndarray]] = [[]]
    size = 0
    for span in _speech_spans(audio, sample_rate):
        for start, end in _split_span(audio, *span, sample_rate):
            if pieces[-1] and size + end - start > limit:
                pieces.append([])
                size = 0
            pieces[-1].append(audio[start:end])
            size += end - start
    return [np.concatenate(p) for p in pieces if p]


class PracticeRecogniser:
    def __init__(self, name: str, transcribe: Callable[[np.ndarray, int, str], str]) -> None:
        self.name = name
        self._transcribe = transcribe

    @classmethod
    def from_engine(cls, stt: Any, preferred: str = "whisper") -> PracticeRecogniser:
        """Pick one engine out of Perla's recogniser and keep to it for the whole session."""
        apple = getattr(stt, "_transcribe_apple_oneshot", None)
        whisper = getattr(stt, "fallback", None) if apple is not None else stt
        if apple is not None and (whisper is None or (preferred == "apple" and stt.is_available)):
            return cls("apple", lambda audio, sr, _prompt: apple(audio, sample_rate=sr))
        return cls(
            "whisper",
            lambda audio, sr, prompt: whisper.transcribe(
                audio, sample_rate=sr, language="en", initial_prompt=prompt
            ),
        )

    def transcribe(self, audio: np.ndarray, sample_rate: int, *, reply: bool = False) -> Transcript:
        """`reply` is for short Hinglish replies such as "haan" or "nahi"."""
        prompt = REPLY_PROMPT if reply else NEUTRAL_PROMPT
        texts = [
            (self._transcribe(piece, sample_rate, prompt) or "").strip()
            for piece in speech_pieces(audio, sample_rate)
        ]
        return Transcript(" ".join(t for t in texts if t), all(texts))

    def last_words(self, audio: np.ndarray, sample_rate: int) -> tuple[str, int]:
        """What was said after the last pause, if it was short enough for a control phrase, and where it begins."""
        audio = np.asarray(audio).reshape(-1)
        frame, voiced = _voiced_frames(audio, sample_rate)
        if voiced.size == 0:
            return "", 0
        pauses = np.flatnonzero(np.diff(voiced) * frame > _LAST_WORDS_PAUSE_SECONDS * sample_rate)
        first = int(voiced[pauses[-1] + 1]) if pauses.size else int(voiced[0])
        end = (int(voiced[-1]) + 1) * frame
        if end - first * frame > _LAST_WORDS_MAX_SECONDS * sample_rate:
            return "", 0
        pad = int(_KEEP_AROUND_SPEECH_SECONDS * sample_rate)
        start = max(0, first * frame - pad)
        text = (self._transcribe(audio[start : end + pad], sample_rate, COMMAND_PROMPT) or "").strip()
        return text, start if pauses.size else 0
