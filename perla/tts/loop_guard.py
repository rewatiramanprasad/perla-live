"""Stops a neural voice that keeps repeating itself ("free free free") instead of ending.

It limits the damage; why the model misses its end is not known for certain.
"""

from __future__ import annotations

import logging
import re
from contextlib import closing
from typing import Callable, Iterator

import numpy as np

logger = logging.getLogger(__name__)

Chunks = Iterator[tuple[np.ndarray, int]]

# How long each character takes to say, counted in plain letters
_WEIGHTS = (
    (re.compile(r"\b[A-Z]{2,}\b"), 4.0),  # spelled out: "API"
    (re.compile(r"[0-9\u0966-\u096f]"), 5.0),  # "7" is "seven"
    (re.compile(r"[₹$€£%&@#+=<>/*^~|°]"), 7.0),
    (re.compile(r"[.,;:!?…।\n—–]"), 3.0),
    (re.compile(r"[\u0900-\u097f]"), 1.4),
)
_START_SECONDS = 1.5
_SLOWEST_LETTERS_PER_SECOND = 8.0  # normal speech has 12 to 15
_WAIT_FOR_WHOLE_CLIP_SECONDS = 4.0


def longest_speech_seconds(text: str) -> float:
    """Longer than anybody would need to say `text`, pauses included."""
    rest, letters = (text or "").strip(), 0.0
    for pattern, weight in _WEIGHTS:
        letters += weight * sum(len(found) for found in pattern.findall(rest))
        rest = pattern.sub("", rest)
    return _START_SECONDS + (letters + len(rest)) / _SLOWEST_LETTERS_PER_SECOND


def _cut_at(chunks: Chunks, limit: float) -> Chunks:
    left = limit
    with closing(chunks):  # type: ignore[type-var]
        for samples, sample_rate in chunks:
            room = int(left * sample_rate)
            if samples.size > room:
                logger.warning("Voice ran past the %.1f s its text can take; cut there", limit)
                if room > 0:
                    yield samples[:room], sample_rate
                return
            yield samples, sample_rate
            left -= samples.size / sample_rate


def guard(generate: Callable[[], Chunks], text: str, cancelled: Callable[[], bool]) -> Chunks:
    """Play `generate()` but never longer than `text` can take.

    Loops mostly hit very short texts. Those are made completely first, and made once more if the
    first try ran too long. Longer texts start playing at once, so for them there is only the cut.
    """
    limit = longest_speech_seconds(text)
    if limit > _WAIT_FOR_WHOLE_CLIP_SECONDS:
        yield from _cut_at(generate(), limit)
        return
    clip: list[tuple[np.ndarray, int]] = []
    for attempt in (1, 2):
        clip, seconds = [], 0.0
        with closing(generate()) as chunks:  # type: ignore[type-var]
            for samples, sample_rate in chunks:
                clip.append((samples, sample_rate))
                seconds += samples.size / sample_rate
                if seconds > limit or cancelled():
                    break
        if cancelled():
            return
        if seconds <= limit:
            break
        logger.warning("Voice made over %.1f s for %d characters (try %d)", limit, len(text), attempt)
    yield from _cut_at((chunk for chunk in clip), limit)
