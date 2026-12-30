"""A voice that keeps repeating itself is cut, and very short replies get one more try."""

from __future__ import annotations

import threading
import types
from typing import Any

import numpy as np
import pytest

from perla.tts.loop_guard import guard, longest_speech_seconds
from perla.tts.qwen3_tts import Qwen3TTSEngine
from perla.tts.voice_check import SENTENCES

RATE = 24000


class _Voice:
    """Each take lasts the given number of seconds, in chunks of 0.1 s."""

    def __init__(self, *takes: float) -> None:
        self.takes, self.asked, self.closed = list(takes), 0, 0

    def __call__(self):
        seconds = self.takes[min(self.asked, len(self.takes) - 1)]
        self.asked += 1
        try:
            for _ in range(round(seconds * 10)):
                yield np.full(RATE // 10, 0.1 * self.asked, dtype=np.float32), RATE
        finally:
            self.closed += 1


def _play(voice: _Voice, text: str, cancelled: Any = lambda: False) -> tuple[float, float]:
    """Seconds heard, and the number of the take they came from."""
    chunks = [samples for samples, _rate in guard(voice, text, cancelled)]
    heard = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
    return heard.size / RATE, round(float(heard[-1]) * 10)


class TestGuard:
    @pytest.mark.parametrize("text", ["Free.", "The server is free right now and ready to run your training job."])
    def test_normal_clip_is_not_touched(self, text: str) -> None:
        voice = _Voice(len(text) / 12.0)
        assert _play(voice, text)[0] == pytest.approx(len(text) / 12.0, abs=0.1)
        assert (voice.asked, voice.closed) == (1, 1)

    def test_loop_on_a_short_word_is_never_heard_when_the_second_try_is_good(self) -> None:
        voice = _Voice(30.0, 0.6)
        assert _play(voice, "Free.") == (pytest.approx(0.6), 2)
        assert (voice.asked, voice.closed) == (2, 2)

    def test_only_one_more_try_then_it_moves_on(self) -> None:
        voice = _Voice(30.0)
        assert _play(voice, "Free.") == (pytest.approx(longest_speech_seconds("Free."), abs=0.01), 2)
        assert (voice.asked, voice.closed) == (2, 2)

    def test_longer_text_starts_at_once_and_is_only_cut(self) -> None:
        text = "The server is free right now and ready to run your training job."
        voice = _Voice(60.0)
        assert _play(voice, text) == (pytest.approx(longest_speech_seconds(text), abs=0.01), 1)
        assert (voice.asked, voice.closed) == (1, 1), "words that were heard must not be said again"

    def test_interruption_during_a_short_clip(self) -> None:
        voice = _Voice(30.0)
        assert _play(voice, "Free.", cancelled=lambda: True)[0] < 0.01
        assert (voice.asked, voice.closed) == (1, 1)

    @pytest.mark.parametrize("sentence", SENTENCES)
    def test_limit_leaves_room_for_slow_speech(self, sentence: str) -> None:
        assert longest_speech_seconds(sentence) >= 1.4 * len(sentence) / 13.0

    @pytest.mark.parametrize("text, spoken", [("API", 1.2), ("₹1,23,456", 3.5), ("17:45", 1.8), ("9876543210", 4.5), ("मुझे बुखार है", 1.4), ("", 0)])
    def test_limit_for_text_that_is_longer_when_spoken(self, text: str, spoken: float) -> None:
        assert longest_speech_seconds(text) >= 1.4 * spoken


class TestQwen3:
    def test_looping_model_is_asked_twice_and_released(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("perla.tts.qwen3_tts.clear_mlx_cache", lambda: None)
        voice = _Voice(30.0, 0.5)

        class _Model:
            sample_rate = RATE

            def generate(self, **_kw: Any):
                for samples, rate in voice():
                    yield types.SimpleNamespace(audio=samples, sample_rate=rate)

        engine = Qwen3TTSEngine()
        engine._model = _Model()
        heard = sum(samples.size for samples, _rate in engine.synthesize_stream("Free.", cancel_event=threading.Event()))
        assert heard / RATE == pytest.approx(0.5)
        assert voice.asked == 2 and engine._active_gen is None
