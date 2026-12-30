"""The voice check makes and times fixed sentences, and never plays or starts anything by itself."""

from __future__ import annotations

import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from perla.tts import voice_check
from perla.tts.voice_check import SENTENCES, main

RATE = 24000


class _Voice:
    def __init__(self) -> None:
        self.asked: list[str] = []
        self.closed = False

    def synthesize_stream(self, text: str):
        self.asked.append(text)
        if text == "Haan.":
            raise RuntimeError("secret detail")
        seconds = {"Free.": 20.0, "Theek hai.": 0.05, "Ho gaya!": 0.0}.get(text, len(text) / 13.0)
        yield np.full(int(seconds * RATE), 0.2, dtype=np.float32), RATE

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def voice(monkeypatch: pytest.MonkeyPatch) -> _Voice:
    voice = _Voice()
    monkeypatch.setattr(voice_check, "load_engine", lambda _name: voice)
    monkeypatch.setitem(sys.modules, "sounddevice", None)  # any attempt to play would fail
    return voice


def test_sentence_set() -> None:
    assert 30 <= len(SENTENCES) <= 40
    assert len(set(SENTENCES)) == len(SENTENCES)


def test_makes_every_sentence_and_flags_the_bad_ones(voice: _Voice, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 1
    assert voice.asked == list(SENTENCES) and voice.closed
    out = capsys.readouterr().out
    lines = {int(line.split()[0]): line for line in out.splitlines() if line[:3].strip().isdigit() and " of " not in line}
    assert "too long" in lines[SENTENCES.index("Free.") + 1]
    assert "failed: RuntimeError" in lines[SENTENCES.index("Haan.") + 1] and "secret" not in out
    assert "too short" in lines[SENTENCES.index("Theek hai.") + 1]
    assert "no sound" in lines[SENTENCES.index("Ho gaya!") + 1]
    assert f"{len(SENTENCES) - 4} of {len(SENTENCES)} ok" in out


def test_clips_can_be_kept_for_listening(voice: _Voice, tmp_path: Path) -> None:
    assert main(["--only", "1,3", "--out", str(tmp_path / "clips")]) == 0
    assert sorted(path.name for path in (tmp_path / "clips").iterdir()) == ["01.wav", "03.wav"]
    with wave.open(str(tmp_path / "clips" / "01.wav")) as clip:
        assert clip.getframerate() == RATE and clip.getnframes() == int(len(SENTENCES[0]) / 13.0 * RATE)


@pytest.mark.parametrize("only", ["0", "999", "abc"])
def test_wrong_number(voice: _Voice, only: str) -> None:
    with pytest.raises(SystemExit):
        main(["--only", only])
    assert voice.asked == []


def test_voice_that_cannot_load(voice: _Voice, capsys: pytest.CaptureFixture[str]) -> None:
    def _load() -> Any:
        raise RuntimeError("no model")

    voice.load = _load  # type: ignore[attr-defined]
    assert main([]) == 2
    assert voice.asked == [] and voice.closed


@pytest.mark.parametrize("name, kind", [("edge", "EdgeTTSEngine"), ("kokoro", "KokoroTTSEngine"), ("macos", "NoneType")])
def test_uses_the_voice_from_the_settings(name: str, kind: str) -> None:
    engine = voice_check.load_engine(name)
    assert type(engine).__name__ == kind
    if hasattr(engine, "close"):
        engine.close()
