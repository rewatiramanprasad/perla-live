"""One line per spoken reply in the latency log: route, voice, fallback and the two waits. Never any text."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from perla.brain.fast_agy_voice import FastVoiceResult
from perla.utils.latency import LatencyProfiler
from tests.test_capture_stall_recovery import _make_app as _make_listening_app
from tests.test_capture_stall_recovery import _StallableCapture
from tests.test_reply_voice import ALWAYS, ONE, TWO, _Rig, rig  # noqa: F401 - fixture

OLD_FIELDS = {"ts", "mode", "backend", "stt_ms", "llm_ms", "tts_first_ms", "total_ms"}


def _rows(rig: _Rig) -> list[dict[str, Any]]:  # noqa: F811
    return rig.app.profiler.read_recent()


@pytest.fixture
def ask(rig: _Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: F811
    """Ask by voice, then let Perla answer over the given route."""
    rig.app.profiler = LatencyProfiler(tmp_path / "latency.jsonl")
    monkeypatch.setattr("perla.live_pty.engine_name", lambda engine: getattr(engine, "name", "other"))
    monkeypatch.setattr("perla.tts.reply_voice.engine_name", lambda engine: getattr(engine, "name", "other"))

    def _ask(route: str, *clauses: str, by_voice: bool = True) -> None:
        app = rig.app
        app._turn_stt_ms = 320.0 if by_voice else None
        app._endpoint_wait_ms = 720.0
        app._turn_sent_ts = time.monotonic() - 1.5
        app._last_turn_route = "deep_coding" if route == "message" else "fast_voice"
        getattr(rig, route)(*clauses)

    return _ask


class TestReplyRow:
    @pytest.mark.parametrize("route, name", [("message", "deep_coding"), ("stream", "fast_voice")])
    def test_healthy_reply(self, rig: _Rig, ask: Any, route: str, name: str) -> None:  # noqa: F811
        ask(route, ONE, TWO)
        (row,) = _rows(rig)
        assert OLD_FIELDS <= set(row)
        assert (row["route"], row["engine"], row["fallback"]) == (name, "main", "none")
        assert row["endpoint_wait_ms"] == 720.0
        assert 1500.0 <= row["first_sound_ms"] < 20_000.0

    @pytest.mark.parametrize("route", ["message", "stream"])
    def test_fallback_later_in_the_reply_is_still_noted(self, rig: _Rig, ask: Any, route: str) -> None:  # noqa: F811
        rig.main.cuts = {TWO: list(ALWAYS)}
        ask(route, ONE, TWO)
        (row,) = _rows(rig)
        assert (row["engine"], row["fallback"]) == ("main", "offline")

    @pytest.mark.parametrize("route", ["message", "stream"])
    def test_interrupted_reply_is_logged_once(self, rig: _Rig, ask: Any, route: str) -> None:  # noqa: F811
        rig.ears.on_word = lambda word: rig.app.trigger_barge_in() if word == "loop" else None
        ask(route, ONE, TWO)
        assert len(_rows(rig)) == 1

    @pytest.mark.parametrize("route", ["message", "stream"])
    def test_no_text_is_written(self, rig: _Rig, ask: Any, route: str) -> None:  # noqa: F811
        rig.main.cuts = {"": list(ALWAYS)}
        ask(route, ONE, TWO)
        raw = rig.app.profiler.log_path.read_text(encoding="utf-8").lower()
        assert raw.count("\n") == 1
        assert not [word for word in f"{ONE} {TWO}".lower().split() if len(word) > 3 and word in raw]

    def test_typed_question_has_no_end_of_speech_wait(self, rig: _Rig, ask: Any) -> None:  # noqa: F811
        ask("message", ONE, by_voice=False)
        (row,) = _rows(rig)
        assert "endpoint_wait_ms" not in row and "stt_ms" not in row

    def test_announcement_is_not_a_reply(self, rig: _Rig, ask: Any) -> None:  # noqa: F811
        rig.app.profiler.log_path.unlink(missing_ok=True)
        rig.app._speak_text(ONE, record_latency=False)
        assert _rows(rig) == []

    def test_short_answer_that_ends_before_its_first_sound(self, rig: _Rig, ask: Any) -> None:  # noqa: F811
        """The model is often done before the voice starts; this row used to be lost."""
        app = rig.app

        class _Brain:
            def stream_turn(self, _prompt: str, *, on_clause: Any = None, **_kw: Any) -> FastVoiceResult:
                on_clause(ONE)
                return FastVoiceResult(text=ONE, ok=True, first_delta_ms=100.0, total_ms=200.0)

        app._turn_sent_ts, app._turn_stt_ms, app._endpoint_wait_ms = time.monotonic(), 300.0, 640.0
        assert app._run_fast_voice_turn("sawaal", "sawaal", stt_ms=300.0, background=False, brain_override=_Brain())
        rig.stream()
        (row,) = _rows(rig)
        assert (row["route"], row["endpoint_wait_ms"]) == ("fast_voice", 640.0)
        assert row["first_sound_ms"] >= 0.0


class TestEndOfSpeechWait:
    def test_recording_notes_the_silence_that_ended_it(self, tmp_path: Path) -> None:
        app = _make_listening_app(tmp_path, initial_timeout=2.0)
        capture = _StallableCapture(stalled=False)
        app.capture = capture  # type: ignore[assignment]

        def _talk() -> None:
            time.sleep(0.1)
            capture.push_chunks([np.full(1280, 5000, dtype=np.int16)] * 4 + [np.zeros(1280, dtype=np.int16)] * 12)

        threading.Thread(target=_talk, daemon=True).start()
        assert app._record_utterance(wait_timeout=2.0, silence_duration=0.4) is not None
        assert app._endpoint_wait_ms is not None and 300.0 <= app._endpoint_wait_ms <= 960.0


class TestExistingReaders:
    def test_old_and_new_rows_are_read_together(self, tmp_path: Path) -> None:
        log = LatencyProfiler(tmp_path / "latency.jsonl")
        log.record(stt_ms=100.0, llm_ms=200.0, tts_first_ms=300.0, total_ms=600.0)
        assert set(json.loads(log.log_path.read_text(encoding="utf-8"))) == OLD_FIELDS
        log.record(
            total_ms=800.0, route="fast_voice", engine="edge", fallback="none", endpoint_wait_ms=700.0, first_sound_ms=900.0
        )
        summary = log.summarize()
        assert summary["count"] == 2 and summary["total_ms"]["avg"] == 700.0
        assert summary["endpoint_wait_ms"]["avg"] == 700.0 and summary["first_sound_ms"]["max"] == 900.0
