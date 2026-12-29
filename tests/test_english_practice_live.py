"""English practice inside the live app, with a scripted microphone, recogniser and AI."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import deque
from contextlib import closing
from pathlib import Path
from typing import Any, Callable
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

from perla.brain.fast_agy_voice import FastVoiceResult
from perla.config import load_config
from perla.english.session import Phase
from perla.live_pty import PerlaLivePTY, is_self_echo
from perla.proactive.gates import evaluate_proactive_gate
from perla.stt.apple_speech import AppleSpeechSTTEngine
from perla.stt.whisper_mlx import WhisperMLXEngine
from tests.test_resumed_chat import (  # noqa: F401 - fixtures
    _wait,
    brain_dir,
    chats,
    held,
    live_app,
    sessions,
)

CHUNK = 1280  # 80 ms
ANSWER = "In my last project I work on a payment service and yesterday I go to office for fix the bug."
POINT = {
    "heard": "yesterday I go to office",
    "target": "yesterday I went to the office",
    "type": "tense",
    "why": "Kal ki baat hai, isliye went.",
}
WITH_POINT = f"Result bhi batao. [ENGLISH_EVAL: {json.dumps({'language': [POINT]})}]"
NO_POINT = 'Result bhi batao. [ENGLISH_EVAL: {"language": []}]'


class _Whisper(WhisperMLXEngine):
    """Real engine settings, scripted text: every utterance has its own loudness."""

    def __init__(self) -> None:
        super().__init__(language=None, initial_prompt="Hey Perla, code check kar do")
        self.texts: dict[int, str] = {}
        self.calls: list[dict[str, Any]] = []
        self.error: Exception | None = None

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000, fast_wake: bool = False, **kw: Any) -> str:
        if self.error is not None:
            raise self.error
        self.calls.append(kw)
        return self.texts.get(int(np.max(np.abs(audio))), "")


class _Mic:
    """Plays what the test says, and nothing at all in between."""

    is_running = True
    using_hardware_aec = True

    def __init__(self, whisper: _Whisper) -> None:
        self._whisper = whisper
        self._chunks: deque[np.ndarray] = deque()
        self._level = 5000

    def say(self, text: str, *, seconds: float = 0.8, then_quiet: float = 8.0) -> np.ndarray:
        self._level += 10
        self._whisper.texts[self._level] = text
        loud = [np.full(CHUNK, self._level, dtype=np.int16)] * int(seconds / 0.08)
        self._chunks.extend(loud + [np.zeros(CHUNK, dtype=np.int16)] * int(then_quiet / 0.08))
        return np.concatenate(loud)

    def quiet(self, seconds: float) -> None:
        self._chunks.extend([np.zeros(CHUNK, dtype=np.int16)] * int(seconds / 0.08))

    def read_chunk(self) -> np.ndarray | None:
        return self._chunks.popleft() if self._chunks else None

    def is_stalled(self, max_silence_seconds: float = 2.0) -> bool:
        return False

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def restart(self) -> None: ...
    def drain(self) -> None: ...
    def drain_keep_tail(self, _n: int) -> None: ...


class _Brain:
    """Stands in for the `agy` worker bound to the pinned study chat."""

    replies: deque[str | None]
    created: list["_Brain"]

    def __init__(self, *, model: str = "", conversation_id: str | None = None) -> None:
        self.conversation_id = conversation_id
        self.prompts: list[str] = []
        self.created.append(self)

    def stream_turn(self, prompt: str, *, voice_mode: str = "normal", cancel_event=None, **_kw: Any):
        self.prompts.append(prompt)
        reply = self.replies.popleft() if self.replies else NO_POINT
        if reply is None:
            return FastVoiceResult(text="", ok=False, fallback_to_pty=True, error="agy not signed in")
        if reply == "wait":
            cancel_event.wait(5)
            return FastVoiceResult(text=WITH_POINT, ok=False, cancelled=True)
        return FastVoiceResult(text=reply, ok=True, conversation_id=self.conversation_id)

    def close(self) -> None: ...


class _Rig:
    def __init__(self, app: PerlaLivePTY, mic: _Mic, whisper: _Whisper, brain: type[_Brain]) -> None:
        self.app, self.mic, self.whisper, self.brain = app, mic, whisper, brain
        self.spoken: list[str] = []
        self.main_chat: list[str] = []
        self._thread: threading.Thread | None = None

    @property
    def practice(self):
        return self.app.english

    @property
    def phase(self) -> Phase | None:
        with self.practice._lock:
            session = self.practice.session
            return session.phase if session is not None else None

    @property
    def attempt(self) -> int:
        with self.practice._lock:
            return self.practice.session.attempt if self.practice.session is not None else 0

    @property
    def ended(self) -> bool:
        """Ending also restores the mode and says so, all under one lock."""
        with self.practice._lock:
            return not self.practice.active

    def start(self) -> None:
        """Start practice and the real voice loop."""
        assert self.app._handle_quick_command("English practice") is True
        self._thread = threading.Thread(target=self.app._voice_worker, daemon=True)
        self._thread.start()

    def user(self, text: str, then: Callable[[], Any], **kw: Any) -> None:
        self.mic.say(text, **kw)
        assert _wait(then), f"after {text!r}: phase={self.phase} spoken={self.spoken[-2:]}"

    def silence(self) -> None:
        """Let a minute pass, in chunks and on the clock."""
        assert _wait(lambda: self.practice._quiet_since is not None)
        self.practice._quiet_since -= 61
        self.mic.quiet(61)

    def rows(self, sql: str) -> list[tuple]:
        with closing(sqlite3.connect(str(Path(self.app.config.mentor.db_path)))) as conn:
            return conn.execute(sql).fetchall()

    def reach(self, phase: Phase) -> None:
        if phase is Phase.ANSWER:
            return
        self.brain.replies.append("wait" if phase is Phase.EVALUATING else WITH_POINT)
        self.user(ANSWER, lambda: self.phase in (Phase.EVALUATING, Phase.CONFIRM))
        if phase is not Phase.EVALUATING:
            assert _wait(lambda: self.phase is Phase.CONFIRM)
        if phase is Phase.FIX:
            self.user("haan", lambda: self.phase is Phase.FIX)

    def close(self) -> None:
        self.app._stop_event.set()
        self.practice.stop("stopped", speak=False)
        if self._thread is not None:
            self._thread.join(timeout=3)
            assert not self._thread.is_alive()
        self.app._cancel_hud_reset_timer()
        self.app.dictation.close()


@pytest.fixture(params=["agy", "claude"])
def rig(request, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "ui": {"enabled": False},
                "conversation": {"vad_enabled": False, "silence_threshold": 0.02},
                "stt": {"smart_turn_enabled": False},
                "memory": {"enabled": False},
                "mentor": {"enabled": False, "db_path": str(tmp_path / "mentor.db")},
                "orchestrator": {"enabled": False},
                "english_practice": {"recordings_dir": str(tmp_path / "wavs")},
            }
        ),
        encoding="utf-8",
    )
    app = PerlaLivePTY(load_config(str(cfg_path)), tmp_path, backend=request.param, config_path=cfg_path)
    app.playback = MagicMock(is_playing=False)
    app.hud = MagicMock()
    app.cues = MagicMock()
    whisper = _Whisper()
    app.stt = AppleSpeechSTTEngine(fallback=whisper)
    app.stt._available = False
    mic = _Mic(whisper)
    app.capture = mic
    brain = type("Brain", (_Brain,), {"replies": deque(), "created": []})
    rig = _Rig(app, mic, whisper, brain)

    pinned = tmp_path / "pinned_sessions.json"
    entry = {"kind": "agy", "session_id": "study-chat", "title": "study", "category": "study"}
    pinned.write_text(json.dumps({"version": 1, "pinned": [entry]}), encoding="utf-8")
    app._pinned_sessions_path = pinned
    monkeypatch.setattr("perla.live_pty.FastAgyVoiceBrain", brain)
    monkeypatch.setattr(app, "_can_start_agy_voice_brain", lambda: True)
    monkeypatch.setattr(app, "_has_active_pty", lambda: True)
    monkeypatch.setattr(app, "_inject_prompt", lambda prompt, **_kw: rig.main_chat.append(prompt))

    def _enqueue(text: str, **_kw: Any) -> None:
        app._last_spoken_text = text
        app._last_spoken_at = time.monotonic()
        rig.spoken.append(text)

    monkeypatch.setattr(app, "_enqueue_speech", _enqueue)
    yield rig
    rig.close()


one_backend = pytest.mark.parametrize("rig", ["claude"], indirect=True)


class TestFullSession:
    def test_whole_session_by_voice(self, rig: _Rig) -> None:
        rig.brain.replies.extend([WITH_POINT, NO_POINT, "Bas itna. [ENGLISH_EVAL: {broken", WITH_POINT])
        rig.start()
        first_question = rig.practice.session.question
        assert first_question in rig.spoken[0]
        assert rig.app.modes.name == "english"

        rig.user(ANSWER, lambda: rig.phase is Phase.CONFIRM)
        assert 'Maine ye suna: "yesterday I go to office". Sahi suna?' in rig.spoken[-1]
        assert "went" not in rig.spoken[-1]
        # These words are all in Perla's own last sentence, but must not be dropped as an echo
        rig.user("sahi suna", lambda: rig.phase is Phase.FIX)
        rig.user("yesterday I went to the office", lambda: rig.attempt == 2)
        assert "ab maine sahi suna" in rig.spoken[-1]

        rig.user(ANSWER, lambda: rig.attempt == 3)
        assert "maine koi galti nahi pakdi" in rig.spoken[-1]
        rig.user(ANSWER, lambda: rig.attempt == 4)
        assert "theek se nahi aaya" in rig.spoken[-1]
        assert "ENGLISH_EVAL" not in " ".join(rig.spoken)
        assert first_question not in rig.spoken[-1]

        rig.user(ANSWER, lambda: rig.phase is Phase.CONFIRM)
        rig.user("nahi", lambda: rig.ended)
        assert rig.app.modes.name == "normal"
        assert "poori ho gayi" in rig.spoken[-1]

        # Everything went to the pinned study chat, one line each, and nothing to the main chat
        (brain,) = rig.brain.created
        assert brain.conversation_id == "study-chat"
        assert len(brain.prompts) == 4 and not any("\n" in p for p in brain.prompts)
        assert rig.main_chat == []
        assert rig.rows("SELECT heard, self_fixed FROM english_errors") == [(POINT["heard"], 1)]
        assert rig.rows("SELECT end_reason, backend FROM english_sessions") == [("completed", rig.app.backend)]

    def test_all_speech_goes_through_one_english_recogniser(self, rig: _Rig) -> None:
        rig.start()
        rig.user(ANSWER, lambda: rig.attempt == 2)
        assert rig.whisper.calls and all(c["language"] == "en" for c in rig.whisper.calls)
        assert not any("Perla" in c["initial_prompt"] for c in rig.whisper.calls)
        rig.user("stop practice", lambda: rig.ended)
        rig.app._transcribe_utterance(np.full(CHUNK, 5000, dtype=np.int16), 16000)
        assert not rig.whisper.calls[-1].get("language") and not rig.whisper.calls[-1].get("initial_prompt")
        assert (rig.whisper.language, rig.whisper.initial_prompt) == (None, "Hey Perla, code check kar do")


class TestRouting:
    def test_failed_study_chat_falls_back_to_the_main_chat(self, rig: _Rig) -> None:
        rig.brain.replies.append(None)
        rig.start()
        rig.user(ANSWER, lambda: rig.main_chat)
        assert rig.main_chat[0].startswith("[English Practice #")
        rig.app._speak_turn_reply(WITH_POINT, rig.practice.session.turn_id, is_final=True)
        assert rig.phase is Phase.CONFIRM

    @one_backend
    def test_without_a_pinned_study_chat_claude_uses_the_main_chat(self, rig: _Rig) -> None:
        rig.app._pinned_sessions_path.unlink()
        rig.start()
        rig.user(ANSWER, lambda: rig.main_chat)
        assert rig.brain.created == []

    def test_no_chat_at_all_is_said_aloud(self, rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
        rig.brain.replies.append(None)
        monkeypatch.setattr(rig.app, "_has_active_pty", lambda: False)
        rig.start()
        rig.user(ANSWER, lambda: rig.attempt == 2)
        assert "feedback nahi aaya" in rig.spoken[-1]

    def test_silent_ai_does_not_hold_the_session(self, rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("perla.english.live.REPLY_TIMEOUT_SECONDS", 0.3)
        rig.brain.replies.append("wait")
        rig.start()
        rig.user(ANSWER, lambda: rig.attempt == 2)
        assert "feedback nahi aaya" in rig.spoken[-1]

    def test_main_chat_reply_is_read_from_the_transcript(self, live_app) -> None:  # noqa: F811
        app, chat, spoken = live_app
        assert app._handle_quick_command("English practice")
        session = app.english.session
        session.hear_answer(ANSWER)
        chat.user(session.brief)
        chat.interim("Ek second, dekh rahi hoon.")
        chat.reply(WITH_POINT)
        assert _wait(lambda: session.phase is Phase.CONFIRM)
        said = " ".join(spoken)
        assert POINT["heard"] in said
        assert "Ek second, dekh" not in said and "ENGLISH_EVAL" not in said

        app.english.stop("stopped")
        before = len(spoken)
        chat.user(session.brief)
        chat.reply(WITH_POINT)
        chat.user("hello")
        chat.reply("Haan bolo.")
        assert _wait(lambda: len(spoken) > before)
        assert spoken[before:] == ["Haan bolo."]

    @one_backend
    def test_other_main_chat_replies_wait_until_practice_ends(self, rig: _Rig) -> None:
        rig.start()
        rig.app._inflight_query, rig.app._inflight_ts = "build karo", time.monotonic()
        rig.app._inflight_answered = False
        rig.app._speak_turn_reply("Build ho gaya.", None, is_final=True)
        assert "Build ho gaya." not in rig.spoken and not rig.app._has_inflight_query()
        rig.practice.stop("stopped")
        assert "main chat" in rig.spoken[-1].lower()
        rig.app._speak_turn_reply("Aur kuch?", None, is_final=True)
        assert rig.spoken[-1] == "Aur kuch?"


class TestClosingPhrase:
    @one_backend
    def test_closing_phrase_is_not_part_of_the_answer(self, rig: _Rig, tmp_path: Path) -> None:
        rig.start()
        rig.mic.say(ANSWER, then_quiet=1)
        rig.user("Bas itna hi.", lambda: rig.attempt == 2)
        assert rig.rows("SELECT transcript FROM english_attempts") == [(ANSWER,)]

    @one_backend
    def test_closing_phrase_alone_asks_for_a_real_answer(self, rig: _Rig) -> None:
        rig.start()
        rig.user("that's my answer", lambda: "chhota" in rig.spoken[-1])
        assert rig.attempt == 1

    @one_backend
    def test_push_to_talk_without_a_word_is_not_called_too_short(self, rig: _Rig) -> None:
        rig.practice.start()
        rig.practice._heard(Phase.ANSWER, np.zeros(16000, dtype=np.int16), released=True, interrupted_perla=False)
        assert "sunai nahi diya" in rig.spoken[-1]

    @one_backend
    def test_repeat_question(self, rig: _Rig) -> None:
        rig.start()
        rig.user("question dobara bolo", lambda: len(rig.spoken) == 2)
        assert rig.practice.session.question in rig.spoken[-1] and rig.phase is Phase.ANSWER


class TestCallingPerlaByName:
    @one_backend
    def test_answer_that_starts_with_the_wake_phrase_counts(self, rig: _Rig) -> None:
        rig.start()
        rig.user(f"Hey Perla, {ANSWER}", lambda: rig.attempt == 2)
        ((transcript,),) = rig.rows("SELECT transcript FROM english_attempts")
        assert transcript == ANSWER

    @one_backend
    def test_yes_with_the_wake_phrase_counts(self, rig: _Rig) -> None:
        rig.start()
        rig.reach(Phase.CONFIRM)
        rig.user("Hey Perla, haan", lambda: rig.phase is Phase.FIX)

    @one_backend
    def test_another_command_explains_how_to_get_out(self, rig: _Rig) -> None:
        rig.start()
        rig.user("Hey Perla, Chrome kholo", lambda: "stop practice" in rig.spoken[-1] and len(rig.spoken) == 2)
        assert rig.practice.active


class TestStopping:
    @pytest.mark.parametrize("phase", [Phase.ANSWER, Phase.EVALUATING, Phase.CONFIRM, Phase.FIX])
    @pytest.mark.parametrize("phrase", ["stop practice", "english practice band karo"])
    def test_stop_by_voice_at_every_stage(self, rig: _Rig, phase: Phase, phrase: str) -> None:
        rig.start()
        rig.reach(phase)
        assert rig.phase is phase
        rig.user(phrase, lambda: rig.ended, then_quiet=8.0)
        assert rig.app.modes.name == "normal"
        assert "band kar di" in rig.spoken[-1]
        count = len(rig.spoken)
        time.sleep(0.1)
        assert len(rig.spoken) == count  # a late reply is not spoken
        assert rig.rows("SELECT end_reason FROM english_sessions") == [("stopped",)]

    @one_backend
    def test_stop_at_the_end_of_an_answer(self, rig: _Rig) -> None:
        rig.start()
        rig.user(f"{ANSWER} Stop practice.", lambda: rig.ended)
        assert rig.rows("SELECT * FROM english_attempts") == []

    @one_backend
    def test_stop_after_a_pause_in_an_answer(self, rig: _Rig) -> None:
        rig.start()
        rig.mic.say(ANSWER, then_quiet=1)
        rig.user("practice band karo", lambda: rig.ended)
        assert rig.rows("SELECT * FROM english_attempts") == []

    @one_backend
    def test_an_answer_that_ends_with_the_word_stop_goes_on(self, rig: _Rig, monkeypatch) -> None:
        def _transcribe(audio: np.ndarray, **_kw: Any) -> str:
            return "stop" if len(audio) < 2 * 16000 else f"{ANSWER} Then the errors did stop"

        monkeypatch.setattr(rig.whisper, "transcribe", _transcribe)
        rig.start()
        rig.mic.say(ANSWER, then_quiet=1)
        rig.user("stop", lambda: rig.attempt == 2)

    @one_backend
    def test_silence_alone_ends_the_mode(self, rig: _Rig) -> None:
        rig.start()
        rig.silence()
        assert _wait(lambda: "ready" in rig.spoken[-1])
        rig.silence()
        assert _wait(lambda: rig.ended)
        assert rig.app.modes.name == "normal"

    @one_backend
    @pytest.mark.parametrize(
        "action",
        [
            lambda app: app.toggle_mute(True),
            lambda app: app.trigger_stop_now(),
            lambda app: app.set_voice_mode("brief"),
        ],
        ids=["mute", "stop-now", "other-mode"],
    )
    def test_other_ways_out(self, rig: _Rig, action: Callable[[PerlaLivePTY], None]) -> None:
        rig.start()
        action(rig.app)
        assert not rig.practice.active
        assert rig.app.modes.name in ("normal", "brief")
        assert rig.practice.listen_once() is False

    @one_backend
    def test_mode_command_inside_practice(self, rig: _Rig) -> None:
        rig.start()
        rig.user("study mode on", lambda: rig.app.modes.name == "study")
        assert not rig.practice.active

    @one_backend
    @pytest.mark.parametrize(("before", "after"), [("study", "study"), ("focus", "focus"), ("drill", "normal")])
    def test_previous_mode_comes_back(self, rig: _Rig, before: str, after: str) -> None:
        rig.app.set_voice_mode(before, announce=False)
        rig.start()
        assert rig.app.modes.name == "english"
        rig.user("stop practice", lambda: rig.ended)
        assert rig.app.modes.name == after

    def test_error_ends_practice_and_restores_everything(self, rig: _Rig) -> None:
        rig.start()
        rig.whisper.error = RuntimeError("model crashed")
        rig.user(ANSWER, lambda: rig.ended)
        assert "dikkat" in rig.spoken[-1]
        assert rig.app.modes.name == "normal"
        assert (rig.whisper.language, rig.whisper.initial_prompt) == (None, "Hey Perla, code check kar do")

    @one_backend
    def test_error_while_starting_does_not_leave_the_mode_on(self, rig: _Rig, monkeypatch) -> None:
        monkeypatch.setattr("perla.english.session.pick_questions", MagicMock(side_effect=RuntimeError("x")))
        assert rig.app._handle_quick_command("English practice")
        assert not rig.practice.active and rig.app.modes.name == "normal"
        assert "dikkat" in rig.spoken[-1]


class TestListening:
    """The real recorder, one call at a time, without the voice loop."""

    def _record(self, rig: _Rig) -> np.ndarray | None:
        heard: list[np.ndarray] = []
        original = rig.practice._heard
        rig.practice._heard = lambda phase, audio, **kw: heard.append(audio)
        try:
            for _ in range(3):
                if not heard:
                    rig.practice.listen_once()
        finally:
            rig.practice._heard = original
        return heard[0] if heard else None

    @pytest.fixture
    def rig(self, rig: _Rig) -> _Rig:
        assert rig.app._handle_quick_command("English practice")
        return rig

    @one_backend
    def test_thinking_pauses_do_not_end_an_answer(self, rig: _Rig) -> None:
        for _ in range(4):
            rig.mic.say("part", seconds=5, then_quiet=5)
        rig.mic.quiet(10)
        audio = self._record(rig)
        assert len(audio) / 16000 == pytest.approx(4 * 10 + 2, abs=0.3)

    @one_backend
    def test_two_minutes_is_the_limit(self, rig: _Rig) -> None:
        rig.mic.say("long", seconds=200)
        assert len(self._record(rig)) / 16000 == pytest.approx(120, abs=1)

    @one_backend
    @pytest.mark.parametrize("ending", ["bas itna hi", "that's my answer", "stop practice", None])
    def test_closing_phrase_ends_the_answer_soon(self, rig: _Rig, ending: str | None) -> None:
        live_text = f"I fixed the bug in two days {ending}" if ending else "question dobara bolo"

        class _Stream:
            latest_partial = ""

            def __init__(self, on_partial: Callable[[str], None]) -> None:
                self._on_partial = on_partial

            def feed(self, *_a: Any, **_kw: Any) -> None:
                self._on_partial(live_text)

            def finish(self, timeout: float = 0) -> str:
                return ""

            def abort(self) -> None: ...

        rig.app.stt.start_stream = lambda on_partial, sample_rate: _Stream(on_partial)
        rig.app.hud.reset_mock()
        rig.mic.say("x", seconds=3, then_quiet=20)
        assert len(self._record(rig)) / 16000 < 5
        shown = " ".join(str(c) for c in rig.app.hud.update.call_args_list)
        assert live_text not in shown  # no live caption to distract the speaker

    @one_backend
    def test_push_to_talk_release_ends_the_answer(self, rig: _Rig) -> None:
        rig.app.handle_hud_action("ptt_hold_start")
        rig.mic.say("answer", seconds=4, then_quiet=60)
        read = rig.mic.read_chunk
        count = {"n": 0}

        def _read() -> np.ndarray | None:
            count["n"] += 1
            if count["n"] == 200:  # 16 s in, long after the last word
                rig.app.handle_hud_action("ptt_hold_end")
            return read()

        rig.mic.read_chunk = _read
        assert 15 < len(self._record(rig)) / 16000 < 18
        assert not rig.app._ptt_event.is_set()

    @one_backend
    def test_push_to_talk_pressed_mid_answer_ends_it_on_release(self, rig: _Rig) -> None:
        rig.mic.say("answer", seconds=10, then_quiet=60)
        read = rig.mic.read_chunk
        count = {"n": 0}

        def _read() -> np.ndarray | None:
            count["n"] += 1
            if count["n"] == 60:
                rig.app.handle_hud_action("ptt_hold_start")
            if count["n"] == 100:
                rig.app.handle_hud_action("ptt_hold_end")
            return read()

        rig.mic.read_chunk = _read
        assert 7.5 < len(self._record(rig)) / 16000 < 8.5
        assert not rig.app._ptt_event.is_set() and not rig.app._ptt_hold_finish_event.is_set()

    @one_backend
    def test_does_not_listen_while_perla_is_about_to_speak(self, rig: _Rig) -> None:
        rig.app._speak_queue.put("Question")
        rig.mic.say(ANSWER)
        assert self._record(rig) is None
        assert rig.mic.read_chunk() is not None

    @one_backend
    def test_never_records_between_queueing_and_finishing_speech(self, rig: _Rig, monkeypatch) -> None:
        app = rig.app
        monkeypatch.undo()  # real speech queue and speaker thread
        said: list[str] = []
        too_early: list[str] = []

        def _speak(text: str, **_kw: Any) -> None:
            time.sleep(0.03)  # the item has left the queue but is not marked as speaking yet
            app._is_speaking.set()
            time.sleep(0.1)
            said.append(text)
            app._is_speaking.clear()

        def _record(**_kw: Any) -> None:
            if not said:
                too_early.append("recorded")
            time.sleep(0.01)

        monkeypatch.setattr(app, "_speak_text", _speak)
        monkeypatch.setattr(app, "_record_utterance", _record)
        speaker = threading.Thread(target=app._speaker_worker, daemon=True)
        speaker.start()
        app._enqueue_speech("Question")
        for _ in range(200):
            rig.practice.listen_once()
            if said and rig.practice._quiet_since is not None:
                break
        app._stop_event.set()
        speaker.join(timeout=3)
        assert said == ["Question"] and too_early == []

    @one_backend
    def test_muted_speaker_keeps_the_text_on_screen(self, rig: _Rig) -> None:
        rig.app._speaker_muted_event.set()
        rig.app._last_spoken_text = 'Maine ye suna: "I go" Sahi suna?'
        rig.app.hud.reset_mock()
        rig.mic.say("x", then_quiet=8)
        self._record(rig)
        assert "Maine ye suna" in str(rig.app.hud.update.call_args_list)

    @one_backend
    def test_quick_yes_over_the_repeated_question_counts(self, rig: _Rig) -> None:
        session = rig.practice.session
        session.hear_answer(ANSWER)
        session.hear_feedback(session.turn_id, WITH_POINT)
        rig.app._enqueue_speech(session.hear_reply("umm the weather"))
        assert "Haan ya nahi" in rig.spoken[-1]
        rig.app._barge_in_audio = [rig.mic.say("haan")]
        while rig.app._barge_in_audio:
            rig.practice.listen_once()
        assert session.phase is Phase.FIX

    @one_backend
    def test_echo_of_the_question_is_not_a_yes(self, rig: _Rig) -> None:
        session = rig.practice.session
        session.hear_answer(ANSWER)
        rig.app._enqueue_speech(session.hear_feedback(session.turn_id, WITH_POINT))
        echo = rig.mic.say("sahi suna")
        rig.app._barge_in_audio = [echo]
        while rig.app._barge_in_audio:
            rig.practice.listen_once()
        assert session.phase is Phase.CONFIRM and "Haan ya nahi" in rig.spoken[-1]


class TestAudio:
    def test_answers_are_saved_and_deleted_by_voice(self, rig: _Rig, tmp_path: Path) -> None:
        folder = tmp_path / "wavs"
        rig.app._transcribe_utterance(np.full(CHUNK, 5000, dtype=np.int16), 16000)
        assert not folder.exists()
        rig.start()
        rig.user(ANSWER, lambda: rig.attempt == 2)
        (wav,) = folder.glob("*.wav")
        assert rig.rows("SELECT audio_path FROM english_attempts") == [(str(wav),)]
        rig.user("practice recordings delete karo", lambda: not list(folder.glob("*.wav")))
        assert _wait(lambda: "1 practice recording" in rig.spoken[-1])
        assert rig.practice.active
        assert rig.rows("SELECT audio_path FROM english_attempts") == [(None,)]

    @one_backend
    def test_a_problem_with_the_folder_does_not_stop_practice(self, rig: _Rig, tmp_path: Path) -> None:
        (tmp_path / "wavs").write_text("not a folder")
        rig.start()
        rig.user(ANSWER, lambda: rig.attempt == 2)
        assert rig.rows("SELECT audio_path FROM english_attempts") == [(None,)]

    @one_backend
    def test_failed_clean_up_does_not_stop_practice(self, rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "perla.english.live.PracticeRecordings.prune", MagicMock(side_effect=PermissionError("no access"))
        )
        rig.start()
        assert rig.practice.active

    @one_backend
    def test_audio_can_be_switched_off(self, rig: _Rig, tmp_path: Path) -> None:
        rig.app.config.english_practice.save_audio = False
        rig.start()
        rig.user(ANSWER, lambda: rig.attempt == 2)
        assert not (tmp_path / "wavs").exists()

    @one_backend
    def test_delete_works_outside_practice(self, rig: _Rig) -> None:
        assert rig.app._handle_quick_command("delete all practice recordings")
        assert "0 practice recording" in rig.spoken[-1]
        assert not rig.practice.active


class TestOutsidePractice:
    @one_backend
    def test_other_phrases_still_do_what_they_did(self, rig: _Rig) -> None:
        app = rig.app
        assert app._handle_quick_command("interview mode on") and app.modes.name == "study"
        assert app._handle_quick_command("normal mode on") and app.modes.name == "normal"
        for text in ("stop practice", "haan", "practice", "explain this function in English"):
            assert not app.english.handle_text(text)
        assert not app.english.active and app.english.listen_once() is False

    @one_backend
    def test_stopping_when_nothing_runs_gets_an_answer(self, rig: _Rig) -> None:
        assert rig.app._handle_quick_command("english practice band karo")
        assert "nahi chal rahi" in rig.spoken[-1]

    def test_start_phrase_is_never_taken_for_an_echo(self) -> None:
        closing = "Koi jawab nahi aaya. Dobara ke liye English practice bolo."
        assert not is_self_echo("English practice.", closing, 1.0)
        assert is_self_echo("dobara ke liye", closing, 1.0)

    @one_backend
    def test_switched_off_in_config(self, rig: _Rig) -> None:
        rig.app.config.english_practice.enabled = False
        assert rig.app._handle_quick_command("English practice")
        assert not rig.practice.active and rig.app.modes.name == "normal"

    @one_backend
    def test_standalone_brain_says_no_clearly(self, rig: _Rig) -> None:
        rig.app.is_standalone = True
        assert rig.app._handle_quick_command("English practice")
        assert not rig.practice.active and "Claude" in rig.spoken[-1]

    def test_no_proactive_talk_during_practice(self) -> None:
        assert evaluate_proactive_gate(mode="english") == "silent_pill"
