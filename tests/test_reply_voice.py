"""One reply keeps one voice and never repeats a heard word, even when a voice engine fails."""

from __future__ import annotations

import re
import sys
import threading
import time
import types
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional
from unittest.mock import MagicMock

import numpy as np
import pytest

from perla.audio.playback import AudioPlayback, _TurnAudioStream
from perla.live_pty import PerlaLivePTY, _PrefetchedClauseStream
from perla.tts.edge_tts_engine import EdgeTTSEngine
from perla.tts.reply_voice import ReplyVoice, unheard_text
from perla.ui.guided_tour import GuidedBeat, GuidedStep, GuidedTeachingRunner
from tests import test_voice_gapless_dsp as gapless
from tests.test_hinglish_speaking_glowup import _generate_real_mp3_bytes
from tests.test_voice_gapless_dsp import _install_capturing_callback_sd
from tests.test_voice_v5_integration import _make_app

SAMPLE_RATE = 24000
CHARS_PER_SECOND = 14.0
ONE = "Pehle hum loop ki condition dekhenge, phir uske andar wala step samajh lenge."
TWO = "Doosra hissa thoda lamba hai, isliye araam se suno aur sawaal pucho."
THREE = "Aakhir mein ek chhota sa example karenge."


class _Ears:
    """Knows which word every piece of audio is, and notes it when the player takes it."""

    def __init__(self) -> None:
        self.words: list[tuple[str, str]] = []
        self.on_word: Any = None
        self._audio: dict[int, tuple[Any, str, str]] = {}

    def audio_for(self, voice: str, word: str) -> np.ndarray:
        t = np.arange(int((len(word) + 1) / CHARS_PER_SECOND * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
        samples = 0.2 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
        self._audio[id(samples)] = (samples, voice, word)
        return samples

    def listen(self, chunks: Any):
        try:
            for samples, sample_rate in chunks:
                yield samples, sample_rate
                _samples, voice, word = self._audio[id(samples)]
                self.words.append((voice, word))
                if self.on_word is not None:
                    self.on_word(word)
        finally:
            if hasattr(chunks, "close"):
                chunks.close()


class _Engine:
    """Speaks one word per chunk.

    `cuts` says after how many words each try at a clause breaks. The key "" stands for any text.
    Clauses are told apart by text, because look-ahead changes the order of the calls.
    """

    is_loaded = True
    sample_rate = SAMPLE_RATE

    def __init__(self, name: str, ears: _Ears) -> None:
        self.name, self.ears = name, ears
        self.cuts: dict[str, list[int]] = {}

    def _cut_for(self, text: str) -> Optional[int]:
        for clause, cuts in self.cuts.items():
            if cuts and (not clause or clause.endswith(text)):
                return cuts.pop(0)
        return None

    def synthesize_stream(self, text: str, **_kw: Any):
        cut = self._cut_for(text)
        for position, word in enumerate(text.split()):
            if cut is not None and position >= cut:
                raise RuntimeError(f"{self.name} broke")
            yield self.ears.audio_for(self.name, word), SAMPLE_RATE


ALWAYS = [0] * 50


class _Rig:
    def __init__(self, app: PerlaLivePTY) -> None:
        self.app = app
        self.ears = _Ears()
        self.shown: list[tuple[str, ...]] = []
        self.main = _Engine("main", self.ears)
        self.offline = _Engine("offline", self.ears)
        self.said: list[str] = []
        app.tts = self.main
        app._offline_tts = self.offline  # type: ignore[assignment]
        app._hud = lambda *args, **_kw: self.shown.append(tuple(str(a) for a in args))  # type: ignore[method-assign]

    @property
    def heard(self) -> list[tuple[str, str]]:
        return self.ears.words

    def say(self, text: str, **_kw: Any) -> bool:
        self.said.append(text)
        self.heard.extend(("say", word) for word in text.split())
        return True

    def message(self, *clauses: str) -> None:
        """A finished message, as the deep route speaks it."""
        self.app._speak_text(" ".join(clauses))

    def stream(self, *clauses: str) -> None:
        """Clauses arriving one by one, as the fast route speaks them."""
        done = threading.Event()
        finish = self.app._finish_speaking_state

        def _finish(*args: Any, **kwargs: Any) -> None:
            finish(*args, **kwargs)
            done.set()

        self.app._finish_speaking_state = _finish  # type: ignore[method-assign]
        self.app._stream_turn_active.set()
        for clause in clauses:
            self.app._speak_queue.put(("__clause__", clause))
        self.app._speak_queue.put(("__turn_end__", ""))
        self.app._stream_turn_active.clear()
        worker = threading.Thread(target=self.app._speaker_worker, daemon=True)
        worker.start()
        try:
            assert done.wait(timeout=20.0), "the reply never ended"
        finally:
            self.app._finish_speaking_state = finish  # type: ignore[method-assign]
            self.app._stop_event.set()
            worker.join(timeout=5.0)
            self.app._stop_event.clear()

    @property
    def words(self) -> list[str]:
        return [word for _voice, word in self.heard]

    @property
    def voices(self) -> list[str]:
        """The voices in the order they took over."""
        order: list[str] = []
        for voice, _word in self.heard:
            if not order or order[-1] != voice:
                order.append(voice)
        return order

    def assert_no_repeats(self, *clauses: str) -> None:
        """Every word was heard at most once and in the right order."""
        expected = iter(" ".join(clauses).split())
        assert self.words and all(word in expected for word in self.words), self.words


@pytest.fixture(params=["one device stream", "one stream per clause"])
def rig(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _install_capturing_callback_sd(monkeypatch)
    # Let the fake sound card play much faster than real time
    monkeypatch.setattr(gapless, "time", types.SimpleNamespace(sleep=lambda _s: time.sleep(0.00005)))
    monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
    monkeypatch.setattr("perla.live_pty.sys.platform", "darwin")
    app = _make_app(tmp_path)
    if request.param == "one stream per clause":
        app._can_use_persistent_turn_stream = lambda: False  # type: ignore[method-assign]
    rig = _Rig(app)
    feed_clause, play_pcm_stream = _TurnAudioStream.feed_clause, AudioPlayback.play_pcm_stream
    monkeypatch.setattr(
        _TurnAudioStream, "feed_clause", lambda self, it, **kw: feed_clause(self, rig.ears.listen(it), **kw)
    )
    monkeypatch.setattr(
        AudioPlayback,
        "play_pcm_stream",
        lambda self, it, sample_rate=SAMPLE_RATE, **kw: play_pcm_stream(
            self, rig.ears.listen(it), sample_rate, **kw
        ),
    )
    monkeypatch.setattr("perla.live_pty.MacOSFallbackTTS.speak", rig.say)
    yield rig
    app._stop_event.set()
    app.notes_timers.shutdown()


@pytest.fixture(params=["message", "stream"])
def speak(request: pytest.FixtureRequest, rig: _Rig):
    return getattr(rig, request.param)


class TestVoiceFailsWhileSpeaking:
    def test_healthy_voice_says_everything_once(self, rig: _Rig, speak: Any) -> None:
        speak(ONE, TWO, THREE)
        assert rig.words == f"{ONE} {TWO} {THREE}".split()
        assert rig.voices == ["main"]

    def test_failure_before_any_sound_lets_the_fallback_say_the_clause(self, rig: _Rig, speak: Any) -> None:
        rig.main.cuts = {ONE: [0]}
        speak(ONE, TWO)
        assert rig.words == f"{ONE} {TWO}".split()
        assert rig.voices == ["offline"], "one voice for the whole reply"

    def test_cut_in_the_middle_continues_in_the_same_voice(self, rig: _Rig, speak: Any) -> None:
        rig.main.cuts = {ONE: [4]}
        speak(ONE, TWO, THREE)
        rig.assert_no_repeats(ONE, TWO, THREE)
        assert rig.voices == ["main"]
        assert "lenge." in rig.words, "the end of the broken clause was lost"
        assert rig.words[-len(f"{TWO} {THREE}".split()):] == f"{TWO} {THREE}".split()

    def test_second_cut_moves_the_rest_of_the_reply_to_one_fallback(self, rig: _Rig, speak: Any) -> None:
        rig.main.cuts = {ONE: [4, 1]}
        speak(ONE, TWO, THREE)
        rig.assert_no_repeats(ONE, TWO, THREE)
        assert rig.voices == ["main", "offline"]
        assert rig.words[-len(f"{TWO} {THREE}".split()):] == f"{TWO} {THREE}".split()

    def test_failure_in_the_last_clause(self, rig: _Rig, speak: Any) -> None:
        rig.main.cuts = {THREE: [2, 0]}
        speak(ONE, THREE)
        rig.assert_no_repeats(ONE, THREE)
        assert rig.words[-1] == "karenge."

    def test_fallback_that_breaks_too_does_not_repeat_either(self, rig: _Rig, speak: Any) -> None:
        rig.main.cuts = {"": list(ALWAYS)}
        rig.offline.cuts = {"": [4]}
        speak(ONE, TWO)
        rig.assert_no_repeats(ONE, TWO)
        assert rig.voices == ["offline", "say"]
        assert rig.words[-len(TWO.split()):] == TWO.split()

    def test_both_engines_failing_from_the_start_leaves_the_system_voice(self, rig: _Rig, speak: Any) -> None:
        rig.main.cuts, rig.offline.cuts = {"": list(ALWAYS)}, {"": list(ALWAYS)}
        speak(ONE, TWO)
        assert rig.words == f"{ONE} {TWO}".split()
        assert rig.voices == ["say"]

    def test_when_nothing_can_speak_the_text_is_shown_and_the_next_clause_is_tried(
        self, rig: _Rig, speak: Any
    ) -> None:
        rig.app.config.tts.fallback_to_macos_say = False
        rig.main.cuts, rig.offline.cuts = {ONE: [0]}, {"": [0]}
        speak(ONE)
        assert rig.heard == []
        assert any(args[0] == "action" and ONE in args for args in rig.shown)
        speak(TWO)
        assert rig.words == TWO.split()

    def test_next_reply_starts_with_the_normal_voice_again(self, rig: _Rig, speak: Any) -> None:
        rig.main.cuts = {ONE: [0]}
        speak(ONE)
        rig.heard.clear()
        speak(TWO)
        assert rig.voices == ["main"]

    def test_talking_over_a_fallback_stops_it_and_starts_no_other_voice(self, rig: _Rig, speak: Any) -> None:
        rig.main.cuts = {"": list(ALWAYS)}
        rig.ears.on_word = lambda word: rig.app.trigger_barge_in() if word == "loop" else None
        speak(ONE, TWO)
        assert rig.words == ["Pehle", "hum", "loop"]
        assert rig.said == []


class TestNothingIsLostQuietly:
    def test_engine_error_survives_a_full_look_ahead_queue(self) -> None:
        """The reader is slow, so the queue is full when the engine breaks."""
        from concurrent.futures import ThreadPoolExecutor

        class _Breaks:
            def synthesize_stream(self, _text: str):
                for _ in range(3):
                    yield np.ones(10, dtype=np.float32), SAMPLE_RATE
                raise RuntimeError("connection lost")

        with ThreadPoolExecutor(max_workers=1) as pool:
            stream = _PrefetchedClauseStream(
                pool, _Breaks(), "text", parent_cancel=threading.Event(), should_abort=lambda: False, queue_maxsize=3
            )
            time.sleep(0.5)
            with pytest.raises(RuntimeError, match="connection lost"):
                list(stream.iter_chunks())

    def test_engine_that_returns_no_audio_is_a_failure(self, rig: _Rig) -> None:
        rig.main.synthesize_stream = lambda _text, **_kw: iter(())  # type: ignore[method-assign]
        rig.message(ONE)
        assert rig.voices == ["offline"]


class TestOneEdgeVoicePerReply:
    NEERJA, SWARA = "en-IN-NeerjaExpressiveNeural", "hi-IN-SwaraNeural"

    @pytest.fixture
    def edge(self) -> EdgeTTSEngine:
        return EdgeTTSEngine(voice=self.NEERJA)

    @pytest.mark.parametrize("text", ["Python ka loop अ ab samjho.", "Yeh code चलाओ and then check the output."])
    def test_a_stray_hindi_letter_or_word_does_not_change_the_voice(self, edge: EdgeTTSEngine, text: str) -> None:
        voice, spoken = edge.resolve_voice_and_text(text)
        assert voice == self.NEERJA
        assert not re.search(r"[\u0900-\u097f]", spoken), "this voice cannot read Devanagari"

    def test_mostly_hindi_text_still_gets_the_hindi_voice(self, edge: EdgeTTSEngine) -> None:
        assert edge.resolve_voice_and_text("ये code explain करो") == (self.SWARA, "ये code explain करो")

    def test_a_reply_keeps_the_voice_it_started_with(self, edge: EdgeTTSEngine) -> None:
        reply = ReplyVoice()
        assert reply.edge_voice(edge, "Chalo shuru karte hain.") == self.NEERJA
        assert reply.edge_voice(edge, "यह पूरा वाक्य हिंदी में है") == self.NEERJA
        assert ReplyVoice().edge_voice(edge, "यह पूरा वाक्य हिंदी में है") == self.SWARA

    def test_engines_with_a_single_voice_are_left_alone(self) -> None:
        assert ReplyVoice().edge_voice(object(), "कुछ भी") is None

    @pytest.mark.parametrize("report_cut", [True, False])
    def test_a_connection_lost_after_some_audio(
        self, edge: EdgeTTSEngine, monkeypatch: pytest.MonkeyPatch, report_cut: bool
    ) -> None:
        """Perla's replies ask to be told; lessons and voice notes keep the short clip as before."""
        mp3 = _generate_real_mp3_bytes(duration_s=0.6, freq_hz=440.0)

        class _Drops:
            def __init__(self, *_a: Any, **_kw: Any) -> None: ...

            async def stream(self):
                for start in range(0, len(mp3), 512):
                    yield {"type": "audio", "data": mp3[start : start + 512]}
                raise RuntimeError("network drop")

        monkeypatch.setitem(sys.modules, "edge_tts", types.SimpleNamespace(Communicate=_Drops))
        got: list[int] = []
        edge.load()
        try:
            with pytest.raises(RuntimeError, match="network drop") if report_cut else nullcontext():
                got.extend(s.size for s, _sr in edge.synthesize_stream("Kuch bhi", report_cut=report_cut))
        finally:
            edge.close()
        assert report_cut or sum(got) > 0


class TestUnheardText:
    TEXT = "Yeh pehla hissa hai, yeh doosra hissa hai, aur yeh aakhri hissa hai jo sabse lamba hai."

    def test_nothing_heard_keeps_everything(self) -> None:
        assert unheard_text(self.TEXT, 0.0) == self.TEXT

    def test_continues_after_the_next_pause(self) -> None:
        assert unheard_text(self.TEXT, 0.5) == "yeh doosra hissa hai, aur yeh aakhri hissa hai jo sabse lamba hai."

    def test_without_a_near_pause_it_continues_at_a_whole_word(self) -> None:
        rest = unheard_text("ek do teen chaar paanch chhe saat aath nau das gyarah barah terah chaudah", 1.0)
        assert rest == "chhe saat aath nau das gyarah barah terah chaudah"

    def test_nearly_finished_clause_is_left_alone(self) -> None:
        assert unheard_text(self.TEXT, len(self.TEXT) / 18.0) == ""
        assert unheard_text(self.TEXT, 4.6) == ""

    @pytest.mark.parametrize("chars_per_second", [8.0, 12.0, 17.0])
    @pytest.mark.parametrize("heard", [0.3, 1.0, 2.5, 4.0])
    def test_never_returns_a_heard_word(self, chars_per_second: float, heard: float) -> None:
        rest = unheard_text(self.TEXT, heard)
        assert len(self.TEXT) - len(rest) >= int(heard * chars_per_second)
        assert self.TEXT.endswith(rest)

    def test_a_faster_speaking_rate_moves_the_point_on(self) -> None:
        assert len(unheard_text(self.TEXT, 2.0, "+30%")) < len(unheard_text(self.TEXT, 2.0))

    def test_reply_only_moves_down_the_list_of_voices(self) -> None:
        reply = ReplyVoice()
        reply.fall_back(to_edge=False)
        assert reply.using == "offline"
        reply.fall_back(to_edge=True)
        assert reply.using == "offline"


class TestLessonVoiceFails:
    def test_one_broken_part_does_not_end_the_lesson(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _install_capturing_callback_sd(monkeypatch)
        ears = _Ears()
        voice = _Engine("main", ears)
        voice.cuts = {ONE: [0]}
        beats = [GuidedBeat(speech=ONE), GuidedBeat(speech=TWO)]
        runner = GuidedTeachingRunner(pointer=MagicMock(), tts_engine=voice, playback=AudioPlayback())
        shown: list[int] = []
        monkeypatch.setattr(runner, "_apply_beat_visuals", lambda _step, *, beat_idx, **_kw: shown.append(beat_idx))
        feed_clause = _TurnAudioStream.feed_clause
        monkeypatch.setattr(
            _TurnAudioStream, "feed_clause", lambda self, it, **kw: feed_clause(self, ears.listen(it), **kw)
        )
        step = GuidedStep(x=10, y=10, beats=beats)
        result = runner._speak_step_beats(
            step, idx=0, total_steps=1, live_x=0, live_y=0, live_box=None, depth=0, paused=False,
            quiz_state=None, base_annotations=[], normalized=[step], start_beat_idx=0,
        )  # fmt: skip
        assert result == "completed"
        assert [word for _voice, word in ears.words] == TWO.split()
        assert 0 in shown, "the broken part must at least be shown"
