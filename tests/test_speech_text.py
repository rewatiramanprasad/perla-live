"""Every voice gets words in a script it can read, and names the way the user wants them said."""

from __future__ import annotations

import os
import re
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from perla.tts import pronunciation
from perla.tts.chatterbox_tts import CHATTERBOX_TURBO_MODEL, ChatterboxTTSEngine
from perla.tts.edge_tts_engine import EdgeTTSEngine
from perla.tts.hinglish_words import MORE_HINDI_WORDS, MORE_HOMOGRAPHS
from perla.tts.kokoro_tts import KokoroTTSEngine
from perla.tts.macos_fallback import MacOSFallbackTTS
from perla.tts.qwen3_tts import Qwen3TTSEngine
from perla.tts.sarvam_tts import SarvamTTSEngine
from perla.tts.sherpa_tts import SherpaOfflineTTSEngine
from perla.tts.speech_text import Script, prepare_speech_text

DEVANAGARI = re.compile(r"[\u0900-\u097f]")
MIXED = "Mujhe bukhar hai, isliye main aaj code nahi likhunga."

ENGLISH = """
Use the main branch and push to GitHub.
Is the API ready to use?
Hi, are you coming to the meeting?
The main thing is to test it first.
Give me the link to the main page.
Do you want me to use Python here?
He is in the main hall, or so I hear.
Tell us how to do it.
So the test is done, and we can go.
They are the same in the end.
Open the door and turn on the fan.
Add a todo for the login page.
The bane of my work is slow tests.
Hone your skills every day.
Pick a hue for the button.
The beech tree is near the lake.
A pair of tests failed.
My pet is asleep.
Open a new tab and log in.
The bar chart is bad.
Ban that user from the main site.
The bus is late again.
Sit in the sun for ten minutes.
The man sat on the mat.
Pass the main file to the parser.
Garam masala is a spice mix.
We need a crore of rows for that test.
Zara opened a new store.
The bazaar was busy.
Roti and curry for dinner.
A rasta song played on the radio.
Her age is thirty.
No one is in the log file.
The rat ran to the door.
Sir, the car is here.
You are the best, so be happy.
It is me, not them.
What is the use of it?
Is it in or out?
Banana bread is ready.
Lo and behold, it works.
See ya later.
The band will play until ten.
Keep the tab open.
The Ulta store is open.
""".strip().splitlines()


class TestScripts:
    @pytest.mark.parametrize("sentence", ENGLISH)
    @pytest.mark.parametrize("script", list(Script))
    def test_english_sentences_stay_as_they_are(self, sentence: str, script: Script) -> None:
        assert prepare_speech_text(sentence, script) == sentence

    def test_hindi_words_become_devanagari_and_english_words_do_not(self) -> None:
        out = prepare_speech_text(MIXED, Script.HINDI)
        assert out.startswith("मुझे बुखार है, इसलिए मैं आज code नहीं")

    def test_text_that_is_already_partly_devanagari_is_completed(self) -> None:
        assert prepare_speech_text("ये code samajh lo, phir test chalao", Script.HINDI).startswith("ये code समझ")

    def test_latin_only_voice_never_gets_devanagari(self) -> None:
        out = prepare_speech_text("मैं आज code देखूँगा, घर में.", Script.ROMAN)
        assert not DEVANAGARI.search(out)
        assert "code" in out and "mein." in out.split()

    @pytest.mark.parametrize("word, hindi", [("naukri", "नौकरी"), ("mehnat", "मेहनत"), ("dawai", "दवाई"), ("paisa", "पैसा")])
    def test_common_words_that_were_missing(self, word: str, hindi: str) -> None:
        assert hindi in prepare_speech_text(f"Yeh {word} hai", Script.HINDI)

    @pytest.mark.parametrize(
        "text, hindi",
        [
            ("Is code ka use kya hai?", "इस code का use क्या है?"),
            ("Use bolo ki code ready hai.", "उसे बोलो की code ready है."),
            ("Tab tak slides ready kar lo.", "तब तक slides ready कर लो."),
            ("Open tab band ho gaya hai.", "Open tab बंद हो गया है."),
            ("Main branch par main kaam kar raha hoon.", "Main branch पर मैं काम कर रहा हूँ."),
            ("Rupaye bache hain ya nahi?", "रुपये बचे हैं या नहीं?"),
        ],
    )
    def test_same_word_in_both_languages(self, text: str, hindi: str) -> None:
        assert prepare_speech_text(text, Script.HINDI) == hindi

    def test_words_that_are_also_english_need_a_hindi_clause(self) -> None:
        assert not set(MORE_HINDI_WORDS) & set(MORE_HOMOGRAPHS)
        assert "गरम" in prepare_speech_text("Chai garam hai", Script.HINDI)
        english = {"to", "me", "is", "the", "main", "use", "hi", "are", "todo", "hue", "tab", "pair", "pet", "bane"}
        assert not english & (set(MORE_HINDI_WORDS) | set(MORE_HOMOGRAPHS))

    def test_all_new_words_are_clean(self) -> None:
        for word, hindi in {**MORE_HINDI_WORDS, **MORE_HOMOGRAPHS}.items():
            assert re.fullmatch(r"[a-z]+", word) and re.fullmatch(r"[\u0900-\u097f]+", hindi), word

    @pytest.mark.parametrize("script", list(Script))
    def test_links_paths_and_names_in_code_are_kept(self, script: Script) -> None:
        text = "Dekho https://example.com/naukri/hai aur ~/kal/github.md aur my_api_key"
        out = prepare_speech_text(text, script)
        assert "https://example.com/naukri/hai" in out and "~/kal/github.md" in out and "my_api_key" in out


class TestDictionary:
    @pytest.fixture
    def mine(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        path = tmp_path / "pronunciations.yaml"
        monkeypatch.setattr(pronunciation, "user_file", lambda: path)
        return path

    def test_default_file_is_safe(self, mine: Path) -> None:
        assert prepare_speech_text("FastAPI aur python", Script.ROMAN) == "Fast API aur Python"
        assert prepare_speech_text("The fastapi server", Script.AS_WRITTEN) == "The Fast API server"

    def test_own_entries_win_and_need_no_restart(self, mine: Path) -> None:
        mine.write_text("python: paai-thon\nGitHub: {roman: Git Hub, hindi: गिटहब}\n", encoding="utf-8")
        assert prepare_speech_text("Use Python on github.", Script.ROMAN) == "Use paai-thon on Git Hub."
        assert "गिटहब" in prepare_speech_text("GitHub par dekho", Script.HINDI)
        mine.write_text("python: pie thon\n", encoding="utf-8")
        os.utime(mine, (1, 1))
        assert prepare_speech_text("Use Python.", Script.ROMAN) == "Use pie thon."
        mine.unlink()
        assert prepare_speech_text("Use Python.", Script.ROMAN) == "Use Python."

    def test_own_entry_beats_the_hindi_word_list(self, mine: Path) -> None:
        mine.write_text("kal: Cal\n", encoding="utf-8")
        assert "Cal" in prepare_speech_text("Kal se baat karo", Script.HINDI)

    def test_only_whole_words_outside_links_and_paths(self, mine: Path) -> None:
        mine.write_text("api: A P I\n", encoding="utf-8")
        out = prepare_speech_text("api rapid /v1/api api.py my-api api", Script.ROMAN)
        assert out == "A P I rapid /v1/api api.py my-api A P I"

    @pytest.mark.parametrize("broken", ["[1, 2", "- a\n- b\n", "python: [1]\n3: x\nempty: ''\n", "\x00\x01"])
    def test_broken_file_never_stops_speech(self, mine: Path, broken: str) -> None:
        mine.write_text(broken, encoding="utf-8")
        assert prepare_speech_text("Use FastAPI here.", Script.ROMAN) == "Use Fast API here."


class TestEachEngineGetsItsScript:
    def test_edge(self) -> None:
        assert not DEVANAGARI.search(EdgeTTSEngine(voice="en-IN-NeerjaExpressiveNeural").resolve_voice_and_text(MIXED)[1])
        assert "बुखार" in EdgeTTSEngine(voice="hi-IN-SwaraNeural").resolve_voice_and_text(MIXED)[1]
        assert EdgeTTSEngine(voice="en-US-AvaMultilingualNeural").resolve_voice_and_text(MIXED)[1] == MIXED

    @pytest.mark.parametrize("dual_script", [True, False])
    def test_qwen3_follows_its_setting(self, dual_script: bool, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("perla.tts.qwen3_tts.clear_mlx_cache", lambda: None)
        texts: list[str] = []

        class _Model:
            sample_rate = 24000

            def generate(self, **kw: Any):
                texts.append(kw["text"])
                yield types.SimpleNamespace(audio=np.ones(256, dtype=np.float32), sample_rate=24000)

        engine = Qwen3TTSEngine(dual_script_hinglish=dual_script)
        engine._model = _Model()
        list(engine.synthesize_stream(MIXED))
        assert ("बुखार" in texts[0]) is dual_script
        assert dual_script or texts[0] == MIXED

    @pytest.mark.parametrize("model, lang, hindi", [(None, "hi", True), (None, "en", False), (CHATTERBOX_TURBO_MODEL, "hi", False)])
    def test_chatterbox(self, model: Any, lang: str, hindi: bool) -> None:
        engine = ChatterboxTTSEngine(**({"model_id": model} if model else {}), lang_code=lang)
        assert bool(DEVANAGARI.search(engine._prepare_text(MIXED, lang))) is hindi
        assert bool(DEVANAGARI.search(engine._prepare_text("मैं code लिखूँगा", lang))) is hindi

    @pytest.mark.parametrize("lang, hindi", [("hi-IN", True), ("en-IN", False)])
    def test_sarvam(self, lang: str, hindi: bool) -> None:
        engine = SarvamTTSEngine(api_key="test-key", target_language_code=lang)
        assert ("बुखार" in engine._prepare_text(MIXED, lang)) is hindi

    @pytest.mark.parametrize("lang, hindi", [("hi", True), ("en-us", False)])
    def test_kokoro(self, lang: str, hindi: bool) -> None:
        engine = KokoroTTSEngine(lang=lang)
        texts: list[str] = []
        engine._kokoro = types.SimpleNamespace(create=lambda text, **_kw: (texts.append(text), (np.ones(8), 24000))[1])
        engine.synthesize("मैं code likhunga, mujhe bukhar hai")
        assert bool(DEVANAGARI.search(texts[0])) is hindi

    @pytest.mark.parametrize("hindi", [True, False])
    def test_sherpa(self, hindi: bool, monkeypatch: pytest.MonkeyPatch) -> None:
        engine = SherpaOfflineTTSEngine()
        monkeypatch.setattr(engine, "_is_hindi_active", lambda *_a: hindi)
        assert bool(DEVANAGARI.search(engine._prepare_text("मैं code likhunga, mujhe bukhar hai"))) is hindi

    @pytest.mark.parametrize("voice, hindi", [("Lekha", True), ("Samantha", False)])
    def test_macos_say(self, voice: str, hindi: bool, monkeypatch: pytest.MonkeyPatch) -> None:
        commands: list[list[str]] = []

        def _popen(command: list[str], **_kw: Any) -> Any:
            commands.append(command)
            return types.SimpleNamespace(poll=lambda: 0, returncode=0)

        monkeypatch.setattr("perla.tts.macos_fallback.subprocess.Popen", _popen)
        assert MacOSFallbackTTS.speak("मैं code likhunga, mujhe bukhar hai", voice=voice) is True
        assert bool(DEVANAGARI.search(commands[0][-1])) is hindi
