"""Unmocked unit tests for voice prosody, Hinglish lexicon expansion, fast ClauseSplitter, and Backchannels."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from perla.brain.clause_splitter import ClauseSplitter
from perla.tts.backchannels import (
    ALL_BACKCHANNEL_PHRASES,
    BACKCHANNEL_INTENTS,
    BACKCHANNEL_PHRASES_BY_INTENT,
    DEFAULT_BACKCHANNEL_PHRASES,
    BackchannelBank,
    BackchannelTimer,
    classify_backchannel_intent,
    prepare_backchannel_pcm,
)
from perla.tts.text_cleaner import (
    _HINGLISH_LEXICON_ALL,
    _TTS_LEXICON_ALL,
    apply_tts_pronunciation_lexicon,
    classify_speech_prosody,
    clean_for_speech,
    normalize_hinglish_for_indian_english_tts,
)

# ---------------------------------------------------------------------------
# 1. Hinglish Pronunciation Lexicon Expansion & Boundary / Idempotence Safety
# ---------------------------------------------------------------------------


class TestHinglishLexiconExpansion:
    def test_mein_and_everyday_roman_hindi_pronunciation_fixes(self) -> None:
        assert len(_HINGLISH_LEXICON_ALL) >= 95

        # Key fix: `mein` -> `mayn` (instead of English "mine") in TTS lexicon & clean_for_speech(apply_lexicon=True)
        out = apply_tts_pronunciation_lexicon("Code terminal mein likh diya hai, abhi check karte hain.")
        assert "mayn" in out
        assert "mein" not in out
        assert "abhee" in out

        out_clean = clean_for_speech("`pytest` terminal mein chal raha hai.", apply_lexicon=True)
        assert "pie-test" in out_clean
        assert "mayn" in out_clean
        assert "rahaa" in out_clean

        # Capitalization preserved
        assert apply_tts_pronunciation_lexicon("Mein aur Maine dono ready hain.") == "Mayn aur Mainay dono ready hain."

        # Sample across newly added high-frequency Roman-Hindi words
        sample_pairs = [
            ("kya", "kyaa"),
            ("kaise", "kaisay"),
            ("jaise", "jaisay"),
            ("yaar", "yaarr"),
            ("bhai", "bhaai"),
            ("baad", "baaad"),
            ("raha", "rahaa"),
            ("rahi", "rahee"),
            ("hoga", "hogaa"),
            ("hogi", "hogee"),
            ("honge", "hongay"),
            ("karenge", "karengay"),
            ("karunga", "karoongaa"),
            ("karlo", "kar lo"),
            ("chale", "chalay"),
            ("jaaye", "jaayay"),
            ("lekin", "laykin"),
            ("phirse", "fir say"),
            ("baaki", "baakee"),
            ("kaafi", "kaafee"),
            ("thodi", "thodee"),
            ("thode", "thoday"),
            ("pata", "pataa"),
            ("zaroori", "zarooree"),
            ("seedhe", "seedhay"),
            ("badhiya", "badhiyaa"),
            ("shabaash", "shaabaash"),
            ("dikkat", "dikkut"),
            ("galti", "galtee"),
            ("bhej", "bhayj"),
            ("bhejo", "bhayjo"),
            ("dekhlo", "dekh lo"),
            ("toh", "tohh"),
        ]
        for src, expected in sample_pairs:
            assert apply_tts_pronunciation_lexicon(src) == expected, f"Failed for {src!r}"

    def test_english_words_and_identifiers_never_mangled(self) -> None:
        english_sentences = [
            "Please check the main branch and mine the dataset carefully.",
            "The container remained healthy after deployment.",
            "Maintain domain-specific code in main.py and readme.md.",
            "Verify bad requests, case sensitivity, and patch files.",
            "Use token-bucket rate limiting and check github-actions.",
        ]
        for sentence in english_sentences:
            assert apply_tts_pronunciation_lexicon(sentence) == sentence
            assert normalize_hinglish_for_indian_english_tts(sentence) == sentence

    def test_lexicon_strictly_idempotent_across_every_entry(self) -> None:
        for key in _TTS_LEXICON_ALL:
            once = apply_tts_pronunciation_lexicon(key)
            twice = apply_tts_pronunciation_lexicon(once)
            assert twice == once, f"Non-idempotent mapping for {key!r}: {once!r} -> {twice!r}"


# ---------------------------------------------------------------------------
# 2. Context-Aware Speech Prosody Classifier
# ---------------------------------------------------------------------------


class TestClassifySpeechProsody:
    def test_four_mood_profiles_from_default_base(self) -> None:
        # 1. Neutral -> base unchanged
        assert classify_speech_prosody("Server chal raha hai aur logs clean hain.") == ("+2%", "+0Hz")
        assert classify_speech_prosody("") == ("+2%", "+0Hz")

        # 2. Question (? and clear Hinglish question cues) -> +2% rate, +1Hz pitch
        assert classify_speech_prosody("Should I run the full test suite?") == ("+4%", "+1Hz")
        assert classify_speech_prosody("Kya main abhi deploy shuru karoon") == ("+4%", "+1Hz")
        assert classify_speech_prosody("Kaise chal raha hai project") == ("+4%", "+1Hz")

        # 3. Empathy / apology / error / warning -> -4% rate, -2Hz pitch
        for phrase in (
            "Sorry, abhi network slow hai.",
            "Maaf karna, file nahi mili.",
            "Build mein ek error aa gaya.",
            "Test suite fail ho gaya.",
            "Connection mein kuch issue hai.",
            "Config mein ek problem dikh rahi hai.",
            "Meri galti thi, abhi theek karti hoon.",
            "Koi dikkat aa rahi hai server pe.",
        ):
            assert classify_speech_prosody(phrase) == ("-2%", "-2Hz"), f"Expected empathy prosody for {phrase!r}"

        # 4. Upbeat ack / celebration / completion -> +4% rate, +2Hz pitch
        for phrase in (
            "Sab tests passed cleanly.",
            "Kaam done ho gaya.",
            "Awesome, sab ready hai.",
            "Badhiya, deployment complete.",
            "Shabaash, bilkul sahi!",
            "Chalo shuru karte hain!",
        ):
            assert classify_speech_prosody(phrase) == ("+6%", "+2Hz"), f"Expected upbeat prosody for {phrase!r}"

    def test_mood_priority_custom_bases_clamping_and_malformed_inputs(self) -> None:
        # Empathy overrides exclamation mark and question mark so errors never sound chirpy
        assert classify_speech_prosody("Sorry, build fail ho gaya!") == ("-2%", "-2Hz")
        assert classify_speech_prosody("Error aa gaya, kya retry karoon?") == ("-2%", "-2Hz")
        # Question overrides upbeat completion cue when asking
        assert classify_speech_prosody("Kaam done ho gaya?") == ("+4%", "+1Hz")

        # Custom mode bases (e.g. Study mode -4% / -1Hz, Brief mode +6% / +0Hz)
        assert classify_speech_prosody("Explain closures.", base_rate="-4%", base_pitch="-1Hz") == ("-4%", "-1Hz")
        assert classify_speech_prosody("Ready hai?", base_rate="-4%", base_pitch="-1Hz") == ("-2%", "+0Hz")
        assert classify_speech_prosody("All done!", base_rate="+6%", base_pitch="+0Hz") == ("+10%", "+2Hz")

        # Clamping within [-25%, +35%] and [-10Hz, +10Hz]
        assert classify_speech_prosody("Sorry, error!", base_rate="-24%", base_pitch="-9Hz") == ("-25%", "-10Hz")
        assert classify_speech_prosody("Awesome, done!", base_rate="+33%", base_pitch="+9Hz") == ("+35%", "+10Hz")
        assert classify_speech_prosody("Neutral text.", base_rate="+90%", base_pitch="-40Hz") == ("+35%", "-10Hz")

        # Malformed base strings fall back gracefully to valid Edge-TTS strings
        for bad_rate, bad_pitch in [
            ("", ""),
            ("fast", "high"),
            ("++5%", "--2Hz"),
            ("NaN%", "infHz"),
        ]:
            rate, pitch = classify_speech_prosody("Neutral check.", base_rate=bad_rate, base_pitch=bad_pitch)
            assert rate == "+2%"
            assert pitch == "+0Hz"

        # Latency sanity: 1000 classifications must take well under 100ms (<0.1ms each)
        t0 = time.perf_counter()
        for _ in range(1000):
            classify_speech_prosody("Kya sab tests passed ho gaye?")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 100.0, f"classify_speech_prosody too slow: {elapsed_ms:.2f}ms for 1000 calls"


# ---------------------------------------------------------------------------
# 3. ClauseSplitter Tightened Fast First-Flush Responsiveness
# ---------------------------------------------------------------------------


class TestClauseSplitterFastFirstFlush:
    def test_fast_first_flush_defaults_and_early_clause_emission(self) -> None:
        splitter = ClauseSplitter()
        assert splitter.first_min_chars == 20
        assert splitter.first_max_chars == 52

        # Does not prematurely flush under 20 chars on comma, then flushes immediately at >= 20 chars
        assert splitter.feed("Haan bilkul, ") == []
        splitter.reset()
        emitted = splitter.feed("Haan bilkul Rewati ji, ")
        assert emitted == ["Haan bilkul Rewati ji,"]

        # Word-boundary first flush triggers by ~52 chars even with no punctuation
        splitter2 = ClauseSplitter()
        long_no_punct = (
            "Main abhi tumhare repository ke saare modules aur config files ko carefully check kar rahi hoon."
        )
        first_chunk: list[str] = []
        for idx in range(0, len(long_no_punct), 6):
            chunks = splitter2.feed(long_no_punct[idx : idx + 6])
            if chunks and not first_chunk:
                first_chunk.extend(chunks)
                break
        assert len(first_chunk) == 1
        assert len(first_chunk[0]) <= 52
        # Never cuts mid-word
        assert long_no_punct.startswith(first_chunk[0])
        next_char = long_no_punct[len(first_chunk[0])]
        assert next_char == " "

    def test_short_first_sentence_flushes_immediately(self) -> None:
        splitter = ClauseSplitter()
        emitted = splitter.feed("Haan bilkul! ")
        assert emitted == ["Haan bilkul!"]
        rest = splitter.feed("Ab aage ka step dekhte hain.") + splitter.flush()
        assert rest == ["Ab aage ka step dekhte hain."]

    def test_first_clause_does_not_split_abbreviations_or_decimals(self) -> None:
        splitter = ClauseSplitter()
        emitted = splitter.feed("According to Dr. Sharma, ")
        assert emitted == ["According to Dr. Sharma,"]
        rest = splitter.feed("version 3.14 is ready.") + splitter.flush()
        assert rest == ["version 3.14 is ready."]


# ---------------------------------------------------------------------------
# 4. Backchannels: 12-Phrase Intent Buckets, Classifier, Normalization & Trimming
# ---------------------------------------------------------------------------


class TestBackchannelBankAndAudioDSP:
    def test_twelve_unique_roman_hinglish_phrases_across_four_intent_buckets(self) -> None:
        assert BACKCHANNEL_INTENTS == ("thinking", "coding", "search", "confirm")
        assert len(BACKCHANNEL_PHRASES_BY_INTENT) == 4
        for intent in BACKCHANNEL_INTENTS:
            assert len(BACKCHANNEL_PHRASES_BY_INTENT[intent]) == 3
        assert len(ALL_BACKCHANNEL_PHRASES) == 12
        assert len(set(ALL_BACKCHANNEL_PHRASES)) == 12
        assert DEFAULT_BACKCHANNEL_PHRASES == BACKCHANNEL_PHRASES_BY_INTENT["thinking"]

    @pytest.mark.parametrize(
        ("user_text", "expected_intent"),
        [
            ("Run pytest on the auth module", "coding"),
            ("Check git diff and fix this bug", "coding"),
            ("Deploy the service to staging", "coding"),
            ("Explain this Python code traceback", "coding"),
            ("Search Bengaluru weather today", "search"),
            ("Check my calendar meetings and email", "search"),
            ("Find my notes from yesterday", "search"),
            ("Send that message to Aman", "confirm"),
            ("Create a reminder for 6pm", "confirm"),
            ("Push this update right now", "confirm"),
            ("Fix my wifi settings", "confirm"),
            ("Run the morning routine", "confirm"),
            ("Aaj evening mein kya plan banayein", "thinking"),
            ("", "thinking"),
        ],
    )
    def test_classify_backchannel_intent(self, user_text: str, expected_intent: str) -> None:
        assert classify_backchannel_intent(user_text) == expected_intent

    def test_bank_pick_intent_buckets_backward_compat_and_timer_routing(self, tmp_path: Path) -> None:
        bank = BackchannelBank(cache_dir=tmp_path / "bc", voice_key="neerja-test")
        assert len(bank.all_phrases) == 12

        # pick() rotates independently per intent bucket and falls back on unknown intent
        t_seq = [bank.pick() for _ in range(4)]
        assert t_seq[:3] == list(BACKCHANNEL_PHRASES_BY_INTENT["thinking"])
        assert t_seq[3] == t_seq[0]

        c_seq = [bank.pick(intent="coding") for _ in range(4)]
        assert c_seq[:3] == list(BACKCHANNEL_PHRASES_BY_INTENT["coding"])
        assert c_seq[3] == c_seq[0]

        s_phrase = bank.pick(intent="search")
        assert s_phrase in BACKCHANNEL_PHRASES_BY_INTENT["search"]

        unknown_phrase = bank.pick(intent="nonexistent-bucket")
        assert unknown_phrase in BACKCHANNEL_PHRASES_BY_INTENT["thinking"]

        # Warm ONLY thinking first -> pick_audio("coding") gracefully falls back to thinking clip
        sr = 24000

        class _SyntheticTTS:
            voice = "neerja-test"

            def synthesize(self, text: str) -> tuple[np.ndarray, int]:
                # Encode phrase index length uniquely with leading/trailing silence + quiet sine body
                n_body = 1600 + len(text) * 40
                t = np.arange(n_body, dtype=np.float32) / float(sr)
                body = (0.03 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
                lead_sil = np.zeros(int(sr * 0.15), dtype=np.float32)
                trail_sil = np.zeros(int(sr * 0.15), dtype=np.float32)
                return np.concatenate([lead_sil, body, trail_sil]), sr

        tts = _SyntheticTTS()
        assert bank.warm_sync(tts) == 3  # Backward-compatible default warms thinking (3)
        fallback_clip = bank.pick_audio(intent="coding")
        assert fallback_clip is not None

        # Now warm ALL 12 intents -> 9 remaining clips synthesized
        assert bank.warm_sync(tts, all_intents=True) == 9
        assert bank.warm_sync(tts, all_intents=True) == 0

        # Verify persisted WAV clips on disk are trimmed & RMS-normalized (~0.12)
        fresh_bank = BackchannelBank(cache_dir=tmp_path / "bc", voice_key="neerja-test")
        for intent in BACKCHANNEL_INTENTS:
            clip = fresh_bank.pick_audio(intent=intent)
            assert clip is not None
            pcm, clip_sr = clip
            assert clip_sr == sr
            rms = float(np.sqrt(np.mean(pcm * pcm)))
            assert 0.10 <= rms <= 0.14, f"Unexpected RMS {rms:.4f} for intent {intent!r}"
            assert float(np.max(np.abs(pcm))) <= 0.92 + 1e-4

        # BackchannelTimer forwards `intent` cleanly
        played_clips: list[np.ndarray] = []
        done = threading.Event()

        def _play(samples: np.ndarray, _sr: int) -> None:
            played_clips.append(samples)
            done.set()

        timer = BackchannelTimer(
            bank=fresh_bank,
            play_fn=_play,
            delay_ms=50,
            should_suppress=lambda: False,
            intent="coding",
        )
        timer.start()
        assert done.wait(timeout=1.0)
        assert timer.fired is True
        assert len(played_clips) == 1

    def test_prepare_backchannel_pcm_rms_normalization_soft_limiting_and_silence_trimming(self) -> None:
        sr = 24000
        # 200ms dead air + 150ms quiet speech + 250ms trailing dead air
        lead = np.full(int(sr * 0.20), 1e-4, dtype=np.float32)  # -80 dBFS (< -45 dBFS)
        trail = np.full(int(sr * 0.25), 5e-4, dtype=np.float32)  # -66 dBFS (< -45 dBFS)
        t = np.arange(int(sr * 0.15), dtype=np.float32) / float(sr)
        quiet_speech = (0.03 * np.sin(2.0 * np.pi * 400.0 * t)).astype(np.float32)
        raw = np.concatenate([lead, quiet_speech, trail])

        out = prepare_backchannel_pcm(raw, sample_rate=sr)
        # Trimmed ~430ms of leading/trailing dead air, retaining ~10ms cushion on each edge
        expected_len = quiet_speech.size + 2 * int(round(sr * 0.010))
        assert abs(out.size - expected_len) <= 8
        rms = float(np.sqrt(np.mean(out * out)))
        assert 0.10 <= rms <= 0.14
        assert float(np.max(np.abs(out))) <= 0.92 + 1e-6

        # Loud audio with extreme transient spike -> RMS scaled & peak softly limited <= 0.92
        spiky = quiet_speech.copy()
        spiky[200] = 1.0
        spiky[201] = -1.0
        out_spiky = prepare_backchannel_pcm(spiky, sample_rate=sr)
        assert np.all(np.isfinite(out_spiky))
        assert float(np.max(np.abs(out_spiky))) <= 0.92 + 1e-6

        # Pure silence stays non-empty and finite
        pure_silence = np.zeros(1200, dtype=np.float32)
        out_sil = prepare_backchannel_pcm(pure_silence, sample_rate=sr)
        assert out_sil.size == 1200
        assert float(np.max(np.abs(out_sil))) == 0.0
