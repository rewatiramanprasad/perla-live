"""Real unmocked NumPy DSP tests for gapless audio playback, silence trimming, fades, cadence & loudness."""

from __future__ import annotations

import sys
import threading
import time
import types
from typing import Optional

import numpy as np
import pytest

from perla.audio.playback import (
    AudioPlayback,
    _RunningLoudnessNormalizer,
    _TrailingSilenceTrimmer,
    _trim_silence,
    apply_cosine_edge_fades,
    compute_inter_clause_pause_ms,
    crossfade_overlap_add,
    normalize_audio_loudness,
    trim_trailing_silence,
)


def _install_capturing_callback_sd(monkeypatch: pytest.MonkeyPatch):
    """Install a deterministic callback-driven sounddevice stub that records every emitted sample."""
    captured: list[np.ndarray] = []

    class _FakeCallbackStop(Exception):
        pass

    class _CapturingOutputStream:
        def __init__(self, samplerate, channels, dtype, callback, blocksize=256) -> None:
            self.samplerate = samplerate
            self.channels = channels
            self.dtype = dtype
            self.callback = callback
            self.blocksize = blocksize
            self.active = False
            self._stop = threading.Event()
            self._thread: Optional[threading.Thread] = None

        def start(self) -> None:
            self.active = True

            def _pump() -> None:
                while not self._stop.is_set():
                    out = np.zeros((self.blocksize, self.channels), dtype=np.float32)
                    try:
                        self.callback(out, self.blocksize, None, None)
                    except _FakeCallbackStop:
                        captured.append(out[:, 0].copy())
                        self.active = False
                        return
                    captured.append(out[:, 0].copy())
                    time.sleep(0.001)

            self._thread = threading.Thread(target=_pump, daemon=True)
            self._thread.start()

        def stop(self) -> None:
            self._stop.set()
            self.active = False
            if self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=2.0)

        def abort(self) -> None:
            self.stop()

        def close(self) -> None:
            self.stop()

    fake_sd = types.SimpleNamespace(
        OutputStream=_CapturingOutputStream,
        CallbackStop=_FakeCallbackStop,
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)
    return captured


def _sine(freq_hz: float, dur_ms: float, amp: float, sr: int = 24000) -> np.ndarray:
    n = int(round(sr * dur_ms / 1000.0))
    t = np.arange(n, dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _find_active_runs(samples: np.ndarray, threshold: float = 0.02, min_gap_samples: int = 200) -> list[tuple[int, int]]:
    """Find contiguous active speech regions separated by at least `min_gap_samples` of silence."""
    above = np.flatnonzero(np.abs(samples) >= threshold)
    if above.size == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = int(above[0])
    prev = start
    for idx in above[1:]:
        idx_i = int(idx)
        if idx_i - prev > min_gap_samples:
            runs.append((start, prev + 1))
            start = idx_i
        prev = idx_i
    runs.append((start, prev + 1))
    return runs


# ---------------------------------------------------------------------------
# 1. Trailing-silence trimming (standalone + combined + streaming)
# ---------------------------------------------------------------------------


class TestTrailingSilenceTrimming:
    def test_trims_200ms_dead_air_and_preserves_25ms_decay_pad(self) -> None:
        sr = 24000
        speech = _sine(440.0, dur_ms=150.0, amp=0.30, sr=sr)
        # 200ms Edge-TTS trailing dead air (~ -74 dBFS, well below -45 dBFS)
        dead_air = np.full(int(sr * 0.200), 2e-4, dtype=np.float32)
        raw = np.concatenate([speech, dead_air])

        trimmed = trim_trailing_silence(raw, sample_rate=sr)
        expected_pad = int(round(sr * 0.025))  # 25 ms = 600 samples
        expected_len = speech.size + expected_pad

        # Preserves full speech body + 25 ms decay pad; trims ~175 ms dead air
        assert abs(trimmed.size - expected_len) <= 4
        assert raw.size - trimmed.size >= int(sr * 0.165)
        # Speech body itself is untouched
        assert np.allclose(trimmed[: speech.size - 1], speech[:-1], atol=1e-4)
        # End of decay pad fades smoothly near 0
        assert abs(float(trimmed[-1])) < 1e-3

    def test_preserves_soft_word_final_fricative_without_clipping(self) -> None:
        sr = 24000
        vowel = _sine(300.0, dur_ms=120.0, amp=0.35, sr=sr)
        # Soft word-final fricative ('s'/'sh'/'h') at ~ -35 dBFS (0.018 amp > -45 dBFS = 0.0056)
        rng = np.random.default_rng(42)
        fricative = (0.018 * rng.standard_normal(int(sr * 0.035))).astype(np.float32)
        # Ensure end of fricative has energy above -45 dBFS
        fricative[-1] = np.float32(0.015)
        dead_air = np.zeros(int(sr * 0.220), dtype=np.float32)
        raw = np.concatenate([vowel, fricative, dead_air])

        trimmed = trim_trailing_silence(raw, sample_rate=sr, keep_ms=25.0)
        speech_end = vowel.size + fricative.size
        expected_pad = int(round(sr * 0.025))
        assert abs(trimmed.size - (speech_end + expected_pad)) <= 4
        # Entire fricative tail is preserved intact before the 25ms decay pad
        assert np.allclose(trimmed[vowel.size : speech_end], fricative, atol=1e-5)

    def test_combined_trim_silence_trims_both_edges_and_handles_edge_cases(self) -> None:
        sr = 24000
        lead_dead = np.full(int(sr * 0.180), 1e-4, dtype=np.float32)
        speech = _sine(520.0, dur_ms=140.0, amp=0.30, sr=sr)
        trail_dead = np.full(int(sr * 0.210), 1e-4, dtype=np.float32)
        raw = np.concatenate([lead_dead, speech, trail_dead])

        trimmed = _trim_silence(raw, sample_rate=sr)
        expected_len = int(round(sr * 0.012)) + speech.size + int(round(sr * 0.025))
        assert abs(trimmed.size - expected_len) <= 6

        # Pure silence stays intact; empty stays empty; NaN/Inf/int16 sanitized
        zeros = np.zeros(900, dtype=np.float32)
        assert trim_trailing_silence(zeros, sample_rate=sr).size == 900
        assert trim_trailing_silence(np.zeros(0, dtype=np.float32), sample_rate=sr).size == 0

        dirty = np.array([np.nan, np.inf, -np.inf, 0.3, 0.3, 0.0, 0.0], dtype=np.float32)
        cleaned = _trim_silence(dirty, sample_rate=sr)
        assert cleaned.dtype == np.float32
        assert np.all(np.isfinite(cleaned))
        assert float(np.max(np.abs(cleaned))) <= 1.0

    def test_streaming_trailing_trimmer_preserves_mid_clause_pause_and_trims_eof_dead_air(self) -> None:
        sr = 24000
        part1 = _sine(400.0, dur_ms=100.0, amp=0.30, sr=sr)
        mid_pause = np.zeros(int(sr * 0.090), dtype=np.float32)
        part2 = _sine(500.0, dur_ms=100.0, amp=0.30, sr=sr)
        trailing_dead = np.zeros(int(sr * 0.200), dtype=np.float32)

        trimmer = _TrailingSilenceTrimmer(sample_rate=sr, keep_ms=25.0, hold_ms=9.0)
        pieces = [
            trimmer.process(part1),
            trimmer.process(mid_pause),
            trimmer.process(part2),
            trimmer.process(trailing_dead),
            trimmer.flush(),
        ]
        out = np.concatenate([p for p in pieces if p.size > 0])
        expected_len = part1.size + mid_pause.size + part2.size + int(round(sr * 0.025))
        assert abs(out.size - expected_len) <= 4
        # Mid-clause pause is still zero and fully preserved in place
        mid_slice = out[part1.size + 10 : part1.size + mid_pause.size - 10]
        assert float(np.max(np.abs(mid_slice))) < 1e-6


# ---------------------------------------------------------------------------
# 2. Smooth cosine micro-fades & overlap-add crossfade
# ---------------------------------------------------------------------------


class TestCosineFadesAndCrossfade:
    def test_cosine_edge_fades_eliminate_step_discontinuity_clicks(self) -> None:
        sr = 24000
        # Hard DC step (worst possible click generator at both edges!)
        dc = np.full(int(sr * 0.100), 0.50, dtype=np.float32)
        faded = apply_cosine_edge_fades(dc, sample_rate=sr, fade_in_ms=9.0, fade_out_ms=9.0)

        assert faded.size == dc.size
        assert faded.dtype == np.float32
        assert np.all(np.isfinite(faded))
        # First and last samples are near 0 (click eliminated!)
        assert abs(float(faded[0])) < 1e-3
        assert abs(float(faded[-1])) < 1e-3
        # Smooth sample-to-sample transitions (no 0.50 step anywhere!)
        max_step = float(np.max(np.abs(np.diff(faded))))
        assert max_step < 0.01, f"Step discontinuity remained: max_step={max_step:.5f}"
        # Interior region stays untouched at 0.50
        mid = faded[int(sr * 0.02) : int(sr * 0.08)]
        assert np.allclose(mid, 0.50, atol=1e-5)

    def test_cosine_edge_fades_handle_very_short_clips(self) -> None:
        sr = 24000
        tiny = np.full(80, 0.4, dtype=np.float32)  # ~3.3ms < 9ms + 9ms
        faded = apply_cosine_edge_fades(tiny, sample_rate=sr, fade_in_ms=9.0, fade_out_ms=9.0)
        assert faded.size == 80
        assert abs(float(faded[0])) < 0.01
        assert abs(float(faded[-1])) < 0.01
        assert float(np.max(faded)) > 0.35

    def test_overlap_add_crossfade_smooths_phase_reversal_and_is_constant_sum(self) -> None:
        sr = 24000
        ov_ms = 8.0
        ov_n = int(round(sr * ov_ms / 1000.0))

        # 1) Opposite polarity DC (+0.4 -> -0.4): without crossfade step is 0.8!
        tail = np.full(1000, 0.4, dtype=np.float32)
        head = np.full(1000, -0.4, dtype=np.float32)
        joined = crossfade_overlap_add(tail, head, sample_rate=sr, crossfade_ms=ov_ms)
        assert joined.size == 2000 - ov_n
        assert float(np.max(np.abs(np.diff(joined)))) < 0.02
        assert np.all(np.isfinite(joined))

        # 2) Same polarity DC (+0.3 -> +0.3): constant-sum cosine OLA keeps amplitude flat!
        flat = crossfade_overlap_add(
            np.full(1000, 0.3, dtype=np.float32),
            np.full(1000, 0.3, dtype=np.float32),
            sample_rate=sr,
            crossfade_ms=ov_ms,
        )
        assert np.allclose(flat, 0.3, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Punctuation-aware cadence helper
# ---------------------------------------------------------------------------


class TestComputeInterClausePauseMs:
    @pytest.mark.parametrize(
        ("text", "expected_ms"),
        [
            ("Wait...", 180),
            ("Thinking…", 180),
            ("Hold on...   ", 180),
            ('"Wait..."', 180),
            ("Done.", 150),
            ("Are you sure?", 150),
            ("Watch out!", 150),
            ("नमस्ते।", 150),
            ('(That worked!)', 150),
            ("First,", 65),
            ("Part one;", 65),
            ("Here is why:", 65),
            ("Well—", 65),
            ("Well–", 65),
            ("Well - ", 65),
            ("Well -", 65),
            ("Just plain text", 85),
            ("self-driving", 85),
            ("", 85),
            ("   ", 85),
        ],
    )
    def test_exact_punctuation_pause_durations(self, text: str, expected_ms: int) -> None:
        assert compute_inter_clause_pause_ms(text) == expected_ms


# ---------------------------------------------------------------------------
# 4. _TurnAudioStream & AudioPlayback end-to-end DSP verification
# ---------------------------------------------------------------------------


class TestTurnAudioStreamGaplessDsp:
    def test_turn_stream_punctuation_cadence_and_custom_pause_ms(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sr = 24000
        captured = _install_capturing_callback_sd(monkeypatch)
        pb = AudioPlayback()
        ts = pb.begin_turn_stream(sample_rate=sr)
        assert ts is not None

        tone = _sine(500.0, dur_ms=100.0, amp=0.30, sr=sr)
        # Feed 4 clauses with comma (65ms), period (150ms), ellipsis (180ms), plain (85ms)
        assert ts.feed_clause([(tone, sr)], clause_text="First,", trim_silence=False) is True
        assert ts.feed_clause([(tone, sr)], clause_text="Second.", trim_silence=False) is True
        assert ts.feed_clause([(tone, sr)], clause_text="Third...", trim_silence=False) is True
        assert ts.feed_clause([(tone, sr)], clause_text="Fourth", trim_silence=False) is True
        assert ts.feed_clause([(tone, sr)], clause_text="Fifth", trim_silence=False) is True
        assert ts.finish() is True

        full = np.concatenate(captured)
        runs = _find_active_runs(full, threshold=0.02, min_gap_samples=300)
        assert len(runs) == 5, f"Expected 5 clause runs, got {len(runs)}: {runs}"

        # Measure exact silent gaps between consecutive active runs (in ms)
        # Note: 9ms cosine fade-in/out drops below threshold near edges (~3ms each side),
        # so measured gap is pause_ms + ~3-6ms; allow tight ±15ms tolerance.
        gaps_ms = [
            (runs[i + 1][0] - runs[i][1]) * 1000.0 / float(sr)
            for i in range(len(runs) - 1)
        ]
        expected_pauses = [65.0, 150.0, 180.0, 85.0]
        for actual, exp in zip(gaps_ms, expected_pauses):
            assert exp - 8.0 <= actual <= exp + 18.0, (
                f"Expected ~{exp}ms pause, measured {actual:.1f}ms (all gaps={gaps_ms})"
            )

        # Explicit pause_ms override on clause 2
        captured.clear()
        ts2 = pb.begin_turn_stream(sample_rate=sr)
        assert ts2 is not None
        assert ts2.feed_clause([(tone, sr)], clause_text="Ignore comma,", trim_silence=False) is True
        assert ts2.feed_clause([(tone, sr)], pause_ms=210, trim_silence=False) is True
        assert ts2.finish() is True
        full2 = np.concatenate(captured)
        runs2 = _find_active_runs(full2, threshold=0.02, min_gap_samples=300)
        assert len(runs2) == 2
        override_gap_ms = (runs2[1][0] - runs2[0][1]) * 1000.0 / float(sr)
        assert 200.0 <= override_gap_ms <= 230.0

    def test_turn_stream_consistent_initial_clause_loudness_and_nan_inf_clip_safety(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sr = 24000
        captured = _install_capturing_callback_sd(monkeypatch)
        pb = AudioPlayback()
        ts = pb.begin_turn_stream(sample_rate=sr)
        assert ts is not None

        # Clause 1: very quiet (0.04 amp -> -31 dBFS)
        quiet_c1 = _sine(440.0, dur_ms=140.0, amp=0.04, sr=sr)
        # Clause 2: very loud (0.55 amp -> -8.2 dBFS)
        loud_c2 = _sine(520.0, dur_ms=140.0, amp=0.55, sr=sr)
        # Clause 3: quiet with NaN / +Inf / -Inf / extreme spike injected
        dirty_c3 = _sine(600.0, dur_ms=140.0, amp=0.05, sr=sr)
        dirty_c3[500] = np.nan
        dirty_c3[501] = np.inf
        dirty_c3[502] = -np.inf
        dirty_c3[800] = 10.0

        assert ts.feed_clause([(quiet_c1, sr)], clause_text="One.", trim_silence=False) is True
        assert ts.feed_clause([(loud_c2, sr)], clause_text="Two.", trim_silence=False) is True
        assert ts.feed_clause([(dirty_c3, sr)], clause_text="Three.", trim_silence=False) is True
        assert ts.finish() is True

        full = np.concatenate(captured)
        assert np.all(np.isfinite(full)), "NaN or Inf leaked into output!"
        assert float(np.max(np.abs(full))) <= 0.95, f"Exceeded 0.95 ceiling: {np.max(np.abs(full))}"

        runs = _find_active_runs(full, threshold=0.02, min_gap_samples=1000)
        assert len(runs) == 3, f"Expected 3 clauses, got {len(runs)}"

        # Measure interior RMS of each clause (excluding 15ms edge fades)
        margin = int(sr * 0.015)
        rms_vals = []
        for s, e in runs:
            core = full[s + margin : e - margin]
            rms_vals.append(float(np.sqrt(np.mean(core * core))))

        # Target is -18 dBFS (~0.1259 RMS); clause 1 & 2 must match closely with zero jump!
        assert 0.105 <= rms_vals[0] <= 0.150, f"Clause 1 RMS out of target range: {rms_vals[0]:.4f}"
        assert 0.105 <= rms_vals[1] <= 0.150, f"Clause 2 RMS out of target range: {rms_vals[1]:.4f}"
        # Clause 3 had 3 full-scale spikes injected, so active sine RMS sits cleanly near target without clipping
        assert 0.085 <= rms_vals[2] <= 0.155, f"Clause 3 RMS out of safe range: {rms_vals[2]:.4f}"
        ratio_c1_c2 = rms_vals[0] / rms_vals[1]
        assert 0.85 <= ratio_c1_c2 <= 1.18, (
            f"Jarring volume jump between clause 1 ({rms_vals[0]:.4f}) and clause 2 ({rms_vals[1]:.4f})"
        )

    def test_turn_stream_trims_trailing_silence_and_applies_click_free_edge_fades(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sr = 24000
        captured = _install_capturing_callback_sd(monkeypatch)
        pb = AudioPlayback()

        # 1) Leading + trailing dead air trimming on speech-like sine waveform
        ts = pb.begin_turn_stream(sample_rate=sr)
        assert ts is not None
        lead_dead = np.zeros(int(sr * 0.180), dtype=np.float32)
        body = _sine(440.0, dur_ms=120.0, amp=0.30, sr=sr)
        trail_dead = np.zeros(int(sr * 0.220), dtype=np.float32)
        raw_clause = np.concatenate([lead_dead, body, trail_dead])

        assert ts.feed_clause([(raw_clause, sr)], clause_text="Done.") is True
        assert ts.finish() is True

        full = np.concatenate(captured)
        nz = np.flatnonzero(np.abs(full) > 1e-4)
        assert nz.size > 0
        emitted_span = int(nz[-1]) - int(nz[0]) + 1
        # Total raw clause was 520ms (12480 samples); trimmed active span is ~120ms body (<< 220ms)
        assert emitted_span < int(sr * 0.220), f"Trailing/leading dead air was not trimmed: span={emitted_span}"
        assert full.size < int(sr * 0.250), f"Dead air was not trimmed from stream: size={full.size}"

        # 2) Hard DC step at clause boundaries -> 9ms cosine edge fades eliminate clicks completely!
        captured.clear()
        ts2 = pb.begin_turn_stream(sample_rate=sr, edge_fade_ms=9.0)
        assert ts2 is not None
        dc_clause = np.full(int(sr * 0.080), 0.40, dtype=np.float32)
        assert ts2.feed_clause([(dc_clause, sr)], trim_silence=False, normalize=False) is True
        assert ts2.finish() is True

        full_dc = np.concatenate(captured)
        nz_dc = np.flatnonzero(np.abs(full_dc) > 1e-6)
        assert nz_dc.size > 400
        assert abs(float(full_dc[nz_dc[0]])) < 1e-3
        assert abs(float(full_dc[nz_dc[-1]])) < 1e-3
        max_step = float(np.max(np.abs(np.diff(full_dc))))
        assert max_step < 0.01, f"Edge click detected in output stream: max_step={max_step:.4f}"

    def test_turn_stream_overlap_add_crossfade_when_pause_is_zero(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sr = 24000
        captured = _install_capturing_callback_sd(monkeypatch)
        pb = AudioPlayback()
        ts = pb.begin_turn_stream(sample_rate=sr, crossfade_ms=8.0, edge_fade_ms=9.0)
        assert ts is not None

        c1 = np.full(int(sr * 0.060), 0.35, dtype=np.float32)
        c2 = np.full(int(sr * 0.060), -0.35, dtype=np.float32)

        assert ts.feed_clause([(c1, sr)], trim_silence=False, normalize=False) is True
        assert ts.feed_clause([(c2, sr)], pause_ms=0, trim_silence=False, normalize=False) is True
        assert ts.finish() is True

        full = np.concatenate(captured)
        assert np.all(np.isfinite(full))
        # Joining +0.35 and -0.35 via 8ms cosine OLA crossfade has NO 0.70 jump click!
        max_step = float(np.max(np.abs(np.diff(full))))
        assert max_step < 0.02, f"Crossfade click detected: max_step={max_step:.4f}"
        # Active signal contains both positive (+0.35) and negative (-0.35) plateaus
        assert float(np.max(full)) > 0.30
        assert float(np.min(full)) < -0.30

    def test_running_normalizer_locks_on_first_active_chunk_and_handles_dirty_inputs(self) -> None:
        norm = _RunningLoudnessNormalizer(target_dbfs=-18.0, peak_ceiling=0.92)
        c1 = _sine(440.0, dur_ms=80.0, amp=0.05)
        out1 = norm.process(c1)
        rms1 = float(np.sqrt(np.mean(out1 * out1)))
        # Immediately hits -18 dBFS (~0.1259) on chunk 1 — not sluggishly blended with 1.0!
        assert 0.115 <= rms1 <= 0.138

        # Dirty NaN/Inf/huge spike chunk never corrupts running gain or output
        dirty = np.array([np.nan, np.inf, -np.inf, 50.0, -50.0] + [0.05] * 200, dtype=np.float32)
        out_dirty = norm.process(dirty)
        assert np.all(np.isfinite(out_dirty))
        assert float(np.max(np.abs(out_dirty))) <= 0.92 + 1e-6

        # Peak ceiling parameter above 0.95 is safely clamped <= 0.95
        hot = normalize_audio_loudness(np.full(512, 1.0, dtype=np.float32), peak_ceiling=0.99, min_gain_db=0.0)
        assert float(np.max(np.abs(hot))) <= 0.95 + 1e-6

    def test_play_pcm_stream_trims_trailing_silence(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sr = 24000
        captured = _install_capturing_callback_sd(monkeypatch)
        pb = AudioPlayback()

        speech = _sine(440.0, dur_ms=100.0, amp=0.25, sr=sr)
        trailing_dead = np.zeros(int(sr * 0.250), dtype=np.float32)
        ok = pb.play_pcm_stream([(speech, sr), (trailing_dead, sr)], sample_rate=sr)
        assert ok is True

        full = np.concatenate(captured)
        assert np.all(np.isfinite(full))
        assert float(np.max(np.abs(full))) <= 0.95
        # Total emitted audio (minus trailing block padding) is ~125ms, NOT 350ms
        assert full.size < int(sr * 0.220), f"play_pcm_stream failed to trim 250ms trailing silence (size={full.size})"
