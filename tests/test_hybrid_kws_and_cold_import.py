"""Regression tests for Hybrid KWS + Speech Wake Fallback, sherpa-onnx tuning, and cold imports."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import threading
import types
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock

import numpy as np
import pytest

from perla.audio.sherpa_kws import (
    SherpaKWSDetector,
    SherpaKWSResult,
    _tokenize_phrase_for_model,
)
from perla.audio.wake_word import (
    DEFAULT_SHERPA_KWS_THRESHOLD,
    StreamingWakeWordDetector,
)
from perla.config import load_config
from perla.live_pty import PerlaLivePTY

REPO_ROOT = Path(__file__).resolve().parent.parent


def _speech_chunk(amp: int = 6000, samples: int = 1280) -> np.ndarray:
    t = np.arange(samples, dtype=np.float32)
    return (np.sin(2.0 * np.pi * 440.0 * t / 16000.0) * amp).astype(np.int16)


def _silence_chunk(samples: int = 1280) -> np.ndarray:
    return np.zeros(samples, dtype=np.int16)


class _ScriptedCapture:
    """Deterministic in-memory audio capture for real `_voice_worker` standby tests."""

    def __init__(self, chunks: list[np.ndarray], *, on_exhausted=None) -> None:
        self._lock = threading.Lock()
        self._chunks = list(chunks)
        self._on_exhausted = on_exhausted
        self.is_running = True
        self.using_hardware_aec = True

    def read_chunk(self, timeout: float = 0.0) -> Optional[np.ndarray]:
        with self._lock:
            if self._chunks:
                return self._chunks.pop(0)
        if self._on_exhausted is not None:
            self._on_exhausted()
        return None

    def drain(self) -> None:
        with self._lock:
            self._chunks.clear()

    def drain_keep_tail(self, keep_chunks: int = 4) -> None:
        with self._lock:
            self._chunks = self._chunks[-keep_chunks:] if keep_chunks > 0 else []

    def is_stalled(self, max_silence_seconds: float = 5.0) -> bool:
        return False


def _make_standby_app(tmp_path: Path) -> PerlaLivePTY:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "ui:",
                "  enabled: false",
                "logging:",
                "  enabled: false",
                "dashboard:",
                "  enabled: false",
                "proactive:",
                "  enabled: false",
                "rag:",
                "  enabled: false",
                "memory:",
                "  enabled: false",
                "gateway:",
                "  voice_style_prompt: false",
                "wake:",
                '  phrase: "hey perla"',
                "  speech_threshold: 0.01",
                "  min_speech_seconds: 0.16",
                "  end_silence_seconds: 0.16",
                "conversation:",
                "  vad_enabled: false",
                "  auto_persona: false",
                "  continuous_mode: true",
                "  initial_timeout: 1.5",
                "  silence_duration: 0.24",
                "  follow_up_timeout: 15.0",
                "tts:",
                "  fallback_to_macos_say: false",
                "brain:",
                "  backchannels_enabled: false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
    app.hud = MagicMock()
    app.cues = MagicMock()
    app.playback = MagicMock()
    app.playback.is_playing = False
    return app


class TestColdImportCycleFix:
    @pytest.mark.parametrize(
        "statement",
        [
            "from perla.vision.privacy import check_active_screen_privacy; print('OK')",
            "from perla.vision.documents import read_local_document; print('OK')",
            "from perla.actions.browser_agent import is_blocked_browser_url; print('OK')",
            "from perla.utils.context import is_sensitive_url, has_accessibility_permission; print('OK')",
        ],
    )
    def test_cold_subprocess_imports_have_zero_circular_import_errors(self, statement: str) -> None:
        proc = subprocess.run(
            [sys.executable, "-c", statement],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0, f"Cold import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert "OK" in proc.stdout
        assert "ImportError" not in proc.stderr


class TestSherpaKWSTuningAndZeroPypinyinNoise:
    def test_tokenize_phrase_emits_zero_pypinyin_noise_when_pypinyin_absent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        model_dir = tmp_path / "sherpa-kws"
        model_dir.mkdir()
        (model_dir / "tokens.txt").write_text(
            "<blk> 0\n▁HEY 1\n▁PER 2\nLA 3\n",
            encoding="utf-8",
        )
        # Presence of bpe.model used to invoke sherpa_onnx.text2token unconditionally
        (model_dir / "bpe.model").write_bytes(b"fake-bpe")

        text2token_called = {"n": 0}
        fake_sherpa = types.ModuleType("sherpa_onnx")

        def _noisy_text2token(**_kwargs):
            text2token_called["n"] += 1
            print("Please run pip install pypinyin before you continue", file=sys.stderr)
            raise ImportError("No module named 'pypinyin'")

        fake_sherpa.text2token = _noisy_text2token  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_sherpa)

        real_find_spec = importlib.util.find_spec

        def _no_pypinyin_find_spec(name: str, package=None):
            if name == "pypinyin":
                return None
            return real_find_spec(name, package)

        monkeypatch.setattr(importlib.util, "find_spec", _no_pypinyin_find_spec)

        pieces = _tokenize_phrase_for_model("Hey Perla", model_dir)
        captured = capsys.readouterr()
        assert pieces == ["▁HEY", "▁PER", "LA"]
        assert text2token_called["n"] == 0
        assert "pypinyin" not in captured.out.lower()
        assert "pypinyin" not in captured.err.lower()

    def test_real_subprocess_sherpa_tokenization_has_zero_pypinyin_output(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "sherpa-kws-real"
        model_dir.mkdir()
        (model_dir / "tokens.txt").write_text("<blk> 0\n▁HEY 1\n▁PER 2\nLA 3\n", encoding="utf-8")
        (model_dir / "bpe.model").write_bytes(b"placeholder")

        script = (
            "from pathlib import Path; "
            "from perla.audio.sherpa_kws import _tokenize_phrase_for_model; "
            f"res = _tokenize_phrase_for_model('Hey Perla', Path({str(model_dir)!r})); "
            "assert res == ['▁HEY', '▁PER', 'LA'], res; print('CLEAN')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}"
        assert "CLEAN" in proc.stdout
        assert "pypinyin" not in proc.stdout.lower()
        assert "pypinyin" not in proc.stderr.lower()

    def test_streaming_wake_word_uses_calibrated_sherpa_threshold_for_default_half(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model_dir = tmp_path / "sherpa-kws"
        model_dir.mkdir()
        (model_dir / "tokens.txt").write_text("<blk> 0\n▁HEY 1\n", encoding="utf-8")
        (model_dir / "encoder.int8.onnx").write_bytes(b"e")
        (model_dir / "decoder.int8.onnx").write_bytes(b"d")
        (model_dir / "joiner.int8.onnx").write_bytes(b"j")

        seen_thresholds: list[float] = []
        fake_sherpa = types.ModuleType("sherpa_onnx")

        def _fake_spotter(**kwargs):
            seen_thresholds.append(float(kwargs["keywords_threshold"]))
            return types.SimpleNamespace(create_stream=lambda: object())

        fake_sherpa.KeywordSpotter = _fake_spotter  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_sherpa)

        # Default openWakeWord threshold 0.50 -> calibrated sherpa-onnx 0.25
        det_default = StreamingWakeWordDetector(
            kws_engine="sherpa",
            sherpa_model_dir=model_dir,
            keywords_file=tmp_path / "kw1.txt",
            threshold=0.5,
        )
        assert det_default.load() is True
        assert seen_thresholds[-1] == pytest.approx(DEFAULT_SHERPA_KWS_THRESHOLD)

        # Explicit non-default threshold (e.g., 0.18) -> preserved as-is
        det_custom = StreamingWakeWordDetector(
            kws_engine="sherpa",
            sherpa_model_dir=model_dir,
            keywords_file=tmp_path / "kw2.txt",
            threshold=0.18,
        )
        assert det_custom.load() is True
        assert seen_thresholds[-1] == pytest.approx(0.18)

        # Direct SherpaKWSDetector with default threshold stays 0.25
        direct = SherpaKWSDetector(
            model_dir=model_dir,
            keywords_file=tmp_path / "kw3.txt",
            spotter_factory=_fake_spotter,
        )
        assert direct.load() is True
        assert seen_thresholds[-1] == pytest.approx(0.25)


class TestHybridKWSSpeechFallbackInLivePTY:
    def test_hybrid_kws_falls_back_to_stt_when_sherpa_misses_spoken_hey_perla(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _make_standby_app(tmp_path)
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)

        # Simulate spoken Indian English "Hey Perla, Chrome khol do":
        # 4 speech chunks (~320ms) + 3 silence chunks (~240ms > 0.16s end_silence_seconds)
        chunks = [_speech_chunk()] * 4 + [_silence_chunk()] * 3
        app.capture = _ScriptedCapture(chunks, on_exhausted=app._stop_event.set)  # type: ignore[assignment]

        kws_frames_seen = {"n": 0}
        kws_resets = {"n": 0}

        class _MissingSherpaKWS:
            is_ready = True
            active_engine = "sherpa"

            def process_frame_detailed(self, _chunk: np.ndarray) -> SherpaKWSResult:
                kws_frames_seen["n"] += 1
                # Simulates GigaSpeech 3.3M missing Indian English "Hey Perla"
                return SherpaKWSResult(triggered=False)

            def reset(self) -> None:
                kws_resets["n"] += 1

        app.kws = _MissingSherpaKWS()  # type: ignore[assignment]

        fast_wake_calls: list[int] = []

        def _fake_transcribe(audio: np.ndarray, sample_rate: int = 16000, fast_wake: bool = False) -> str:
            if fast_wake:
                fast_wake_calls.append(len(audio))
                return "Hey Perla, open Chrome"
            return "open Chrome"

        app.stt = types.SimpleNamespace(transcribe=_fake_transcribe)  # type: ignore[assignment]

        dispatched: list[str] = []
        app._handle_quick_command = lambda _q: False  # type: ignore[method-assign]
        app._resolve_one_breath_remainder = lambda _a, sample_rate=16000, fast_remainder="": (  # type: ignore[method-assign]
            fast_remainder,
            0.0,
        )
        app._dispatch_user_query = lambda q, **_kw: (  # type: ignore[method-assign]
            dispatched.append(q),
            app._stop_event.set(),
        )

        try:
            app._voice_worker()
            assert kws_frames_seen["n"] >= 4
            assert len(fast_wake_calls) == 1
            assert dispatched == ["open Chrome"]
            assert kws_resets["n"] == 1
        finally:
            app.notes_timers.shutdown()

    def test_hybrid_kws_still_triggers_instant_fast_path_mid_utterance_without_stt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _make_standby_app(tmp_path)
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)

        # 6 speech chunks (no trailing silence!) — KWS fires on frame 4 mid-utterance
        chunks = [_speech_chunk()] * 6
        app.capture = _ScriptedCapture(chunks, on_exhausted=app._stop_event.set)  # type: ignore[assignment]

        class _MidUtteranceKWS:
            is_ready = True
            active_engine = "sherpa"

            def __init__(self) -> None:
                self.frames = 0

            def process_frame_detailed(self, _chunk: np.ndarray) -> SherpaKWSResult:
                self.frames += 1
                if self.frames == 4:
                    return SherpaKWSResult(
                        triggered=True,
                        keyword="Hey Perla",
                        action="wake",
                        score=0.91,
                    )
                return SherpaKWSResult(triggered=False)

            def reset(self) -> None:
                pass

        kws = _MidUtteranceKWS()
        app.kws = kws  # type: ignore[assignment]

        fast_wake_stt_calls = {"n": 0}
        app.stt = types.SimpleNamespace(  # type: ignore[assignment]
            transcribe=lambda *_a, **_kw: fast_wake_stt_calls.__setitem__("n", fast_wake_stt_calls["n"] + 1) or ""
        )
        dispatched: list[str] = []
        app._record_utterance = lambda **_kw: np.ones(8000, dtype=np.int16) * 2000  # type: ignore[method-assign]
        app._transcribe_utterance = lambda _a, **_kw: "check git status"  # type: ignore[method-assign]
        app._handle_quick_command = lambda _q: False  # type: ignore[method-assign]
        app._dispatch_user_query = lambda q, **_kw: (  # type: ignore[method-assign]
            dispatched.append(q),
            app._stop_event.set(),
        )

        try:
            app._voice_worker()
            assert kws.frames == 4
            assert fast_wake_stt_calls["n"] == 0  # Instant KWS path skipped fast_wake STT!
            assert dispatched == ["check git status"]
        finally:
            app.notes_timers.shutdown()

    def test_hybrid_kws_silence_never_invokes_stt_fallback(self, tmp_path: Path) -> None:
        app = _make_standby_app(tmp_path)
        app.capture = _ScriptedCapture(  # type: ignore[assignment]
            [_silence_chunk()] * 8,
            on_exhausted=app._stop_event.set,
        )

        class _SilentKWS:
            is_ready = True
            active_engine = "sherpa"

            def __init__(self) -> None:
                self.frames = 0

            def process_frame_detailed(self, _chunk: np.ndarray) -> SherpaKWSResult:
                self.frames += 1
                return SherpaKWSResult(triggered=False)

        kws = _SilentKWS()
        app.kws = kws  # type: ignore[assignment]

        stt_calls = {"n": 0}
        app.stt = types.SimpleNamespace(  # type: ignore[assignment]
            transcribe=lambda *_a, **_kw: stt_calls.__setitem__("n", stt_calls["n"] + 1) or ""
        )

        try:
            app._voice_worker()
            assert kws.frames == 8
            assert stt_calls["n"] == 0
        finally:
            app.notes_timers.shutdown()


def test_repo_config_yaml_loads_with_whisper_kws_engine() -> None:
    cfg = load_config(REPO_ROOT / "config.yaml")
    assert cfg.wake.kws_engine == "whisper"
    assert cfg.wake.phrase == "hey perla"
