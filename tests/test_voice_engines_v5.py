"""Comprehensive unmocked / local-HTTP tests for V5 Frontier TTS Engines:
  - SarvamTTSEngine (Sarvam AI Bulbul cloud Roman-Hinglish TTS)
  - ChatterboxTTSEngine (Local Apple Silicon MLX Chatterbox Multilingual / Turbo)
  - Qwen3TTSEngine (Incremental streaming + cancel_event + idle unload)
  - SherpaOfflineTTSEngine (Kokoro multi-lang Hindi vs English speaker routing)
"""

from __future__ import annotations

import base64
import io
import json
import logging
import sys
import threading
import types
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from perla.stt import whisper_mlx as whisper_mlx_mod
from perla.tts import chatterbox_tts as chatterbox_mod
from perla.tts.chatterbox_tts import (
    CHATTERBOX_TURBO_MODEL,
    DEFAULT_CHATTERBOX_MODEL,
    ChatterboxTTSEngine,
)
from perla.tts.qwen3_tts import Qwen3TTSEngine
from perla.tts.sarvam_tts import (
    MAX_SARVAM_CHUNK_CHARS,
    SarvamFallbackError,
    SarvamTTSEngine,
    decode_sarvam_audio,
    split_sarvam_chunks,
    validate_sarvam_endpoint,
)
from perla.tts.sherpa_tts import (
    DEFAULT_KOKORO_HINDI_SIDS,
    SherpaOfflineTTSEngine,
    inspect_offline_tts_dir,
)


def _make_wav_bytes(
    *,
    sample_rate: int = 24000,
    num_frames: int = 2400,
    channels: int = 1,
    sampwidth: int = 2,
    freq_hz: float = 440.0,
) -> bytes:
    """Generate a real RIFF/WAVE payload containing a clean sine tone."""
    t = np.arange(num_frames, dtype=np.float32) / float(sample_rate)
    wave_f32 = 0.25 * np.sin(2.0 * np.pi * freq_hz * t)
    if channels > 1:
        wave_f32 = np.repeat(wave_f32[:, None], channels, axis=1).reshape(-1)

    if sampwidth == 2:
        pcm = (np.clip(wave_f32, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    elif sampwidth == 1:
        pcm = (np.clip(wave_f32, -1.0, 1.0) * 127.0 + 128.0).astype(np.uint8).tobytes()
    else:
        raise ValueError(f"Unsupported sampwidth {sampwidth}")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


class _LocalSarvamServer:
    """Real localhost ThreadingHTTPServer speaking Sarvam TTS JSON-over-HTTP."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.next_status: int = 200
        self.next_headers: dict[str, str] = {}
        self.next_redirect: str | None = None
        self.wav_bytes: bytes = _make_wav_bytes(sample_rate=24000, num_frames=4800)
        self._lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_LocalSarvamServer":
        srv = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except Exception:
                    payload = {}
                with srv._lock:
                    srv.requests.append(
                        {
                            "path": self.path,
                            "api_key": self.headers.get("api-subscription-key"),
                            "payload": payload,
                        }
                    )
                    status = srv.next_status
                    extra_headers = dict(srv.next_headers)
                    redirect = srv.next_redirect
                    wav = srv.wav_bytes

                if redirect is not None:
                    self.send_response(302)
                    self.send_header("Location", redirect)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                if status != 200:
                    body = json.dumps({"error": f"simulated error {status}"}).encode("utf-8")
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                b64_wav = base64.b64encode(wav).decode("ascii")
                resp_body = json.dumps({"audios": [b64_wav]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp_body)))
                self.end_headers()
                self.wfile.write(resp_body)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def endpoint(self) -> str:
        assert self._httpd is not None
        return f"http://127.0.0.1:{self._httpd.server_address[1]}/text-to-speech"

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def _install_fake_mlx(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    events: dict[str, list[Any]] = {"set_cache_limit": [], "clear_cache": []}
    fake_mx = types.SimpleNamespace(
        set_cache_limit=lambda cap: events["set_cache_limit"].append(cap) or cap,
        clear_cache=lambda: events["clear_cache"].append(True),
    )
    fake_mlx_pkg = types.SimpleNamespace(core=fake_mx)
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    return events


def _create_kokoro_dir(
    root: Path,
    name: str = "kokoro-multi-lang-v1_0",
    *,
    voices_txt: str | None = None,
) -> Path:
    d = root / name
    (d / "espeak-ng-data").mkdir(parents=True, exist_ok=True)
    (d / "espeak-ng-data" / "phontab").write_bytes(b"phontab-data")
    (d / "model.onnx").write_bytes(b"kokoro-onnx-weights")
    (d / "voices.bin").write_bytes(b"kokoro-voices-bin")
    (d / "tokens.txt").write_text("_ 0\na 1\n", encoding="utf-8")
    if voices_txt is not None:
        (d / "voices.txt").write_text(voices_txt, encoding="utf-8")
    return d


class _RecordingOfflineTts:
    def __init__(self, sample_rate: int = 24000) -> None:
        self.sample_rate = sample_rate
        self.calls: list[dict[str, Any]] = []

    def generate(self, text: str, sid: int = 0, speed: float = 1.0, callback=None):
        self.calls.append({"text": text, "sid": sid, "speed": speed})
        pcm = np.linspace(-0.2, 0.2, 2048, dtype=np.float32)
        return types.SimpleNamespace(samples=pcm, sample_rate=self.sample_rate)


# =============================================================================
# 1. Sarvam AI Bulbul Cloud TTS Tests (Real Local HTTP Server)
# =============================================================================


class TestSarvamTTSEngine:
    def test_endpoint_https_validation_and_redirect_downgrade_rejection(self):
        assert validate_sarvam_endpoint("https://api.sarvam.ai/text-to-speech").startswith("https://")
        assert validate_sarvam_endpoint(
            "http://127.0.0.1:9999/text-to-speech", allow_http_localhost=True
        ).startswith("http://127.0.0.1")

        # Default allow_http_localhost=False refuses http://127.0.0.1 and localhost
        with pytest.raises(ValueError):
            validate_sarvam_endpoint("http://127.0.0.1:9999/text-to-speech")
        with pytest.raises(ValueError):
            SarvamTTSEngine(endpoint="http://127.0.0.1:9999/text-to-speech")
        with pytest.raises(ValueError):
            validate_sarvam_endpoint("http://api.sarvam.ai/text-to-speech")
        with pytest.raises(ValueError):
            validate_sarvam_endpoint("http://example.com/tts")
        with pytest.raises(ValueError):
            validate_sarvam_endpoint("file:///etc/passwd")
        with pytest.raises(ValueError):
            validate_sarvam_endpoint("http://127.0.0.1:9999/tts", allow_http_localhost=False)

        with pytest.raises(ValueError):
            SarvamTTSEngine(endpoint="http://api.sarvam.ai/text-to-speech")

        # Redirect from localhost to non-HTTPS remote host MUST be rejected
        with _LocalSarvamServer() as srv:
            srv.next_redirect = "http://evil.example/steal"
            eng = SarvamTTSEngine(
                api_key="sarvam_secret_key_never_leak",
                endpoint=srv.endpoint,
                cooldown_seconds=1.0,
                allow_http_localhost=True,
            )
            with pytest.raises((ValueError, SarvamFallbackError)):
                eng.synthesize("Namaste")

        # Redirect handler: forbid remote https -> localhost even with allow_http_localhost=True,
        # and strip api-subscription-key across port or scheme changes!
        import urllib.request

        from perla.tts.sarvam_tts import _SafeEndpointRedirectHandler

        handler = _SafeEndpointRedirectHandler(allow_http_localhost=True)
        remote_req = urllib.request.Request(
            "https://api.sarvam.ai/text-to-speech",
            headers={"api-subscription-key": "super_secret_key"},
            method="GET",
        )
        for bad_target in (
            "http://127.0.0.1:8080/steal",
            "https://localhost:8443/steal",
            "http://[::1]:8080/steal",
        ):
            with pytest.raises(ValueError):
                handler.redirect_request(remote_req, None, 302, "Found", {}, bad_target)

        # Port change on same host strips api-subscription-key
        port_req = urllib.request.Request(
            "http://127.0.0.1:8001/text-to-speech",
            headers={"api-subscription-key": "super_secret_key"},
            method="GET",
        )
        redirected_port = handler.redirect_request(
            port_req, None, 302, "Found", {}, "http://127.0.0.1:8002/text-to-speech"
        )
        assert redirected_port is not None
        assert not any(
            k.lower() == "api-subscription-key"
            for k in list(redirected_port.headers) + list(redirected_port.unredirected_hdrs)
        )

        # Scheme change on same host strips api-subscription-key
        scheme_req = urllib.request.Request(
            "https://localhost:8443/text-to-speech",
            headers={"api-subscription-key": "super_secret_key"},
            method="GET",
        )
        redirected_scheme = handler.redirect_request(
            scheme_req, None, 302, "Found", {}, "http://localhost:8443/text-to-speech"
        )
        assert redirected_scheme is not None
        assert not any(
            k.lower() == "api-subscription-key"
            for k in list(redirected_scheme.headers) + list(redirected_scheme.unredirected_hdrs)
        )

    def test_synthesize_and_stream_real_wav_decoding_and_secrets_env(self, tmp_path: Path):
        secrets_file = tmp_path / "secrets.env"
        secret_key = "sarvam_test_secret_987654321"
        secrets_file.write_text(f"SARVAM_API_KEY={secret_key}\n", encoding="utf-8")

        with _LocalSarvamServer() as srv:
            eng = SarvamTTSEngine(
                endpoint=srv.endpoint,
                secrets_path=secrets_file,
                environ={},
                model="bulbul:v2",
                speaker="anushka",
                target_language_code="hi-IN",
                speech_sample_rate=24000,
                enable_preprocessing=True,
                allow_http_localhost=True,
            )
            assert eng.is_available() is True
            assert eng.load() is True
            assert eng.is_loaded is True
            assert secret_key not in repr(eng)

            # Single synthesize()
            res = eng.synthesize("Namaste yaar, sab theek hai na?", rate="+10%")
            assert res is not None
            audio, sr = res
            assert sr == 24000
            assert audio.dtype == np.float32
            assert audio.ndim == 1
            assert audio.size == 4800
            assert float(np.max(np.abs(audio))) > 0.1

            assert len(srv.requests) == 1
            req0 = srv.requests[0]
            assert req0["api_key"] == secret_key
            # Sarvam asks for Hindi words in their own script
            assert req0["payload"]["inputs"] == ["नमस्ते यार, सब ठीक है ना?"]
            assert req0["payload"]["speaker"] == "anushka"
            assert req0["payload"]["model"] == "bulbul:v2"
            assert req0["payload"]["target_language_code"] == "hi-IN"
            assert req0["payload"]["speech_sample_rate"] == 24000
            assert req0["payload"]["enable_preprocessing"] is True
            assert abs(req0["payload"]["pace"] - 1.1) < 1e-3

            # Stereo WAV -> mono float32 decoding verification
            stereo_wav = _make_wav_bytes(sample_rate=16000, num_frames=1600, channels=2, sampwidth=2)
            mono, mono_sr = decode_sarvam_audio(
                "data:audio/wav;base64," + base64.b64encode(stereo_wav).decode("ascii")
            )
            assert mono_sr == 16000
            assert mono.dtype == np.float32
            assert mono.shape == (1600,)

            # bulbul:v3 payload shape verification
            eng_v3 = SarvamTTSEngine(
                api_key=secret_key,
                endpoint=srv.endpoint,
                model="bulbul:v3",
                speaker="anushka",
                allow_http_localhost=True,
            )
            chunks = list(eng_v3.synthesize_stream("Chalo kaam shuru karte hain."))
            assert len(chunks) >= 2  # 4800 samples yielded in 4096-sample chunks
            assert all(c.dtype == np.float32 and csr == 24000 for c, csr in chunks)
            assert srv.requests[-1]["payload"]["text"] == "चलो काम शुरू करते हैं."
            assert srv.requests[-1]["payload"]["model"] == "bulbul:v3"

            eng.close()
            eng_v3.close()
            assert eng.is_available() is False

    def test_480_char_chunking_and_cancel_event_abort(self):
        # Build a ~1100-char Hinglish passage with long unpunctuated run + sentences
        long_text = (
            "Namaste doston aaj hum Perla voice pipeline ka latency benchmark dekhenge. "
            + ("ye ek lamba sentence hai bina punctuation ke jo chunk split test karta hai " * 10)
            + ". Aakhir mein sab tests green hone chahiye."
        )
        chunks = split_sarvam_chunks(long_text, max_chars=MAX_SARVAM_CHUNK_CHARS)
        assert len(chunks) >= 3
        assert all(1 <= len(c) <= MAX_SARVAM_CHUNK_CHARS for c in chunks)

        with _LocalSarvamServer() as srv:
            eng = SarvamTTSEngine(
                api_key="test_key_chunking",
                endpoint=srv.endpoint,
                allow_http_localhost=True,
            )
            streamed = list(eng.synthesize_stream(long_text))
            assert len(streamed) >= len(chunks)
            assert len(srv.requests) == len(chunks)
            for req in srv.requests:
                sent_text = req["payload"]["inputs"][0]
                assert len(sent_text) <= MAX_SARVAM_CHUNK_CHARS

            # Cancel after first yielded chunk -> aborts remaining HTTP requests immediately!
            srv.requests.clear()
            cancel = threading.Event()
            seen_chunks = 0
            for _arr, _sr in eng.synthesize_stream(long_text, cancel_event=cancel):
                seen_chunks += 1
                cancel.set()
            assert seen_chunks == 1
            assert len(srv.requests) == 1, "Cancel event must stop further Sarvam HTTP chunk calls"

    def test_401_402_429_fallback_cooldown_without_leaking_api_key(self, caplog: pytest.LogCaptureFixture):
        secret_key = "sarvam_ultra_secret_token_XYZ999"
        now = [1000.0]

        with _LocalSarvamServer() as srv:
            eng = SarvamTTSEngine(
                api_key=secret_key,
                endpoint=srv.endpoint,
                cooldown_seconds=10.0,
                clock_fn=lambda: now[0],
                allow_http_localhost=True,
            )
            with caplog.at_level(logging.DEBUG):
                # 1) HTTP 402 Payment Required -> enters cooldown, raises SarvamFallbackError
                srv.next_status = 402
                with pytest.raises(SarvamFallbackError) as exc_402:
                    eng.synthesize("Billing exhausted test")
                assert exc_402.value.status_code == 402
                assert secret_key not in str(exc_402.value)
                assert eng.in_cooldown() is True
                assert eng.is_available() is False
                assert len(srv.requests) == 1

                # While in cooldown -> fails fast with ZERO HTTP calls!
                with pytest.raises(SarvamFallbackError) as exc_cd:
                    eng.synthesize("Should fail fast without HTTP")
                assert exc_cd.value.reason == "cooldown"
                assert len(srv.requests) == 1

                # Advance past 402 cooldown (3 * 10s = 30s) -> HTTP 429 with Retry-After=5
                now[0] += 35.0
                assert eng.in_cooldown() is False
                srv.next_status = 429
                srv.next_headers = {"Retry-After": "5"}
                with pytest.raises(SarvamFallbackError) as exc_429:
                    list(eng.synthesize_stream("Rate limited test"))
                assert exc_429.value.status_code == 429
                assert exc_429.value.retry_after == 5.0
                assert len(srv.requests) == 2

                # Advance 6s -> HTTP 401 Unauthorized
                now[0] += 6.0
                srv.next_status = 401
                srv.next_headers = {}
                with pytest.raises(SarvamFallbackError) as exc_401:
                    eng.synthesize("Bad key test")
                assert exc_401.value.status_code == 401
                assert secret_key not in str(exc_401.value)

                # Advance past cooldown and restore 200 -> recovers cleanly!
                now[0] += 35.0
                srv.next_status = 200
                recovered = eng.synthesize("Back online!")
                assert recovered is not None
                assert recovered[0].size == 4800

            # Secret key must NEVER appear anywhere in logs or last_error
            for rec in caplog.records:
                assert secret_key not in rec.getMessage()
            assert secret_key not in eng.last_error


# =============================================================================
# 2. Chatterbox MLX TTS Tests
# =============================================================================


class TestChatterboxTTSEngine:
    def test_lazy_load_ref_audio_streaming_cancel_and_idle_unload(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        mlx_events = _install_fake_mlx(monkeypatch)
        now = [500.0]
        load_calls: list[str] = []
        gen_calls: list[dict[str, Any]] = []

        class _FakeChatterboxModel:
            sample_rate = 24000

            def generate(
                self,
                text: str,
                lang_code: str = "hi",
                ref_audio: str | None = None,
                exaggeration: float = 0.5,
                cfg_weight: float = 0.5,
                verbose: bool = False,
            ):
                gen_calls.append(
                    {
                        "text": text,
                        "lang_code": lang_code,
                        "ref_audio": ref_audio,
                        "exaggeration": exaggeration,
                        "cfg_weight": cfg_weight,
                        "verbose": verbose,
                    }
                )
                yield types.SimpleNamespace(
                    audio=np.full(1200, 0.15, dtype=np.float32),
                    sample_rate=24000,
                )

        ref_wav = tmp_path / "voice_ref.wav"
        ref_wav.write_bytes(_make_wav_bytes(num_frames=800))

        eng = ChatterboxTTSEngine(
            model_id=DEFAULT_CHATTERBOX_MODEL,
            ref_audio=ref_wav,
            lang_code="auto",
            exaggeration=0.65,
            cfg_weight=0.4,
            idle_unload_seconds=120.0,
            model_loader=lambda mid: load_calls.append(mid) or _FakeChatterboxModel(),
            clock_fn=lambda: now[0],
        )

        # Zero RAM before first call (lazy-loaded)
        assert eng.is_loaded is False
        assert load_calls == []

        # Synthesize triggers lazy load and passes ref_audio + exaggeration + cfg_weight + Hindi auto-hint
        out = eng.synthesize("Namaste bhai, sab ready hai.")
        assert eng.is_loaded is True
        assert load_calls == [DEFAULT_CHATTERBOX_MODEL]
        assert out is not None
        pcm, sr = out
        assert sr == 24000
        assert pcm.dtype == np.float32
        assert pcm.shape == (1200,)
        assert gen_calls[0]["ref_audio"] == str(ref_wav)
        assert gen_calls[0]["lang_code"] == "hi"
        assert gen_calls[0]["exaggeration"] == 0.65
        assert gen_calls[0]["cfg_weight"] == 0.4

        # Streaming multi-sentence with cooperative cancel_event abort after sentence 1
        gen_calls.clear()
        cancel = threading.Event()
        streamed: list[np.ndarray] = []
        for chunk, chunk_sr in eng.synthesize_stream(
            "First sentence is English. Second sentence should never generate. Third either.",
            cancel_event=cancel,
        ):
            assert chunk_sr == 24000
            streamed.append(chunk)
            cancel.set()

        assert len(streamed) == 1
        assert len(gen_calls) == 1
        assert gen_calls[0]["lang_code"] == "en"

        # Idle unload: before 120s -> stays loaded; after 120s -> unloads + clears MLX cache
        assert eng.maybe_unload_if_idle(now=now[0] + 60.0) is False
        assert eng.is_loaded is True
        cache_clears_before = len(mlx_events["clear_cache"])
        assert eng.maybe_unload_if_idle(now=now[0] + 125.0) is True
        assert eng.is_loaded is False
        assert len(mlx_events["clear_cache"]) == cache_clears_before + 1
        assert eng.maybe_unload_if_idle(now=now[0] + 300.0) is False

        eng.close()

    def test_turbo_model_omits_lang_code_and_graceful_non_apple_silicon_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        _install_fake_mlx(monkeypatch)
        turbo_calls: list[dict[str, Any]] = []

        class _FakeTurboModel:
            sample_rate = 24000

            def generate(
                self,
                text: str,
                ref_audio: str | None = None,
                exaggeration: float = 0.0,
                cfg_weight: float = 0.0,
            ):
                turbo_calls.append(
                    {
                        "text": text,
                        "ref_audio": ref_audio,
                        "exaggeration": exaggeration,
                        "cfg_weight": cfg_weight,
                    }
                )
                yield types.SimpleNamespace(audio=np.ones(600, dtype=np.float32), sample_rate=24000)

        turbo_eng = ChatterboxTTSEngine(
            model_id=CHATTERBOX_TURBO_MODEL,
            model_loader=lambda _m: _FakeTurboModel(),
        )
        res = turbo_eng.synthesize("Quick turbo test.")
        assert res is not None and res[0].size == 600
        assert len(turbo_calls) == 1

        # Graceful fallback on non-Apple-Silicon (e.g. Windows / x86_64) without crashing
        monkeypatch.setattr(chatterbox_mod, "is_apple_silicon", lambda: False)
        win_eng = ChatterboxTTSEngine()
        assert win_eng.is_available() is False
        assert win_eng.load() is False
        assert win_eng.is_loaded is False
        assert win_eng.synthesize("Should return None cleanly") is None
        assert list(win_eng.synthesize_stream("Should yield empty cleanly")) == []


# =============================================================================
# 3. Qwen3-TTS Streaming + Cancel + Idle Unload Tests
# =============================================================================


class TestQwen3StreamingAndIdleUnload:
    def test_synthesize_stream_multi_sentence_cancel_and_idle_unload(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        mlx_events = _install_fake_mlx(monkeypatch)
        now = [200.0]
        calls: list[dict[str, Any]] = []

        class _FakeQwenModel:
            sample_rate = 24000

            def generate(self, **kwargs):
                calls.append(kwargs)
                yield types.SimpleNamespace(
                    audio=np.full(1024, 0.1, dtype=np.float32),
                    sample_rate=24000,
                )

        eng = Qwen3TTSEngine(
            model="mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit",
            instruct="Warm friendly Indian female voice",
            lang_code="english",
            idle_unload_seconds=90.0,
            clock_fn=lambda: now[0],
        )
        eng._model = _FakeQwenModel()

        # Multi-sentence progressive streaming yields one chunk per sentence
        text = "First sentence is done. Second sentence follows quickly! Third sentence wraps up."
        chunks = list(eng.synthesize_stream(text))
        assert len(chunks) == 3
        assert all(arr.dtype == np.float32 and arr.size == 1024 and sr == 24000 for arr, sr in chunks)
        assert [c["text"] for c in calls] == [
            "First sentence is done.",
            "Second sentence follows quickly!",
            "Third sentence wraps up.",
        ]

        # Cooperative cancel_event stops generation after first sentence
        calls.clear()
        cancel = threading.Event()
        partial_chunks = []
        for arr, sr in eng.synthesize_stream(text, cancel_event=cancel):
            partial_chunks.append((arr, sr))
            cancel.set()
        assert len(partial_chunks) == 1
        assert len(calls) == 1

        # Idle unload + explicit unload call mx.clear_cache()
        assert eng.maybe_unload_if_idle(now=now[0] + 45.0) is False
        assert eng.is_loaded is True
        clears_before = len(mlx_events["clear_cache"])
        assert eng.maybe_unload_if_idle(now=now[0] + 95.0) is True
        assert eng.is_loaded is False
        assert len(mlx_events["clear_cache"]) == clears_before + 1
        assert eng.unload() is False
        assert whisper_mlx_mod.clear_mlx_cache() is True

    def test_synthesize_stream_auto_reloads_after_idle_unload(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        _install_fake_mlx(monkeypatch)
        load_calls: list[str] = []

        class _FakeQwenModel:
            sample_rate = 24000

            def generate(self, **kwargs):
                yield types.SimpleNamespace(
                    audio=np.full(512, 0.12, dtype=np.float32),
                    sample_rate=24000,
                )

        fake_utils = types.SimpleNamespace(
            load_model=lambda name: load_calls.append(name) or _FakeQwenModel()
        )
        monkeypatch.setitem(sys.modules, "mlx_audio", types.SimpleNamespace())
        monkeypatch.setitem(sys.modules, "mlx_audio.tts", types.SimpleNamespace())
        monkeypatch.setitem(sys.modules, "mlx_audio.tts.utils", fake_utils)

        eng = Qwen3TTSEngine(idle_unload_seconds=30.0)
        assert eng.load() is True
        assert eng.unload() is True
        assert eng.is_loaded is False

        # synthesize_stream() must auto-load after idle unload without raising RuntimeError
        chunks = list(eng.synthesize_stream("Auto reload works cleanly."))
        assert eng.is_loaded is True
        assert len(chunks) == 1
        assert chunks[0][0].size == 512
        assert len(load_calls) == 2

        # When load() fails (returns False), synthesize_stream() raises RuntimeError
        assert eng.unload() is True
        monkeypatch.setattr(eng, "load", lambda: False)
        with pytest.raises(RuntimeError, match="not loaded"):
            list(eng.synthesize_stream("Should raise when load fails."))


# =============================================================================
# 4. Sherpa Offline TTS Kokoro Multi-Lang Hindi Speaker Tests
# =============================================================================


class TestSherpaKokoroHindiRouting:
    def test_kokoro_multilang_hindi_sid_and_named_speaker_transliterate_while_english_untouched(
        self, tmp_path: Path
    ):
        kokoro_multi = _create_kokoro_dir(tmp_path, name="kokoro-multi-lang-v1_0")
        layout = inspect_offline_tts_dir(kokoro_multi)
        assert layout is not None
        assert layout.kind == "kokoro"
        assert layout.is_multilingual is True
        assert layout.hindi_sids == DEFAULT_KOKORO_HINDI_SIDS
        assert layout.is_hindi is False

        # Layout inspection with explicit Hindi sid=32 (hf_alpha) detects is_hindi=True
        hi_layout = inspect_offline_tts_dir(kokoro_multi, sid=32)
        assert hi_layout is not None and hi_layout.is_hindi is True

        # 1) Kokoro multi-lang with Hindi sid=32 (hf_alpha) -> transliterates Hinglish to Devanagari
        fake_hi = _RecordingOfflineTts(sample_rate=24000)
        eng_hi = SherpaOfflineTTSEngine(
            model_dir=kokoro_multi,
            sid=32,
            tts_factory=lambda _l, _c: fake_hi,
        )
        assert eng_hi.load() is True
        assert eng_hi.is_hindi_speaker is True
        eng_hi.synthesize("Namaste bhai, Python API check kar do")
        assert len(fake_hi.calls) == 1
        spoken_hi = fake_hi.calls[0]["text"]
        assert "नमस्ते" in spoken_hi
        assert "भाई" in spoken_hi
        assert "कर दो" in spoken_hi
        assert "Python" in spoken_hi
        assert "API" in spoken_hi
        assert fake_hi.calls[0]["sid"] == 32

        # 2) Named speaker="hf_beta" resolves sid=33 and transliterates Hinglish
        fake_beta = _RecordingOfflineTts(sample_rate=24000)
        eng_beta = SherpaOfflineTTSEngine(
            model_dir=kokoro_multi,
            speaker="hf_beta",
            tts_factory=lambda _l, _c: fake_beta,
        )
        assert eng_beta.load() is True
        assert eng_beta.sid == 33
        assert eng_beta.is_hindi_speaker is True
        eng_beta.synthesize("Theek hai, abhi shuru karo")
        assert "ठीक" in fake_beta.calls[0]["text"]
        assert "अभी" in fake_beta.calls[0]["text"]

        # 3) English Kokoro speaker (sid=0 on kokoro-multi-lang-v1_0) stays untransliterated!
        fake_en = _RecordingOfflineTts(sample_rate=24000)
        eng_en = SherpaOfflineTTSEngine(
            model_dir=kokoro_multi,
            sid=0,
            tts_factory=lambda _l, _c: fake_en,
        )
        assert eng_en.load() is True
        assert eng_en.is_hindi_speaker is False
        eng_en.synthesize("Namaste bhai, Python API check kar do")
        assert fake_en.calls[0]["text"] == "Namaste bhai, Python API check kar do"

        # 4) Custom voices.txt metadata mapping detects Hindi speakers dynamically
        custom_kokoro = _create_kokoro_dir(
            tmp_path,
            name="kokoro-custom-v2",
            voices_txt="0 af_heart\n1 bf_emma\n7 hf_alpha\n8 hf_beta\n",
        )
        fake_meta = _RecordingOfflineTts(sample_rate=24000)
        eng_meta = SherpaOfflineTTSEngine(
            model_dir=custom_kokoro,
            speaker="hf_alpha",
            tts_factory=lambda _l, _c: fake_meta,
        )
        assert eng_meta.load() is True
        assert eng_meta.sid == 7
        assert eng_meta.is_hindi_speaker is True
        eng_meta.synthesize("Namaste, server chalu kar do")
        assert "नमस्ते" in fake_meta.calls[0]["text"]

        # 5) Explicit kokoro_hindi_sids override works on any Kokoro directory
        en_only_kokoro = _create_kokoro_dir(tmp_path, name="kokoro-en-v0_19")
        fake_override = _RecordingOfflineTts(sample_rate=24000)
        eng_override = SherpaOfflineTTSEngine(
            model_dir=en_only_kokoro,
            sid=42,
            kokoro_hindi_sids={42},
            tts_factory=lambda _l, _c: fake_override,
        )
        assert eng_override.load() is True
        assert eng_override.is_hindi_speaker is True
        eng_override.synthesize("Shukriya dost")
        assert "शुक्रिया" in fake_override.calls[0]["text"]
