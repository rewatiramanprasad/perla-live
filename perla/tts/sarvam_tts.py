"""Sarvam AI Bulbul cloud TTS engine (native Roman-Hinglish & Indian languages).

Pure-stdlib HTTPS client (`urllib.request`) with:
  - Secure API key resolution from `SARVAM_API_KEY` env var or `~/.perla/secrets.env`
    (never hardcoded, never logged, scrubbed from error messages).
  - Strict HTTPS-only endpoint & redirect validation (localhost HTTP exempted strictly
    for local unit tests).
  - Automatic <=480-char natural sentence/word chunking matching Sarvam's per-request limit.
  - Progressive `synthesize_stream()` with cooperative `cancel_event` barge-in abort.
  - Pure-stdlib WAV (8/16/24/32-bit PCM & IEEE float32) -> float32 mono numpy decoding,
    with optional `miniaudio` / `ffmpeg` decoding for MP3 responses.
  - `SarvamFallbackError` + automatic cooldown backoff on 401/402/403/429/5xx/network
    timeouts so callers can fail over silently to Edge-TTS without stalling.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional

import numpy as np

from perla.brain.providers import load_secrets_env
from perla.tts.speech_text import Script, prepare_speech_text
from perla.tts.text_cleaner import split_sentences

logger = logging.getLogger(__name__)

DEFAULT_SARVAM_ENDPOINT = "https://api.sarvam.ai/text-to-speech"
DEFAULT_SARVAM_MODEL = "bulbul:v2"
DEFAULT_SARVAM_SPEAKER = "anushka"
DEFAULT_SARVAM_LANGUAGE = "hi-IN"
DEFAULT_SARVAM_SAMPLE_RATE = 24000
MAX_SARVAM_CHUNK_CHARS = 480
DEFAULT_SARVAM_TIMEOUT_SECONDS = 15.0
DEFAULT_SARVAM_COOLDOWN_SECONDS = 60.0

_LOCALHOST_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_STREAM_CHUNK_SAMPLES = 4096
_WHITESPACE_RE = re.compile(r"\s+")
_DATA_URI_PREFIX_RE = re.compile(r"^data:audio/[^;]+;base64,", re.IGNORECASE)


class SarvamFallbackError(RuntimeError):
    """Raised when Sarvam TTS is unavailable, rate-limited, unauthorized, or in cooldown.

    Callers should catch `SarvamFallbackError` and fail over cleanly to Edge-TTS
    or an offline neural voice without blocking the user.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        retry_after: Optional[float] = None,
        reason: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after
        self.reason = reason


def _sanitize_secret(text: str, secret: str) -> str:
    """Scrub any accidental secret occurrence from error text or logs."""
    if not text or not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def _effective_port(parsed: urllib.parse.ParseResult) -> Optional[int]:
    """Return explicit or scheme-default TCP port for origin comparisons."""
    if parsed.port is not None:
        return parsed.port
    scheme = parsed.scheme.lower()
    if scheme == "https":
        return 443
    if scheme == "http":
        return 80
    return None


def validate_sarvam_endpoint(url: str, *, allow_http_localhost: bool = False) -> str:
    """Enforce HTTPS-only endpoint URLs (optional localhost HTTP exemption for tests)."""
    clean = (url or "").strip()
    parsed = urllib.parse.urlparse(clean)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError(f"Invalid Sarvam TTS endpoint URL (missing host): {url!r}")
    if scheme == "https":
        return clean
    if allow_http_localhost and scheme == "http" and host in _LOCALHOST_HOSTS:
        return clean
    raise ValueError(f"Refused non-HTTPS Sarvam TTS endpoint URL: {url!r}")


class _SafeEndpointRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Enforce HTTPS-only policy on redirects and strip API key on cross-origin hops."""

    def __init__(self, *, allow_http_localhost: bool = False) -> None:
        super().__init__()
        self._allow_http_localhost = allow_http_localhost

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        target = urllib.parse.urljoin(req.full_url, newurl)
        orig_parsed = urllib.parse.urlparse(req.full_url)
        next_parsed = urllib.parse.urlparse(target)
        orig_scheme = orig_parsed.scheme.lower()
        next_scheme = next_parsed.scheme.lower()
        orig_host = (orig_parsed.hostname or "").lower()
        next_host = (next_parsed.hostname or "").lower()
        if orig_host not in _LOCALHOST_HOSTS and next_host in _LOCALHOST_HOSTS:
            raise ValueError(
                f"Refused redirect from non-localhost origin to localhost target: {target!r}"
            )
        validate_sarvam_endpoint(target, allow_http_localhost=self._allow_http_localhost)
        new_req = super().redirect_request(req, fp, code, msg, headers, target)
        if new_req is not None:
            orig_origin = (orig_scheme, orig_host, _effective_port(orig_parsed))
            next_origin = (next_scheme, next_host, _effective_port(next_parsed))
            if orig_origin != next_origin:
                for hdr in list(new_req.headers.keys()):
                    if hdr.lower() == "api-subscription-key":
                        new_req.remove_header(hdr)
                for hdr in list(new_req.unredirected_hdrs.keys()):
                    if hdr.lower() == "api-subscription-key":
                        new_req.unredirected_hdrs.pop(hdr, None)
        return new_req


def resolve_sarvam_api_key(
    api_key: Optional[str] = None,
    *,
    secrets_path: Optional[str | Path] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> str:
    """Resolve `SARVAM_API_KEY` from explicit arg -> environment -> `~/.perla/secrets.env`."""
    explicit = (api_key or "").strip()
    if explicit:
        return explicit
    env_map = environ if environ is not None else os.environ
    env_val = (env_map.get("SARVAM_API_KEY") or "").strip()
    if env_val:
        return env_val
    secrets = load_secrets_env(secrets_path)
    return (secrets.get("SARVAM_API_KEY") or "").strip()


def split_sarvam_chunks(text: str, max_chars: int = MAX_SARVAM_CHUNK_CHARS) -> list[str]:
    """Split `text` into natural spoken chunks guaranteed to be <= `max_chars` characters."""
    limit = max(32, int(max_chars))
    cleaned = _WHITESPACE_RE.sub(" ", (text or "")).strip()
    if not cleaned:
        return []

    raw_parts = split_sentences(cleaned, max_chars=limit) or [cleaned]
    chunks: list[str] = []

    for part in raw_parts:
        rem = part.strip()
        while len(rem) > limit:
            # Prefer clause boundary, then word boundary, then hard slice
            cut = -1
            for m in re.finditer(r"[,;:—–-]\s+", rem[: limit + 1]):
                if m.end() >= max(24, limit // 3):
                    cut = m.end()
            if cut <= 0:
                ws = rem.rfind(" ", 0, limit + 1)
                if ws >= max(16, limit // 4):
                    cut = ws
            if cut <= 0:
                cut = limit
            head = rem[:cut].strip()
            if head:
                chunks.append(head)
            rem = rem[cut:].strip()
        if rem:
            chunks.append(rem)

    return chunks


def _parse_pace(base_pace: float, rate: Optional[str | float]) -> float:
    """Convert numeric pace or Edge-TTS percentage string (`+10%`, `-5%`) into Sarvam pace."""
    pace = float(base_pace) if base_pace else 1.0
    if rate is None:
        return max(0.5, min(2.0, pace))
    if isinstance(rate, (int, float)):
        return max(0.5, min(2.0, float(rate)))
    raw = str(rate).strip()
    if not raw:
        return max(0.5, min(2.0, pace))
    if raw.endswith("%"):
        try:
            pct = float(raw[:-1].strip())
            return max(0.5, min(2.0, pace * (1.0 + pct / 100.0)))
        except ValueError:
            return max(0.5, min(2.0, pace))
    try:
        return max(0.5, min(2.0, float(raw)))
    except ValueError:
        return max(0.5, min(2.0, pace))


def _parse_pitch(base_pitch: float, pitch: Optional[str | float]) -> float:
    """Convert numeric pitch or Edge-style Hz string into Sarvam pitch in [-0.75, 0.75]."""
    val = float(base_pitch)
    if pitch is None:
        return max(-0.75, min(0.75, val))
    if isinstance(pitch, (int, float)):
        return max(-0.75, min(0.75, float(pitch)))
    raw = str(pitch).strip().lower()
    if not raw:
        return max(-0.75, min(0.75, val))
    if raw.endswith("hz"):
        try:
            hz = float(raw[:-2].strip())
            return max(-0.75, min(0.75, hz / 50.0))
        except ValueError:
            return max(-0.75, min(0.75, val))
    try:
        return max(-0.75, min(0.75, float(raw)))
    except ValueError:
        return max(-0.75, min(0.75, val))


def _decode_ieee_float_wav(raw: bytes) -> Optional[tuple[np.ndarray, int]]:
    """Decode an IEEE float32 (format tag 3) RIFF/WAVE payload using stdlib struct."""
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return None
    pos = 12
    audio_fmt = 0
    nchannels = 1
    framerate = DEFAULT_SARVAM_SAMPLE_RATE
    bits_per_sample = 32
    data_bytes = b""

    while pos + 8 <= len(raw):
        chunk_id = raw[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", raw, pos + 4)[0]
        chunk_start = pos + 8
        chunk_end = min(len(raw), chunk_start + chunk_size)
        if chunk_id == b"fmt " and chunk_end - chunk_start >= 16:
            audio_fmt, nchannels, framerate, _br, _ba, bits_per_sample = struct.unpack_from(
                "<HHIIHH", raw, chunk_start
            )
        elif chunk_id == b"data":
            data_bytes = raw[chunk_start:chunk_end]
        pos = chunk_end + (chunk_size & 1)

    if audio_fmt != 3 or bits_per_sample != 32 or not data_bytes:
        return None
    usable = (len(data_bytes) // 4) * 4
    arr = np.frombuffer(data_bytes[:usable], dtype="<f4").astype(np.float32, copy=True)
    if nchannels > 1 and arr.size >= nchannels:
        frames = arr.size // nchannels
        arr = arr[: frames * nchannels].reshape(frames, nchannels).mean(axis=1)
    return np.clip(arr, -1.0, 1.0).astype(np.float32), int(framerate or DEFAULT_SARVAM_SAMPLE_RATE)


def _decode_wav_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    """Decode RIFF/WAVE bytes (PCM 8/16/24/32-bit or IEEE float32) to mono float32 PCM."""
    try:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = int(wf.getframerate() or DEFAULT_SARVAM_SAMPLE_RATE)
            nframes = wf.getnframes()
            frames = wf.readframes(nframes)
    except wave.Error:
        ieee = _decode_ieee_float_wav(raw)
        if ieee is not None:
            return ieee
        raise

    if not frames:
        return np.zeros(0, dtype=np.float32), framerate

    if sampwidth == 1:
        arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(frames, dtype=np.uint8)
        usable = (raw_u8.size // 3) * 3
        b = raw_u8[:usable].reshape(-1, 3).astype(np.int32)
        signed = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
        arr = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        arr = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if nchannels > 1 and arr.size >= nchannels:
        frame_count = arr.size // nchannels
        arr = arr[: frame_count * nchannels].reshape(frame_count, nchannels).mean(axis=1)

    return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False), framerate


def _decode_compressed_audio(raw: bytes, *, target_sample_rate: int) -> tuple[np.ndarray, int]:
    """Decode MP3 / compressed audio via `miniaudio` (in-process) or `ffmpeg` fallback."""
    try:
        import miniaudio  # type: ignore[import-untyped]

        decoded = miniaudio.decode(
            raw,
            output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=1,
            sample_rate=target_sample_rate,
        )
        arr = np.asarray(decoded.samples, dtype=np.float32).reshape(-1).copy()
        sr = int(decoded.sample_rate or target_sample_rate)
        return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False), sr
    except Exception:
        pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise SarvamFallbackError(
            "Unable to decode non-WAV Sarvam audio (miniaudio/ffmpeg unavailable)",
            reason="decode_error",
        )

    extra_kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if flags:
            extra_kwargs["creationflags"] = flags

    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-v",
            "error",
            "-i",
            "pipe:0",
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(target_sample_rate),
            "pipe:1",
        ],
        input=raw,
        capture_output=True,
        check=True,
        **extra_kwargs,
    )
    arr = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False), target_sample_rate


def decode_sarvam_audio(
    audio_b64: str,
    *,
    target_sample_rate: int = DEFAULT_SARVAM_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """Decode a base64-encoded WAV or MP3 payload from Sarvam TTS into mono float32 PCM."""
    cleaned = _DATA_URI_PREFIX_RE.sub("", (audio_b64 or "").strip())
    if not cleaned:
        return np.zeros(0, dtype=np.float32), target_sample_rate
    try:
        raw = base64.b64decode(cleaned, validate=False)
    except Exception as exc:
        raise SarvamFallbackError(f"Invalid base64 audio payload from Sarvam: {exc}", reason="decode_error") from exc

    if not raw:
        return np.zeros(0, dtype=np.float32), target_sample_rate

    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        try:
            return _decode_wav_bytes(raw)
        except Exception as exc:
            raise SarvamFallbackError(f"Invalid WAV payload from Sarvam: {exc}", reason="decode_error") from exc

    return _decode_compressed_audio(raw, target_sample_rate=target_sample_rate)


class SarvamTTSEngine:
    """Sarvam AI Bulbul TTS engine for natural Roman-Hinglish & Indian language speech."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: str = DEFAULT_SARVAM_MODEL,
        speaker: str = DEFAULT_SARVAM_SPEAKER,
        target_language_code: str = DEFAULT_SARVAM_LANGUAGE,
        speech_sample_rate: int = DEFAULT_SARVAM_SAMPLE_RATE,
        enable_preprocessing: bool = True,
        pace: float = 1.0,
        pitch: float = 0.0,
        loudness: float = 1.0,
        endpoint: str = DEFAULT_SARVAM_ENDPOINT,
        timeout_seconds: float = DEFAULT_SARVAM_TIMEOUT_SECONDS,
        cooldown_seconds: float = DEFAULT_SARVAM_COOLDOWN_SECONDS,
        max_chunk_chars: int = MAX_SARVAM_CHUNK_CHARS,
        secrets_path: Optional[str | Path] = None,
        environ: Optional[Mapping[str, str]] = None,
        allow_http_localhost: bool = False,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self._allow_http_localhost = bool(allow_http_localhost)
        self.endpoint = validate_sarvam_endpoint(endpoint, allow_http_localhost=self._allow_http_localhost)
        self._explicit_api_key = (api_key or "").strip() or None
        self._secrets_path = Path(secrets_path).expanduser() if secrets_path is not None else None
        self._environ = environ

        self.model = (model or DEFAULT_SARVAM_MODEL).strip() or DEFAULT_SARVAM_MODEL
        self.speaker = (speaker or DEFAULT_SARVAM_SPEAKER).strip() or DEFAULT_SARVAM_SPEAKER
        self.target_language_code = (
            (target_language_code or DEFAULT_SARVAM_LANGUAGE).strip() or DEFAULT_SARVAM_LANGUAGE
        )
        self.speech_sample_rate = max(8000, int(speech_sample_rate or DEFAULT_SARVAM_SAMPLE_RATE))
        self.enable_preprocessing = bool(enable_preprocessing)
        self.pace = max(0.5, min(2.0, float(pace)))
        self.pitch = max(-0.75, min(0.75, float(pitch)))
        self.loudness = max(0.5, min(3.0, float(loudness)))
        self.timeout_seconds = max(0.5, float(timeout_seconds))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.max_chunk_chars = max(32, min(MAX_SARVAM_CHUNK_CHARS, int(max_chunk_chars)))

        self._clock_fn = clock_fn or time.monotonic
        self._lock = threading.Lock()
        self._loaded: bool = False
        self._closed: bool = False
        self._cooldown_until: float = 0.0
        self._consecutive_failures: int = 0
        self._last_error: str = ""

    def __repr__(self) -> str:
        return (
            f"SarvamTTSEngine(model={self.model!r}, speaker={self.speaker!r}, "
            f"lang={self.target_language_code!r}, sr={self.speech_sample_rate})"
        )

    def _resolve_key(self) -> str:
        return resolve_sarvam_api_key(
            self._explicit_api_key,
            secrets_path=self._secrets_path,
            environ=self._environ,
        )

    @property
    def is_loaded(self) -> bool:
        return bool(self._loaded and not self._closed)

    @property
    def sample_rate(self) -> int:
        return self.speech_sample_rate

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    def in_cooldown(self, now: Optional[float] = None) -> bool:
        current = float(self._clock_fn()) if now is None else float(now)
        with self._lock:
            return current < self._cooldown_until

    def cooldown_remaining(self, now: Optional[float] = None) -> float:
        current = float(self._clock_fn()) if now is None else float(now)
        with self._lock:
            return max(0.0, self._cooldown_until - current)

    def reset_cooldown(self) -> None:
        with self._lock:
            self._cooldown_until = 0.0
            self._consecutive_failures = 0
            self._last_error = ""

    def is_available(self) -> bool:
        """Return True when Sarvam TTS is configured with an API key, open, and not in cooldown."""
        if self._closed:
            return False
        if self.in_cooldown():
            return False
        return bool(self._resolve_key())

    def load(self) -> bool:
        """Validate endpoint and verify a Sarvam API key is configured (zero network calls)."""
        with self._lock:
            if self._closed:
                return False
            key = self._resolve_key()
            if not key:
                self._loaded = False
                logger.debug("SarvamTTSEngine unavailable: SARVAM_API_KEY not configured")
                return False
            self._loaded = True
            logger.info(
                "Sarvam TTS ready: model=%s, speaker=%s, lang=%s, sr=%d",
                self.model,
                self.speaker,
                self.target_language_code,
                self.speech_sample_rate,
            )
            return True

    def _trigger_cooldown(
        self,
        *,
        status_code: Optional[int],
        reason: str,
        retry_after: Optional[float] = None,
    ) -> float:
        now = float(self._clock_fn())
        with self._lock:
            self._consecutive_failures += 1
            base = self.cooldown_seconds
            if retry_after is not None and retry_after > 0:
                duration = min(float(retry_after), 600.0)
            elif status_code in (401, 402, 403):
                duration = base * 3.0
            else:
                exponent = min(self._consecutive_failures - 1, 3)
                duration = min(base * (2**exponent), max(base * 8.0, base))
            self._cooldown_until = max(self._cooldown_until, now + duration)
            self._last_error = reason
            return duration

    def _prepare_text(self, text: str, lang: str) -> str:
        hindi = lang.lower().startswith("hi")
        return prepare_speech_text(text, Script.HINDI if hindi else Script.AS_WRITTEN)

    def _build_payload(
        self,
        chunk: str,
        *,
        eff_speaker: str,
        eff_lang: str,
        eff_pace: float,
        eff_pitch: float,
    ) -> dict[str, Any]:
        if self.model.lower().startswith("bulbul:v3"):
            return {
                "text": chunk,
                "target_language_code": eff_lang,
                "speaker": eff_speaker,
                "model": self.model,
                "speech_sample_rate": self.speech_sample_rate,
                "pace": round(eff_pace, 3),
            }
        return {
            "inputs": [chunk],
            "target_language_code": eff_lang,
            "speaker": eff_speaker,
            "model": self.model,
            "speech_sample_rate": self.speech_sample_rate,
            "enable_preprocessing": self.enable_preprocessing,
            "pace": round(eff_pace, 3),
            "pitch": round(eff_pitch, 3),
            "loudness": round(self.loudness, 3),
        }

    def _request_chunk(
        self,
        chunk: str,
        *,
        api_key: str,
        eff_speaker: str,
        eff_lang: str,
        eff_pace: float,
        eff_pitch: float,
    ) -> tuple[np.ndarray, int]:
        payload = self._build_payload(
            chunk,
            eff_speaker=eff_speaker,
            eff_lang=eff_lang,
            eff_pace=eff_pace,
            eff_pitch=eff_pitch,
        )
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "api-subscription-key": api_key,
                "User-Agent": "perla-tts/1.0",
            },
        )
        opener = urllib.request.build_opener(
            _SafeEndpointRedirectHandler(allow_http_localhost=self._allow_http_localhost)
        )

        try:
            with opener.open(req, timeout=self.timeout_seconds) as resp:
                final_url = resp.geturl()
                if final_url:
                    validate_sarvam_endpoint(
                        final_url,
                        allow_http_localhost=self._allow_http_localhost,
                    )
                raw_resp = resp.read()
        except urllib.error.HTTPError as exc:
            code = int(getattr(exc, "code", 0) or 0)
            retry_after_hdr = None
            try:
                hdr_val = exc.headers.get("Retry-After") if exc.headers else None
                if hdr_val is not None:
                    retry_after_hdr = float(str(hdr_val).strip())
            except (TypeError, ValueError):
                retry_after_hdr = None

            reason = f"HTTP {code} from Sarvam TTS"
            if code in (401, 402, 403, 429) or code >= 500:
                cd = self._trigger_cooldown(
                    status_code=code,
                    reason=reason,
                    retry_after=retry_after_hdr,
                )
                logger.warning("Sarvam TTS fallback triggered (%s); cooldown=%.1fs", reason, cd)
                raise SarvamFallbackError(
                    _sanitize_secret(f"{reason} (cooldown {cd:.1f}s)", api_key),
                    status_code=code,
                    retry_after=cd,
                    reason=reason,
                ) from None
            raise SarvamFallbackError(
                _sanitize_secret(reason, api_key),
                status_code=code,
                reason=reason,
            ) from None
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            safe_exc = _sanitize_secret(str(exc), api_key)
            reason = f"Sarvam TTS network error: {safe_exc}"
            cd = self._trigger_cooldown(status_code=None, reason=reason)
            logger.warning("Sarvam TTS network failure; cooldown=%.1fs (%s)", cd, safe_exc)
            raise SarvamFallbackError(
                reason,
                status_code=None,
                retry_after=cd,
                reason="network_error",
            ) from None

        try:
            parsed = json.loads(raw_resp.decode("utf-8"))
        except Exception as exc:
            safe_exc = _sanitize_secret(str(exc), api_key)
            raise SarvamFallbackError(
                f"Sarvam TTS returned non-JSON response: {safe_exc}",
                reason="invalid_response",
            ) from None

        audios = parsed.get("audios") if isinstance(parsed, dict) else None
        audio_b64: Optional[str] = None
        if isinstance(audios, list) and audios:
            audio_b64 = str(audios[0])
        elif isinstance(parsed, dict) and isinstance(parsed.get("audio"), str):
            audio_b64 = parsed["audio"]

        if not audio_b64:
            raise SarvamFallbackError(
                "Sarvam TTS response missing audio payload",
                reason="empty_audio",
            )

        samples, sr = decode_sarvam_audio(audio_b64, target_sample_rate=self.speech_sample_rate)
        with self._lock:
            self._consecutive_failures = 0
            self._last_error = ""
        return samples, sr

    def synthesize_stream(
        self,
        text: str,
        *,
        rate: Optional[str | float] = None,
        pitch: Optional[str | float] = None,
        speaker: Optional[str] = None,
        target_language_code: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[tuple[np.ndarray, int]]:
        """Yield `(float32_mono_chunk, sample_rate)` progressively with <=480-char chunking."""
        if self._closed:
            raise SarvamFallbackError("Sarvam TTS engine is closed", reason="closed")

        if cancel_event is not None and cancel_event.is_set():
            return

        cleaned = (text or "").strip()
        if not cleaned:
            return

        rem = self.cooldown_remaining()
        if rem > 0.0:
            raise SarvamFallbackError(
                f"Sarvam TTS in cooldown ({rem:.1f}s remaining)",
                retry_after=rem,
                reason="cooldown",
            )

        api_key = self._resolve_key()
        if not api_key:
            raise SarvamFallbackError("SARVAM_API_KEY not configured", reason="missing_api_key")

        eff_lang = (target_language_code or self.target_language_code).strip() or self.target_language_code
        chunks = split_sarvam_chunks(
            self._prepare_text(cleaned, eff_lang), max_chars=self.max_chunk_chars
        )
        if not chunks:
            return

        eff_speaker = (speaker or self.speaker).strip() or self.speaker
        eff_pace = _parse_pace(self.pace, rate)
        eff_pitch = _parse_pitch(self.pitch, pitch)

        for chunk_text in chunks:
            if self._closed or (cancel_event is not None and cancel_event.is_set()):
                return
            samples, sr = self._request_chunk(
                chunk_text,
                api_key=api_key,
                eff_speaker=eff_speaker,
                eff_lang=eff_lang,
                eff_pace=eff_pace,
                eff_pitch=eff_pitch,
            )
            if samples.size == 0:
                continue
            for offset in range(0, samples.size, _STREAM_CHUNK_SAMPLES):
                if self._closed or (cancel_event is not None and cancel_event.is_set()):
                    return
                sub = samples[offset : offset + _STREAM_CHUNK_SAMPLES]
                if sub.size > 0:
                    yield sub, sr

    def synthesize(
        self,
        text: str,
        *,
        rate: Optional[str | float] = None,
        pitch: Optional[str | float] = None,
        speaker: Optional[str] = None,
        target_language_code: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Optional[tuple[np.ndarray, int]]:
        """Synthesize `text` into `(float32_mono_samples, sample_rate)`, or `None` if empty/cancelled."""
        if cancel_event is not None and cancel_event.is_set():
            return None
        cleaned = (text or "").strip()
        if not cleaned:
            return None

        parts: list[np.ndarray] = []
        sr = self.speech_sample_rate
        for arr, chunk_sr in self.synthesize_stream(
            cleaned,
            rate=rate,
            pitch=pitch,
            speaker=speaker,
            target_language_code=target_language_code,
            cancel_event=cancel_event,
        ):
            sr = chunk_sr
            if arr.size > 0:
                parts.append(arr)

        if not parts:
            return None
        if len(parts) == 1:
            return parts[0], sr
        return np.concatenate(parts).astype(np.float32, copy=False), sr

    def close(self) -> None:
        """Mark engine closed cleanly (idempotent)."""
        with self._lock:
            self._closed = True
            self._loaded = False
