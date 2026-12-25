"""Instant 0ms cached Roman-Hinglish backchannels for smooth latency masking."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import wave
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_BACKCHANNEL_DIR = Path.home() / ".cache" / "perla" / "backchannels"

BACKCHANNEL_PHRASES_BY_INTENT: dict[str, tuple[str, ...]] = {
    "thinking": (
        "Ek second...",
        "Hmm, dekh rahi hoon...",
        "Check kar rahi hoon...",
    ),
    "coding": (
        "Code dekh rahi hoon...",
        "Ek pal, trace karti hoon...",
        "Abhi check karti hoon...",
    ),
    "search": (
        "Abhi dhoondh rahi hoon...",
        "Ek second, nikaalti hoon...",
        "Fatafat dekh rahi hoon...",
    ),
    "confirm": (
        "Haan, abhi karti hoon...",
        "Theek hai, kar rahi hoon...",
        "Bilkul, ek second...",
    ),
}
BACKCHANNEL_INTENTS: tuple[str, ...] = tuple(BACKCHANNEL_PHRASES_BY_INTENT.keys())
DEFAULT_BACKCHANNEL_PHRASES: tuple[str, ...] = BACKCHANNEL_PHRASES_BY_INTENT["thinking"]
ALL_BACKCHANNEL_PHRASES: tuple[str, ...] = tuple(
    phrase
    for bucket in BACKCHANNEL_PHRASES_BY_INTENT.values()
    for phrase in bucket
)

_BC_CODING_RE = re.compile(
    r"\b(?:git|pytest|unittest|tests?|bugs?|code|coding|deploy|deployment|debug|"
    r"refactor|compile|build|lint|ruff|mypy|docker|commit|branch|merge|diff|"
    r"traceback|exception|stacktrace|script|function|repo|repository|terminal|shell)\b",
    flags=re.IGNORECASE,
)
_BC_SEARCH_RE = re.compile(
    r"\b(?:search|weather|mausam|calendar|meeting|schedule|email|mail|inbox|gmail|"
    r"notes?|find|lookup|look\s+up|dhoondh|dhundh|browse|google|news|khabar|price)\b",
    flags=re.IGNORECASE,
)
_BC_CONFIRM_RE = re.compile(
    r"\b(?:run|fix|push|create|send|bhej|bhejo|delete|remove|open|khol|kholo|"
    r"start|stop|restart|install|update|save|add|set|remind|reminder|timer|alarm|"
    r"kar\s+do|kardo|karo|chala|chalao)\b",
    flags=re.IGNORECASE,
)


def classify_backchannel_intent(user_text: str) -> str:
    """Classify a user request into one of ``coding``, ``search``, ``confirm``, or ``thinking``."""
    clean = (user_text or "").strip()
    if not clean:
        return "thinking"
    if _BC_CODING_RE.search(clean):
        return "coding"
    if _BC_SEARCH_RE.search(clean):
        return "search"
    if _BC_CONFIRM_RE.search(clean):
        return "confirm"
    return "thinking"


def prepare_backchannel_pcm(
    samples: np.ndarray,
    sample_rate: int = 24000,
    *,
    target_rms: float = 0.12,
    peak_ceiling: float = 0.92,
    silence_threshold_dbfs: float = -45.0,
    keep_edge_ms: float = 10.0,
) -> np.ndarray:
    """Trim leading/trailing silence (default ``-45 dBFS``) and normalize RMS (~0.12) with soft peak limiting."""
    arr = np.asarray(samples)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)

    if arr.dtype == np.int16:
        out = arr.astype(np.float32) / 32768.0
    else:
        out = arr.astype(np.float32, copy=True)

    if out.ndim == 2:
        out = np.mean(out, axis=1, dtype=np.float32)
    elif out.ndim > 2:
        out = out.reshape(-1)

    out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)

    # 1. Trim leading and trailing dead air below silence_threshold_dbfs while keeping a soft edge cushion
    threshold = float(10.0 ** (float(silence_threshold_dbfs) / 20.0))
    active = np.flatnonzero(np.abs(out) >= threshold)
    if active.size > 0:
        pad = max(0, int(round(max(1, int(sample_rate)) * (max(0.0, float(keep_edge_ms)) / 1000.0))))
        start = max(0, int(active[0]) - pad)
        end = min(out.size, int(active[-1]) + 1 + pad)
        out = out[start:end].copy()

    # 2. RMS loudness normalization toward target_rms (~0.12) with smooth soft-knee peak limiting <= peak_ceiling
    ceiling = max(0.1, min(1.0, float(peak_ceiling)))
    rms = float(np.sqrt(np.mean(out * out)))
    if rms > 1e-6 and target_rms > 0.0:
        gain = min(float(target_rms) / rms, 12.0)
        out = out * gain

    peak = float(np.max(np.abs(out))) if out.size > 0 else 0.0
    if peak > ceiling:
        knee = 0.78 * ceiling
        headroom = max(1e-4, ceiling - knee)
        abs_x = np.abs(out)
        over = abs_x > knee
        if np.any(over):
            compressed = knee + headroom * np.tanh((abs_x[over] - knee) / headroom)
            out[over] = np.sign(out[over]) * compressed

    return np.clip(out, -ceiling, ceiling).astype(np.float32, copy=False)


def _save_wav_atomic(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    arr = np.asarray(samples)
    if arr.dtype != np.int16:
        arr = np.clip(arr.astype(np.float32), -1.0, 1.0)
        pcm = np.rint(arr * 32767.0).astype(np.int16)
    else:
        pcm = arr
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    os.replace(tmp, path)


def _load_wav(path: Path) -> Optional[tuple[np.ndarray, int]]:
    if not path.is_file():
        return None
    try:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if not raw:
            return None
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return pcm, int(sr)
    except Exception:
        return None


class BackchannelBank:
    """
    Manages 12 short Roman-Hinglish female backchannel clips organized into 4 intent buckets
    (``thinking``, ``coding``, ``search``, ``confirm``) cached under ``~/.cache/perla/backchannels/``.

    Clips are lazily synthesized in a background daemon thread so startup is never blocked,
    and ``pick_audio()`` / ``next_clip()`` only serve already-cached clips at ~0ms latency.
    """

    def __init__(
        self,
        cache_dir: Optional[str | Path] = None,
        phrases: Optional[tuple[str, ...]] = None,
        voice_key: str = "default",
        *,
        intent_phrases: Optional[dict[str, tuple[str, ...]]] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir is not None else DEFAULT_BACKCHANNEL_DIR
        if intent_phrases is not None:
            cleaned_buckets = {
                str(k).strip().lower(): tuple(v)
                for k, v in intent_phrases.items()
                if v
            }
            self.intent_phrases: dict[str, tuple[str, ...]] = (
                cleaned_buckets if cleaned_buckets else dict(BACKCHANNEL_PHRASES_BY_INTENT)
            )
            self.phrases: tuple[str, ...] = (
                tuple(phrases)
                if phrases
                else self.intent_phrases.get("thinking", DEFAULT_BACKCHANNEL_PHRASES)
            )
        elif phrases is not None:
            custom = tuple(phrases) if phrases else DEFAULT_BACKCHANNEL_PHRASES
            self.phrases = custom
            self.intent_phrases = {"thinking": custom}
        else:
            self.intent_phrases = dict(BACKCHANNEL_PHRASES_BY_INTENT)
            self.phrases = DEFAULT_BACKCHANNEL_PHRASES

        self.voice_key = voice_key or "default"
        self._lock = threading.Lock()
        self._mem_cache: dict[str, tuple[np.ndarray, int]] = {}
        self._idx = 0
        self._intent_idx: dict[str, int] = {}
        self._warming = False

    @property
    def all_phrases(self) -> tuple[str, ...]:
        """Return all unique backchannel phrases across every configured intent bucket."""
        seen: set[str] = set()
        ordered: list[str] = []
        for phrase in self.phrases:
            if phrase not in seen:
                seen.add(phrase)
                ordered.append(phrase)
        for bucket in self.intent_phrases.values():
            for phrase in bucket:
                if phrase not in seen:
                    seen.add(phrase)
                    ordered.append(phrase)
        return tuple(ordered)

    def _bucket_for_intent(self, intent: str = "thinking") -> tuple[str, tuple[str, ...]]:
        key = (intent or "thinking").strip().lower()
        bucket = self.intent_phrases.get(key)
        if bucket:
            return key, bucket
        fallback = self.intent_phrases.get("thinking") or self.phrases
        return "thinking", fallback

    def _clip_path(self, phrase: str) -> Path:
        digest = hashlib.sha1(f"{self.voice_key}|{phrase}".encode("utf-8")).hexdigest()[:12]
        return self.cache_dir / f"bc_{digest}.wav"

    def set_voice_key(self, voice_key: str) -> None:
        with self._lock:
            if voice_key and voice_key != self.voice_key:
                self.voice_key = voice_key
                self._mem_cache.clear()

    def _phrases_to_warm(self, *, intent: Optional[str] = None, all_intents: bool = False) -> tuple[str, ...]:
        if all_intents:
            return self.all_phrases
        if intent is not None:
            _, bucket = self._bucket_for_intent(intent)
            return bucket
        return self.phrases

    def warm_sync(
        self,
        tts_engine: Any,
        *,
        intent: Optional[str] = None,
        all_intents: bool = False,
    ) -> int:
        """Synthesize missing backchannel clips using ``tts_engine``, normalize PCM, and cache on disk."""
        if tts_engine is None or not hasattr(tts_engine, "synthesize"):
            return 0
        voice_tag = str(
            getattr(tts_engine, "voice", None)
            or getattr(tts_engine, "edge_voice", None)
            or self.voice_key
        )
        self.set_voice_key(voice_tag)
        targets = self._phrases_to_warm(intent=intent, all_intents=all_intents)
        synthesized = 0
        for phrase in targets:
            path = self._clip_path(phrase)
            if path.is_file():
                continue
            try:
                samples, sr = tts_engine.synthesize(phrase)
                arr = np.asarray(samples)
                if arr.size > 0:
                    sr_int = int(sr)
                    prepared = prepare_backchannel_pcm(arr, sr_int)
                    _save_wav_atomic(path, prepared, sr_int)
                    with self._lock:
                        self._mem_cache[phrase] = (prepared, sr_int)
                    synthesized += 1
            except Exception as exc:
                logger.debug("Backchannel warm skipped for %r: %s", phrase, exc)
                break
        return synthesized

    def warm_async(self, tts_engine: Any, *, all_intents: bool = True) -> None:
        """Warm missing clips lazily in a single background daemon thread."""
        if tts_engine is None:
            return
        with self._lock:
            if self._warming:
                return
            self._warming = True

        def _bg() -> None:
            try:
                self.warm_sync(tts_engine, all_intents=all_intents)
            finally:
                with self._lock:
                    self._warming = False

        threading.Thread(target=_bg, name="perla-backchannels-warm", daemon=True).start()

    def pick(self, intent: str = "thinking") -> str:
        """Return the next Roman-Hinglish backchannel phrase for ``intent`` in round-robin order."""
        with self._lock:
            key, bucket = self._bucket_for_intent(intent)
            idx = self._intent_idx.get(key, 0) % len(bucket)
            phrase = bucket[idx]
            self._intent_idx[key] = (idx + 1) % len(bucket)
            if key == "thinking":
                self._idx = self._intent_idx[key]
            return phrase

    def _pick_cached_from_bucket(
        self,
        key: str,
        bucket: tuple[str, ...],
    ) -> Optional[tuple[np.ndarray, int]]:
        n = len(bucket)
        start_idx = self._intent_idx.get(key, self._idx if key == "thinking" else 0) % n
        for offset in range(n):
            phrase = bucket[(start_idx + offset) % n]
            cached = self._mem_cache.get(phrase)
            if cached is None:
                loaded = _load_wav(self._clip_path(phrase))
                if loaded is not None:
                    self._mem_cache[phrase] = loaded
                    cached = loaded
            if cached is not None:
                next_idx = (start_idx + offset + 1) % n
                self._intent_idx[key] = next_idx
                if key == "thinking":
                    self._idx = next_idx
                return cached
        return None

    def pick_audio(self, intent: str = "thinking") -> Optional[tuple[np.ndarray, int]]:
        """Return the next cached ``(samples, sample_rate)`` clip for ``intent`` (0ms), or fallback."""
        with self._lock:
            key, bucket = self._bucket_for_intent(intent)
            clip = self._pick_cached_from_bucket(key, bucket)
            if clip is not None:
                return clip
            if key != "thinking":
                fallback_bucket = self.intent_phrases.get("thinking") or self.phrases
                return self._pick_cached_from_bucket("thinking", fallback_bucket)
        return None

    def next_clip(self, intent: str = "thinking") -> Optional[tuple[np.ndarray, int]]:
        """Return the next cached ``(samples, sample_rate)`` clip in round-robin order (0ms), or None."""
        return self.pick_audio(intent=intent)


class BackchannelTimer:
    """
    Plays a subtle 0ms cached backchannel ONLY if an LLM call exceeds `delay_ms` (default 750ms)
    without yet emitting its first spoken clause, and is neither cancelled nor suppressed.
    """

    def __init__(
        self,
        *,
        bank: BackchannelBank,
        play_fn: Callable[[np.ndarray, int], None],
        delay_ms: int = 750,
        should_suppress: Optional[Callable[[], bool]] = None,
        intent: str = "thinking",
    ) -> None:
        self.bank = bank
        self.play_fn = play_fn
        self.delay_ms = max(50, int(delay_ms))
        self.should_suppress = should_suppress
        self.intent = (intent or "thinking").strip().lower()
        self._lock = threading.Lock()
        self._timer: Optional[threading.Timer] = None
        self._cancelled = False
        self._first_clause_emitted = False
        self._fired = False

    def start(self) -> None:
        with self._lock:
            if self._cancelled or self._first_clause_emitted or self._timer is not None:
                return
            timer = threading.Timer(self.delay_ms / 1000.0, self._on_timeout)
            timer.daemon = True
            self._timer = timer
            timer.start()

    def mark_first_clause(self) -> None:
        """Mark that the LLM emitted its first spoken clause — prevents backchannel from firing."""
        with self._lock:
            self._first_clause_emitted = True
            timer = self._timer
            self._timer = None
        if timer is not None:
            timer.cancel()

    def cancel(self) -> None:
        """Cancel pending backchannel (e.g. barge-in, mute, error, or turn completion)."""
        with self._lock:
            self._cancelled = True
            timer = self._timer
            self._timer = None
        if timer is not None:
            timer.cancel()

    def _on_timeout(self) -> None:
        with self._lock:
            if self._cancelled or self._first_clause_emitted or self._fired:
                return
            self._timer = None
            if self.should_suppress is not None:
                try:
                    if self.should_suppress():
                        return
                except Exception:
                    return
            clip = self.bank.pick_audio(intent=self.intent)
            if clip is None:
                return
            self._fired = True

        try:
            self.play_fn(clip[0], clip[1])
        except Exception as exc:
            logger.debug("Backchannel playback failed: %s", exc)

    @property
    def fired(self) -> bool:
        with self._lock:
            return self._fired
