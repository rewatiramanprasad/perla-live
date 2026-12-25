"""Local Apple Silicon MLX Qwen3-TTS engine (VoiceDesign, CustomVoice, or Base cloning)."""

from __future__ import annotations

import gc
import logging
import threading
import time
from typing import Callable, Iterator, Optional

import numpy as np

from perla.stt.whisper_mlx import (
    DEFAULT_MLX_CACHE_LIMIT_MB,
    clear_mlx_cache,
    configure_mlx_cache_limit,
)
from perla.tts.text_cleaner import split_sentences

logger = logging.getLogger(__name__)

DEFAULT_QWEN3_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit"
DEFAULT_QWEN3_INSTRUCT = (
    "A warm, friendly young Indian woman speaking naturally and cheerfully "
    "in a clear, relaxed conversational tone."
)


class Qwen3TTSEngine:
    """
    100% free, local Apple Silicon MLX Qwen3-TTS synthesizer via `mlx-audio`.

    Supports all three Qwen3-TTS model types automatically via `model.generate()`:
    - VoiceDesign (`1.7B-VoiceDesign-4bit`): describe the target voice in `instruct`.
    - CustomVoice (`0.6B/1.7B-CustomVoice-4bit`): pick a built-in `voice` + style `instruct`.
    - Base (`0.6B/1.7B-Base-4bit`): zero-shot voice cloning via `ref_audio` + `ref_text`.
    """

    def __init__(
        self,
        model: str = DEFAULT_QWEN3_MODEL,
        voice: Optional[str] = None,
        instruct: str = DEFAULT_QWEN3_INSTRUCT,
        lang_code: str = "english",
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        *,
        idle_unload_seconds: float = 0.0,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self.model_name = model
        self.voice = voice
        self.instruct = instruct
        self.lang_code = lang_code
        self.ref_audio = ref_audio
        self.ref_text = ref_text
        self.idle_unload_seconds = max(0.0, float(idle_unload_seconds))
        self._clock_fn = clock_fn or time.monotonic
        self._model = None
        self._last_used_at: float = 0.0
        self._lock = threading.Lock()

    def load(self) -> bool:
        """Load the MLX Qwen3-TTS model into unified memory (downloads once if missing)."""
        with self._lock:
            if self._model is not None:
                self._last_used_at = float(self._clock_fn())
                return True
            try:
                from mlx_audio.tts.utils import load_model

                configure_mlx_cache_limit(DEFAULT_MLX_CACHE_LIMIT_MB * 1024 * 1024)
                logger.info("Loading Qwen3-TTS MLX model: %s", self.model_name)
                model = load_model(self.model_name)
                clear_mlx_cache()
            except Exception as exc:
                logger.warning("Qwen3-TTS MLX model failed to load %s: %s", self.model_name, exc)
                self._model = None
                return False
            if model is None:
                self._model = None
                return False
            self._model = model
            self._last_used_at = float(self._clock_fn())
            logger.info("Qwen3-TTS MLX model ready (sr=%s)", getattr(self._model, "sample_rate", 24000))
            return True

    def _unload_locked(self) -> bool:
        if self._model is None:
            return False
        self._model = None
        gc.collect()
        clear_mlx_cache()
        logger.info("Unloaded Qwen3-TTS MLX model to reclaim RAM")
        return True

    def unload(self) -> bool:
        """Release Qwen3-TTS MLX weights and Metal cache buffers."""
        with self._lock:
            return self._unload_locked()

    def maybe_unload_if_idle(self, now: Optional[float] = None) -> bool:
        """Unload Qwen3-TTS MLX weights when unused longer than `idle_unload_seconds` (0 disables)."""
        with self._lock:
            if self._model is None or self.idle_unload_seconds <= 0.0 or self._last_used_at <= 0.0:
                return False
            current = float(self._clock_fn()) if now is None else float(now)
            if (current - self._last_used_at) >= self.idle_unload_seconds:
                return self._unload_locked()
            return False

    def close(self) -> None:
        """Close Qwen3-TTS engine cleanly (idempotent)."""
        self.unload()

    def _generate_sentence_locked(
        self,
        sentence: str,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[list[np.ndarray], int]:
        if self._model is None:
            raise RuntimeError("Qwen3-TTS not loaded. Call load() first.")
        sr = int(getattr(self._model, "sample_rate", 24000))
        if cancel_event is not None and cancel_event.is_set():
            return [], sr

        kwargs: dict = {
            "text": sentence,
            "lang_code": self.lang_code or "auto",
            "verbose": False,
        }
        if self.voice:
            kwargs["voice"] = self.voice
        if self.instruct:
            kwargs["instruct"] = self.instruct
        if self.ref_audio:
            kwargs["ref_audio"] = self.ref_audio
        if self.ref_text:
            kwargs["ref_text"] = self.ref_text

        chunks: list[np.ndarray] = []
        try:
            for result in self._model.generate(**kwargs):
                if cancel_event is not None and cancel_event.is_set():
                    break
                if getattr(result, "sample_rate", None):
                    sr = int(result.sample_rate)
                audio = np.asarray(result.audio, dtype=np.float32).reshape(-1)
                if audio.size > 0:
                    chunks.append(audio)
        finally:
            self._last_used_at = float(self._clock_fn())
            clear_mlx_cache()

        return chunks, sr

    def synthesize_stream(
        self,
        text: str,
        *,
        cancel_event: Optional[threading.Event] = None,
        rate: Optional[str | float] = None,
        pitch: Optional[str] = None,
    ) -> Iterator[tuple[np.ndarray, int]]:
        """Yield `(audio_f32, sample_rate)` progressively per sentence/clause with barge-in cancel."""
        _ = (rate, pitch)
        if cancel_event is not None and cancel_event.is_set():
            return

        cleaned = (text or "").strip()
        if not cleaned:
            return

        if self._model is None:
            if self.load() is False or self._model is None:
                raise RuntimeError("Qwen3-TTS not loaded. Call load() first.")

        sentences = split_sentences(cleaned, max_chars=220) or [cleaned]
        for sentence in sentences:
            if cancel_event is not None and cancel_event.is_set():
                return
            with self._lock:
                if self._model is None:
                    return
                chunks, sr = self._generate_sentence_locked(
                    sentence,
                    cancel_event=cancel_event,
                )
            for audio in chunks:
                if cancel_event is not None and cancel_event.is_set():
                    return
                if audio.size > 0:
                    yield audio, sr

    def synthesize(
        self,
        text: str,
        *,
        cancel_event: Optional[threading.Event] = None,
        rate: Optional[str | float] = None,
        pitch: Optional[str] = None,
    ) -> tuple[np.ndarray, int]:
        """
        Synthesize speech audio locally on Apple Silicon Metal.

        Returns:
            (audio_samples_float32, sample_rate)
        """
        sr = int(getattr(self._model, "sample_rate", 24000))
        cleaned = (text or "").strip()
        if not cleaned or (cancel_event is not None and cancel_event.is_set()):
            return np.zeros(0, dtype=np.float32), sr

        if self._model is None:
            if self.load() is False or self._model is None:
                raise RuntimeError("Qwen3-TTS not loaded. Call load() first.")
            sr = int(getattr(self._model, "sample_rate", 24000))

        chunks: list[np.ndarray] = []
        for audio, chunk_sr in self.synthesize_stream(
            cleaned,
            cancel_event=cancel_event,
            rate=rate,
            pitch=pitch,
        ):
            sr = chunk_sr
            if audio.size > 0:
                chunks.append(audio)

        if not chunks:
            return np.zeros(0, dtype=np.float32), sr
        if len(chunks) == 1:
            return chunks[0].astype(np.float32, copy=False), sr
        return np.concatenate(chunks).astype(np.float32), sr

    @property
    def is_loaded(self) -> bool:
        return self._model is not None
