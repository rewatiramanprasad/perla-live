"""100% Offline Neural TTS via `sherpa-onnx` (Piper VITS Hindi / Kokoro-82M).

Cross-platform (macOS, Windows, Linux), zero-cost offline speech synthesis:
  - Auto-discovers installed Piper VITS (`vits-piper-*` with `*.onnx`, `tokens.txt`,
    `espeak-ng-data`) OR Kokoro (`kokoro-*` with `model.onnx`, `voices.bin`,
    `tokens.txt`, `espeak-ng-data`) under `~/.perla/models/` (or explicit `model_dir`).
  - Safe no-op (`is_loaded == False`) when `sherpa_onnx` or model files are absent.
  - Pure-Python Roman-Hindi -> Devanagari transliteration helper for ~190 common
    Hinglish conversational words while preserving English & technical terms untouched.
  - Thread-safe lock guarding all `sherpa_onnx` calls, with cooperative `cancel_event`
    support inside generation callbacks and clean idempotent `close()`.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

import numpy as np

from perla.tts.speech_text import Script, prepare_speech_text
from perla.tts.text_cleaner import split_sentences
from perla.utils.model_provisioner import get_models_dir

logger = logging.getLogger(__name__)

_DEFAULT_SAMPLE_RATE = 22050
_STREAM_CHUNK_SAMPLES = 4096

# Known sherpa-onnx Kokoro multi-lang v1.0 Hindi speaker IDs
KOKORO_MULTI_LANG_HINDI_SPEAKERS: dict[str, int] = {
    "hf_alpha": 32,
    "hf_beta": 33,
    "hm_omega": 34,
    "hm_psi": 35,
}
DEFAULT_KOKORO_HINDI_SIDS: frozenset[int] = frozenset(KOKORO_MULTI_LANG_HINDI_SPEAKERS.values())


def _is_hindi_kokoro_speaker_name(name: str) -> bool:
    """Return True if a Kokoro speaker name denotes Hindi (e.g. `hf_alpha`, `hf_beta`, `hm_omega`)."""
    low = (name or "").strip().lower()
    if not low:
        return False
    return low.startswith(("hf_", "hm_", "hi_", "hi-")) or "hindi" in low


def _load_kokoro_speaker_map(model_dir: Path) -> dict[int, str]:
    """Load optional Kokoro speaker ID -> voice name metadata from `model_dir`."""
    mapping: dict[int, str] = {}
    for json_name in ("speaker_map.json", "voices.json", "speakers.json"):
        p = model_dir / json_name
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        if isinstance(data, list):
            for idx, item in enumerate(data):
                if isinstance(item, str) and item.strip():
                    mapping[idx] = item.strip()
        elif isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, int) and isinstance(k, str) and k.strip():
                    mapping[int(v)] = k.strip()
                elif str(k).isdigit() and isinstance(v, str) and v.strip():
                    mapping[int(k)] = v.strip()
        if mapping:
            return mapping

    for txt_name in ("voices.txt", "speakers.txt"):
        p = model_dir / txt_name
        if not p.is_file():
            continue
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        auto_idx = 0
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = re.split(r"[\s:=,\t]+", line)
            parts = [tok for tok in parts if tok]
            if len(parts) >= 2 and parts[0].isdigit():
                mapping[int(parts[0])] = parts[1]
            elif len(parts) >= 2 and parts[1].isdigit():
                mapping[int(parts[1])] = parts[0]
            else:
                mapping[auto_idx] = parts[0]
                auto_idx += 1
        if mapping:
            return mapping

    return mapping


@dataclass(frozen=True)
class OfflineTTSModelLayout:
    """Discovered on-disk layout for a sherpa-onnx Piper VITS or Kokoro offline TTS model."""

    kind: str  # "vits" | "kokoro"
    model_dir: Path
    model_path: Path
    tokens_path: Path
    data_dir: Optional[Path] = None
    voices_path: Optional[Path] = None
    lexicon_path: Optional[Path] = None
    is_hindi: bool = False
    is_multilingual: bool = False
    hindi_sids: frozenset[int] = frozenset()
    speaker_map: tuple[tuple[int, str], ...] = ()


def inspect_offline_tts_dir(
    model_dir: Path,
    *,
    sid: Optional[int] = None,
    speaker: Optional[str] = None,
    kokoro_hindi_sids: Optional[Iterable[int]] = None,
) -> Optional[OfflineTTSModelLayout]:
    """Inspect a single directory and return its Piper VITS or Kokoro layout if valid."""
    if not model_dir.is_dir():
        return None
    tokens = model_dir / "tokens.txt"
    if not tokens.is_file():
        return None

    espeak_dir = model_dir / "espeak-ng-data"
    data_dir = espeak_dir if espeak_dir.is_dir() else None
    lexicon = model_dir / "lexicon.txt"
    lexicon_path = lexicon if lexicon.is_file() else None

    # 1. Kokoro layout: model.onnx + voices.bin + tokens.txt + espeak-ng-data
    kokoro_model = model_dir / "model.onnx"
    kokoro_voices = model_dir / "voices.bin"
    if (
        kokoro_model.is_file()
        and kokoro_model.stat().st_size > 0
        and kokoro_voices.is_file()
        and kokoro_voices.stat().st_size > 0
        and data_dir is not None
    ):
        lname_dir = model_dir.name.lower()
        speaker_map_dict = _load_kokoro_speaker_map(model_dir)
        is_multilingual = any(
            tok in lname_dir for tok in ("multi-lang", "multi_lang", "multilang")
        )
        dir_is_hindi = any(tok in lname_dir for tok in ("hi_in", "hi-in", "hindi"))

        if kokoro_hindi_sids is not None:
            resolved_hindi_sids = frozenset(int(x) for x in kokoro_hindi_sids)
        else:
            from_meta = frozenset(
                s for s, name in speaker_map_dict.items() if _is_hindi_kokoro_speaker_name(name)
            )
            if from_meta:
                resolved_hindi_sids = from_meta
            elif is_multilingual:
                resolved_hindi_sids = DEFAULT_KOKORO_HINDI_SIDS
            else:
                resolved_hindi_sids = frozenset()

        if speaker is not None and str(speaker).strip():
            is_hindi = _is_hindi_kokoro_speaker_name(speaker)
        elif sid is not None:
            is_hindi = (int(sid) in resolved_hindi_sids) or dir_is_hindi
        else:
            is_hindi = dir_is_hindi

        return OfflineTTSModelLayout(
            kind="kokoro",
            model_dir=model_dir,
            model_path=kokoro_model,
            tokens_path=tokens,
            data_dir=data_dir,
            voices_path=kokoro_voices,
            lexicon_path=lexicon_path,
            is_hindi=is_hindi,
            is_multilingual=is_multilingual,
            hindi_sids=resolved_hindi_sids,
            speaker_map=tuple(sorted(speaker_map_dict.items())),
        )

    # 2. Piper VITS layout: *.onnx + tokens.txt + espeak-ng-data
    onnx_candidates = sorted(
        p for p in model_dir.glob("*.onnx") if p.is_file() and p.stat().st_size > 0
    )
    if onnx_candidates and data_dir is not None:
        # Prefer non-int8/fp16 or primary model matching directory name if multiple exist
        chosen = onnx_candidates[0]
        lname_dir = model_dir.name.lower()
        lname_file = chosen.name.lower()
        is_hindi = any(tok in lname_dir or tok in lname_file for tok in ("hi_in", "hi-in", "hindi"))
        return OfflineTTSModelLayout(
            kind="vits",
            model_dir=model_dir,
            model_path=chosen,
            tokens_path=tokens,
            data_dir=data_dir,
            lexicon_path=lexicon_path,
            is_hindi=is_hindi,
        )
    return None


def discover_offline_tts_layout(
    model_dir: Optional[str | Path] = None,
    *,
    models_dir: Optional[str | Path] = None,
) -> Optional[OfflineTTSModelLayout]:
    """Auto-discover a Piper VITS or Kokoro offline TTS model from explicit dir or `~/.perla/models/`."""
    if model_dir is not None and str(model_dir).strip():
        explicit = Path(model_dir).expanduser()
        layout = inspect_offline_tts_dir(explicit)
        if layout is not None:
            return layout
        # Also allow passing a parent directory containing vits-piper-* or kokoro-*
        if explicit.is_dir():
            return _scan_models_root(explicit)
        return None

    root = get_models_dir(models_dir)
    if not root.is_dir():
        return None
    return _scan_models_root(root)


def _scan_models_root(root: Path) -> Optional[OfflineTTSModelLayout]:
    # Prefer the provisioned Hindi Piper model, then other Piper VITS, then Kokoro
    preferred = root / "vits-piper-hi_IN-priyamvada-medium"
    layout = inspect_offline_tts_dir(preferred)
    if layout is not None:
        return layout

    for prefix in ("vits-piper-", "kokoro-"):
        for child in sorted(root.iterdir()):
            if child.is_dir() and child.name.lower().startswith(prefix):
                found = inspect_offline_tts_dir(child)
                if found is not None:
                    return found

    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        lname = child.name.lower()
        if "piper" in lname or "kokoro" in lname or "tts" in lname:
            found = inspect_offline_tts_dir(child)
            if found is not None:
                return found
    return None


def _parse_speed(base_speed: float, rate: Optional[str | float]) -> float:
    """Convert numeric speed or Edge-TTS percentage string (e.g. '+10%', '-5%') into sherpa speed."""
    speed = float(base_speed) if base_speed else 1.0
    if rate is None:
        return max(0.5, min(2.0, speed))
    if isinstance(rate, (int, float)):
        return max(0.5, min(2.0, float(rate)))
    raw = str(rate).strip()
    if not raw:
        return max(0.5, min(2.0, speed))
    if raw.endswith("%"):
        try:
            pct = float(raw[:-1].strip())
            return max(0.5, min(2.0, speed * (1.0 + pct / 100.0)))
        except ValueError:
            return max(0.5, min(2.0, speed))
    try:
        return max(0.5, min(2.0, float(raw)))
    except ValueError:
        return max(0.5, min(2.0, speed))


def _import_sherpa_onnx() -> Any:
    try:
        import sherpa_onnx  # type: ignore[import-untyped]

        return sherpa_onnx
    except Exception:
        return None


class SherpaOfflineTTSEngine:
    """100% offline neural TTS engine powered by `sherpa-onnx` (Piper VITS & Kokoro-82M)."""

    def __init__(
        self,
        model_dir: Optional[str | Path] = None,
        *,
        models_dir: Optional[str | Path] = None,
        speed: float = 1.0,
        sid: int = 0,
        speaker: Optional[str] = None,
        kokoro_hindi_sids: Optional[Iterable[int]] = None,
        num_threads: int = 2,
        provider: str = "cpu",
        transliterate_hinglish: bool = True,
        tts_factory: Optional[Callable[[OfflineTTSModelLayout, Any], Any]] = None,
    ) -> None:
        self.model_dir = str(model_dir).strip() if model_dir is not None and str(model_dir).strip() else None
        self.models_dir = Path(models_dir).expanduser() if models_dir is not None else None
        self.speed = max(0.5, min(2.0, float(speed)))
        self.sid = max(0, int(sid))
        self.speaker: Optional[str] = (speaker or "").strip() or None
        self.kokoro_hindi_sids: Optional[frozenset[int]] = (
            frozenset(int(x) for x in kokoro_hindi_sids) if kokoro_hindi_sids is not None else None
        )
        self.num_threads = max(1, int(num_threads))
        self.provider = (provider or "cpu").strip() or "cpu"
        self.transliterate_hinglish = bool(transliterate_hinglish)
        self._tts_factory = tts_factory

        self._lock = threading.Lock()
        self._tts: Any = None
        self._layout: Optional[OfflineTTSModelLayout] = None
        self._sample_rate: int = _DEFAULT_SAMPLE_RATE
        self._loaded: bool = False

    @property
    def is_loaded(self) -> bool:
        return bool(self._loaded and self._tts is not None)

    @property
    def layout(self) -> Optional[OfflineTTSModelLayout]:
        return self._layout

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def discover_model(self) -> Optional[OfflineTTSModelLayout]:
        """Discover a valid Piper VITS or Kokoro model without initializing ONNX."""
        return discover_offline_tts_layout(self.model_dir, models_dir=self.models_dir)

    def _resolve_speaker_sid(self, layout: OfflineTTSModelLayout) -> None:
        """Resolve named Kokoro speaker (e.g. `hf_alpha`, `hf_beta`) into numeric `self.sid`."""
        if not self.speaker or layout.kind != "kokoro":
            return
        wanted = self.speaker.strip().lower()
        for sid_num, name in layout.speaker_map:
            if name.strip().lower() == wanted:
                self.sid = int(sid_num)
                return
        if wanted in KOKORO_MULTI_LANG_HINDI_SPEAKERS and self.sid == 0:
            self.sid = KOKORO_MULTI_LANG_HINDI_SPEAKERS[wanted]

    def _is_hindi_active(self, layout: Optional[OfflineTTSModelLayout] = None) -> bool:
        """Return True when the active layout + speaker/sid speaks Hindi (triggers transliteration)."""
        lay = layout if layout is not None else self._layout
        if lay is None:
            return False
        if lay.is_hindi:
            return True
        if lay.kind == "kokoro":
            if self.speaker and _is_hindi_kokoro_speaker_name(self.speaker):
                return True
            if self.kokoro_hindi_sids is not None:
                return self.sid in self.kokoro_hindi_sids
            if lay.hindi_sids and self.sid in lay.hindi_sids:
                return True
        return False

    @property
    def is_hindi_speaker(self) -> bool:
        return self._is_hindi_active()

    def load(self) -> bool:
        """Load the discovered `sherpa-onnx` offline TTS model. Safe no-op if unavailable."""
        with self._lock:
            if self._loaded and self._tts is not None:
                return True

            layout = self.discover_model()
            if layout is None:
                self._loaded = False
                self._layout = None
                self._tts = None
                logger.debug("SherpaOfflineTTSEngine: no offline TTS model found (safe no-op)")
                return False

            self._resolve_speaker_sid(layout)

            if self._tts_factory is not None:
                try:
                    tts = self._tts_factory(layout, None)
                except Exception as exc:
                    logger.warning("SherpaOfflineTTSEngine custom factory failed: %s", exc)
                    self._loaded = False
                    self._tts = None
                    return False
                if tts is None:
                    self._loaded = False
                    self._tts = None
                    return False
                self._tts = tts
                self._layout = layout
                self._sample_rate = int(getattr(tts, "sample_rate", _DEFAULT_SAMPLE_RATE) or _DEFAULT_SAMPLE_RATE)
                self._loaded = True
                return True

            sherpa_onnx = _import_sherpa_onnx()
            if sherpa_onnx is None or not hasattr(sherpa_onnx, "OfflineTts"):
                self._loaded = False
                self._layout = layout
                self._tts = None
                logger.debug("SherpaOfflineTTSEngine: sherpa_onnx not installed (safe no-op)")
                return False

            try:
                config = self._build_sherpa_config(sherpa_onnx, layout)
                tts = sherpa_onnx.OfflineTts(config)
            except Exception as exc:
                logger.warning("SherpaOfflineTTSEngine failed to load %s: %s", layout.model_dir, exc)
                self._loaded = False
                self._tts = None
                return False

            self._tts = tts
            self._layout = layout
            self._sample_rate = int(getattr(tts, "sample_rate", _DEFAULT_SAMPLE_RATE) or _DEFAULT_SAMPLE_RATE)
            self._loaded = True
            logger.info(
                "Loaded SherpaOfflineTTSEngine (%s) from %s (sr=%d, sid=%d, hindi=%s)",
                layout.kind,
                layout.model_dir,
                self._sample_rate,
                self.sid,
                self._is_hindi_active(layout),
            )
            return True

    def _build_sherpa_config(self, sherpa_onnx: Any, layout: OfflineTTSModelLayout) -> Any:
        if layout.kind == "kokoro":
            kokoro_kwargs: dict[str, Any] = {
                "model": str(layout.model_path),
                "voices": str(layout.voices_path or ""),
                "tokens": str(layout.tokens_path),
                "data_dir": str(layout.data_dir or ""),
                "lexicon": str(layout.lexicon_path or ""),
            }
            dict_dir = layout.model_dir / "dict"
            if dict_dir.is_dir():
                kokoro_kwargs["dict_dir"] = str(dict_dir)
            if self._is_hindi_active(layout):
                kokoro_kwargs["lang"] = "hi"
            try:
                kokoro_cfg = sherpa_onnx.OfflineTtsKokoroModelConfig(**kokoro_kwargs)
            except TypeError:
                kokoro_kwargs.pop("dict_dir", None)
                kokoro_kwargs.pop("lang", None)
                kokoro_cfg = sherpa_onnx.OfflineTtsKokoroModelConfig(**kokoro_kwargs)
            model_cfg = sherpa_onnx.OfflineTtsModelConfig(
                kokoro=kokoro_cfg,
                num_threads=self.num_threads,
                provider=self.provider,
                debug=False,
            )
        else:
            vits_cfg = sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(layout.model_path),
                tokens=str(layout.tokens_path),
                data_dir=str(layout.data_dir or ""),
                lexicon=str(layout.lexicon_path or ""),
            )
            model_cfg = sherpa_onnx.OfflineTtsModelConfig(
                vits=vits_cfg,
                num_threads=self.num_threads,
                provider=self.provider,
                debug=False,
            )
        return sherpa_onnx.OfflineTtsConfig(model=model_cfg, max_num_sentences=1)

    def _prepare_text(self, text: str) -> str:
        cleaned = (text or "").strip()
        if not cleaned:
            return ""
        if not self._is_hindi_active():
            return prepare_speech_text(cleaned, Script.ROMAN)
        return prepare_speech_text(cleaned, Script.HINDI if self.transliterate_hinglish else Script.AS_WRITTEN)

    def _generate_locked(
        self,
        text: str,
        *,
        speed: float,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[np.ndarray, int]:
        if self._tts is None:
            raise RuntimeError("SherpaOfflineTTSEngine is not loaded.")
        if cancel_event is not None and cancel_event.is_set():
            return np.zeros(0, dtype=np.float32), self._sample_rate

        def _callback(_samples: Any, _progress: float) -> int:
            if cancel_event is not None and cancel_event.is_set():
                return 0
            return 1

        try:
            audio = self._tts.generate(
                text,
                sid=self.sid,
                speed=speed,
                callback=_callback,
            )
        except TypeError:
            # Compatibility with minimal test doubles that do not accept callback/sid/speed
            audio = self._tts.generate(text)

        if cancel_event is not None and cancel_event.is_set():
            return np.zeros(0, dtype=np.float32), self._sample_rate

        samples = getattr(audio, "samples", audio)
        sr = int(getattr(audio, "sample_rate", self._sample_rate) or self._sample_rate)
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        return arr, sr

    def synthesize(
        self,
        text: str,
        *,
        rate: Optional[str | float] = None,
        pitch: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[np.ndarray, int]:
        """Synthesize `text` offline into `(float32_samples, sample_rate)`."""
        _ = pitch  # sherpa-onnx VITS/Kokoro controls prosody via speed/length_scale
        if not self.is_loaded:
            if not self.load():
                raise RuntimeError("SherpaOfflineTTSEngine model is not available.")

        if cancel_event is not None and cancel_event.is_set():
            return np.zeros(0, dtype=np.float32), self._sample_rate

        prepared = self._prepare_text(text)
        if not prepared:
            return np.zeros(0, dtype=np.float32), self._sample_rate

        eff_speed = _parse_speed(self.speed, rate)
        with self._lock:
            if not self._loaded or self._tts is None:
                raise RuntimeError("SherpaOfflineTTSEngine is closed.")
            return self._generate_locked(prepared, speed=eff_speed, cancel_event=cancel_event)

    def synthesize_stream(
        self,
        text: str,
        *,
        cancel_event: Optional[threading.Event] = None,
        rate: Optional[str | float] = None,
        pitch: Optional[str] = None,
    ) -> Iterator[tuple[np.ndarray, int]]:
        """Yield `(float32_chunk, sample_rate)` incrementally with cooperative cancellation."""
        _ = pitch
        if not self.is_loaded:
            if not self.load():
                raise RuntimeError("SherpaOfflineTTSEngine model is not available.")

        cleaned = (text or "").strip()
        if not cleaned:
            return

        sentences = split_sentences(cleaned) or [cleaned]
        eff_speed = _parse_speed(self.speed, rate)

        for sentence in sentences:
            if cancel_event is not None and cancel_event.is_set():
                return
            prepared = self._prepare_text(sentence)
            if not prepared:
                continue
            with self._lock:
                if not self._loaded or self._tts is None:
                    return
                samples, sr = self._generate_locked(
                    prepared,
                    speed=eff_speed,
                    cancel_event=cancel_event,
                )
            if samples.size == 0:
                continue
            for offset in range(0, samples.size, _STREAM_CHUNK_SAMPLES):
                if cancel_event is not None and cancel_event.is_set():
                    return
                chunk = samples[offset : offset + _STREAM_CHUNK_SAMPLES]
                if chunk.size > 0:
                    yield chunk, sr

    def close(self) -> None:
        """Release ONNX TTS resources cleanly (idempotent)."""
        with self._lock:
            self._tts = None
            self._loaded = False
