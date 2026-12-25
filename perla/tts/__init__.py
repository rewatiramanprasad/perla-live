"""Text-to-speech engines and speech text preprocessing."""

from perla.tts.backchannels import (
    BackchannelBank,
    BackchannelTimer,
    classify_backchannel_intent,
)
from perla.tts.chatterbox_tts import ChatterboxTTSEngine
from perla.tts.edge_tts_engine import EdgeTTSEngine
from perla.tts.kokoro_tts import KokoroTTSEngine
from perla.tts.macos_fallback import MacOSFallbackTTS
from perla.tts.qwen3_tts import Qwen3TTSEngine
from perla.tts.sarvam_tts import (
    SarvamFallbackError,
    SarvamTTSEngine,
    resolve_sarvam_api_key,
)
from perla.tts.sherpa_tts import SherpaOfflineTTSEngine
from perla.tts.text_cleaner import (
    classify_speech_prosody,
    clean_for_speech,
    condense_for_speech,
    split_sentences,
)

__all__ = [
    "BackchannelBank",
    "BackchannelTimer",
    "ChatterboxTTSEngine",
    "EdgeTTSEngine",
    "KokoroTTSEngine",
    "MacOSFallbackTTS",
    "Qwen3TTSEngine",
    "SarvamFallbackError",
    "SarvamTTSEngine",
    "SherpaOfflineTTSEngine",
    "classify_backchannel_intent",
    "classify_speech_prosody",
    "clean_for_speech",
    "condense_for_speech",
    "resolve_sarvam_api_key",
    "split_sentences",
]
