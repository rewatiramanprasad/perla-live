"""The one step that prepares text for a voice, so that each voice gets a script it can read.

Which script a voice needs is decided in its engine:
  Hindi voices (Swara, Sarvam hi-IN, Lekha, Hindi Piper/Kokoro, Chatterbox hi)  -> HINDI
  English voices (Neerja, Chatterbox Turbo, English Kokoro and macOS voices)    -> ROMAN
  voices that read both, or that the user set up without conversion             -> AS_WRITTEN
"""

from __future__ import annotations

import enum
import re
from typing import Callable, Optional

from perla.tts.pronunciation import dictionary

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_FIRST_MARK = 0xE000  # private characters stand in for dictionary words while the text is changed
_MARK_RE = re.compile(r"[\ue000-\uf8ff]")
_ROMAN_FIXES = (("में", "mein"),)  # letter by letter this would become the English word "men"


class Script(enum.Enum):
    HINDI = "hindi"  # Hindi words in Devanagari, English words in Latin letters
    ROMAN = "roman"  # Latin letters only
    AS_WRITTEN = "as written"


def prepare_speech_text(
    text: str, script: Script, *, respell: Optional[Callable[[str], str]] = None
) -> str:
    """Write `text` in `script` and apply the dictionary. `respell` never touches dictionary words."""
    if not text:
        return ""
    words = dictionary()
    if script is Script.HINDI:
        from perla.tts.qwen3_tts import to_dual_script

        # The dictionary comes second: the rules for words like "use" look at their real neighbours
        converted = to_dual_script(text, keep=frozenset(words.words))
        return words.replace(converted, lambda spoken: spoken.hindi)

    said: list[str] = []

    def _mark(spoken) -> str:
        said.append(spoken.roman)
        return chr(_FIRST_MARK + len(said) - 1)

    out = words.replace(_MARK_RE.sub("", text), _mark)
    if script is Script.ROMAN and _DEVANAGARI_RE.search(out):
        from perla.stt.whisper_mlx import devanagari_to_roman

        for hindi, roman in _ROMAN_FIXES:
            out = re.sub(rf"(?<![\u0900-\u097f]){hindi}(?![\u0900-\u097f])", roman, out)
        out = devanagari_to_roman(out)
    if respell is not None:
        out = respell(out)
    return _MARK_RE.sub(lambda mark: said[ord(mark.group(0)) - _FIRST_MARK], out)
