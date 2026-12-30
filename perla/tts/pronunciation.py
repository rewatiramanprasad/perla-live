"""The user's own dictionary for names and terms, on top of a small default one."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

logger = logging.getLogger(__name__)

_DEFAULT_FILE = Path(__file__).with_name("pronunciations.yaml")
_PART_OF_WORD = r"[\w\u0900-\u097f]"


@dataclass(frozen=True)
class Spoken:
    roman: str
    hindi: str


@dataclass(frozen=True)
class Dictionary:
    words: dict[str, Spoken]
    pattern: Optional[re.Pattern[str]]

    def replace(self, text: str, say: Callable[[Spoken], str]) -> str:
        """Replace whole words; links, paths, file names and code names stay as they are."""
        if self.pattern is None:
            return text
        from perla.tts.qwen3_tts import _PROTECTED_SPAN_RE

        def _plain(part: str) -> str:
            assert self.pattern is not None
            return self.pattern.sub(lambda match: say(self.words[match.group(0).lower()]), part)

        out, position = [], 0
        for span in _PROTECTED_SPAN_RE.finditer(text):
            whole = self.words.get(span.group(0).lower())  # an entry such as "Node.js"
            out += [_plain(text[position : span.start()]), say(whole) if whole else span.group(0)]
            position = span.end()
        return "".join([*out, _plain(text[position:])])


def user_file() -> Path:
    return Path.home() / ".perla" / "pronunciations.yaml"


def _version(path: Path) -> tuple[int, int]:
    try:
        stat = path.stat()
    except OSError:
        return (0, 0)
    return (stat.st_mtime_ns, stat.st_size)


def _entry(value: Any) -> Optional[Spoken]:
    if isinstance(value, dict):
        roman, hindi = value.get("roman"), value.get("hindi")
        roman, hindi = roman or hindi, hindi or roman
    else:
        roman = hindi = value
    if not all(isinstance(said, str) and said.strip() for said in (roman, hindi)):
        return None
    return Spoken(str(roman).strip(), str(hindi).strip())


def _read(path: Path) -> dict[str, Spoken]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, yaml.YAMLError) as exc:
        logger.warning("Pronunciation file %s cannot be read: %s", path.name, type(exc).__name__)
        return {}
    entries = data.items() if isinstance(data, dict) else ()
    words = {str(word).strip().lower(): _entry(value) for word, value in entries if isinstance(word, str)}
    good = {word: spoken for word, spoken in words.items() if word and spoken is not None}
    if not isinstance(data, dict) or len(good) < len(data):
        logger.warning("Pronunciation file %s has lines that are not 'word: how to say it'", path.name)
    return good


@lru_cache(maxsize=4)
def _load(path: Path, _file_version: tuple[int, int]) -> Dictionary:
    words = {**_read(_DEFAULT_FILE), **_read(path)}
    if not words:
        return Dictionary({}, None)
    longest_first = "|".join(re.escape(word) for word in sorted(words, key=len, reverse=True))
    pattern = re.compile(rf"(?<!{_PART_OF_WORD})(?:{longest_first})(?!{_PART_OF_WORD})", re.IGNORECASE)
    return Dictionary(words, pattern)


def dictionary() -> Dictionary:
    """The current dictionary; an edited file is read again by itself."""
    path = user_file()
    return _load(path, _version(path))
