"""Spoken phrases that control English practice, tolerant of how a recogniser spells them."""

from __future__ import annotations

import re
from typing import Optional

_TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
_WAKE_RE = re.compile(r"^(?:(?:hey|hi|ok|okay|a)\s+)?(?:perla|pearla|parla|purla|paula|perler)\b\s*")
_LEAD_RE = re.compile(r"^(?:(?:please|chalo|accha|acha|ok|okay|ab|now|so|and)\s+)+")
_TAIL_RE = re.compile(r"(?:\s+(?:please|perla|na|yaar|now|ab))+$")

_ENGLISH = r"(?:spoken\s+)?(?:english|inglish|angrezi)(?:\s+(?:speaking|spoken|interview|ki|ka|bolne\s+ki))?"
_PRACTICE = r"practi[cs]e(?:\s+(?:session|mode))?"
_BEGIN = r"(?:start|begin|let'?s|do|i\s+want\s+to|i\s+wanna|mujhe|hum|humko)"
_GO = (
    r"(?:on|start|shuru|chalu|begin|karo|karna|karni|karte|karein|kare|karao|karwao|kar|do|kardo|de|hai|hain|"
    r"with\s+me)"
)
_START_RE = re.compile(
    rf"(?:{_BEGIN}\s+)*(?:(?:an?|my|the)\s+)?{_ENGLISH}\s+{_PRACTICE}(?:\s+{_GO})*"
    rf"|(?:{_BEGIN}\s+)*practi[cs]e\s+(?:my\s+)?(?:spoken\s+)?english(?:\s+speaking)?(?:\s+{_GO})*"
)

_END = r"(?:stop|end|exit|quit|close|finish|cancel)"
_BAND = r"(?:b[aeu]n+(?:d|dh|t|ned|de)?|khatam|khatm|stop|end|off|cancel|rok|roko)"
_DO = r"(?:karo|caro|koro|karna|karni|karein|kar|do|kardo|de|dijiye|hai)"
_STOP = (
    rf"(?:{_END}\s+(?:(?:the|this|my)\s+)?(?:{_ENGLISH}\s+)?{_PRACTICE}(?:\s+{_DO})*"
    rf"|(?:{_ENGLISH}\s+)?{_PRACTICE}\s+(?:ko\s+)?{_BAND}(?:\s+{_DO})*)"
)
_STOP_RE = re.compile(_STOP)
_STOP_AT_END_RE = re.compile(rf"(?:^|\s)(?P<phrase>{_STOP})$")
_NOT_A_COMMAND_AFTER = frozenset(
    "not never don't didn't won't can't to i we you they he she should would will could did".split()
)
_BARE_STOPS = frozenset(
    {
        "stop",
        "stop it",
        "stop karo",
        "band karo",
        "band kar do",
        "bas karo",
        "ruk jao",
        "exit",
        "quit",
        "cancel",
        "go to sleep",
        "so jao",
        "chup",
        "chup karo",
        "chup ho jao",
        "shut up",
    }
)

_DONE_AT_END_RE = re.compile(
    r"(?:^|\s)(?:(?:and|so|ok|okay)\s+)*(?:"
    r"(?:that'?s|that\s+is|this\s+is|it'?s)\s+(?:my\s+(?:final\s+|full\s+|complete\s+)?answer"
    r"|all\s+(?:from|for)\s+my\s+(?:side|answer))"
    r"|(?:my\s+)?answer\s+(?:is\s+)?(?:complete|completed|done|over|finished)"
    r"|mer[aei]\s+(?:answer|jawab|jawaab|javab)\s+(?:khatam|khatm|complete|poora|pura|ho\s+gaya)"
    r"(?:\s+(?:ho\s+gaya|hogaya|hua|hai))*"
    r"|(?:(?:bas|bus|bass|buss|but)\s+(?:itna|itana|itne|itni|etna|idna)|(?:bas|bus|bass|buss)\s+it\s+(?:na|nah|now|not))"
    r"\s+(?:hi|he|hee|hai|hey|high|i)(?:\s+(?:hai|hey|he|tha))?"
    r"|(?:bas|bus|bass|buss)\s+it\s+nahi"
    r")$"
)

_REPEAT_RE = re.compile(
    r"(?:can\s+you\s+|could\s+you\s+)?(?:repeat|say)(?:\s+(?:the|that|this|it|question|sawaal|sawal|again|karo|kar|do))*"
    r"|what\s+(?:was|is)\s+the\s+question(?:\s+again)?"
    r"|(?:(?:question|sawaal|sawal|sentence)\s+)?(?:(?:ph|f)ir\s*s[ei]|d[ou]\s*bara|wapas)\s+(?:bolo|batao|bolna|batana|repeat\s+karo)"
    r"|(?:question|sawaal|sawal)\s+d[ou]\s*bara"
    r"|(?:question|sawaal|sawal)\s+(?:kya\s+tha|repeat\s+karo|batao|bolo)"
)

_WHOSE = r"(?:meri|mere|mera|saari|sari|sab|all|my|the)"
_FILES = r"(?:recordings?|audios?|files?)"
_DELETE_RE = re.compile(
    rf"(?:delete|remove|erase|clear)\s+(?:(?:{_WHOSE}|of)\s+)*(?:english\s+)?practi[cs]e\s+{_FILES}"
    rf"|(?:{_WHOSE}\s+)*(?:english\s+)?practi[cs]e\s+(?:(?:ki|ke|ka|{_WHOSE})\s+)*{_FILES}\s+(?:ko\s+)?"
    rf"(?:delete|remove|clear|hata|hatao|mita|saaf)(?:\s+{_DO})*"
)

_HEARD_RIGHT_RE = re.compile(r"\b(?:sahi\s+suna|yahi\s+bol[aei]|yehi\s+bol[aei]|that'?s\s+right)\b")
_HEARD_WRONG_RE = re.compile(
    r"\b(?:galat|wrong|(?:sahi|theek|thik)\s+(?:nahi|nahin|nai)|(?:nahi|nahin|nai)\s+(?:bol[aei]|suna|kaha)"
    r"|(?:didn't|did\s+not)\s+say)\b"
)
_NO_WORDS = frozenset("nahi nahin nai nay no nope not na".split())
_YES_WORDS = frozenset(
    "haan han haa haanji hanji yes yeah yep yup ji sahi right correct bilkul ok okay theek thik".split()
)


def words(text: str) -> list[str]:
    return [m.group().lower().replace("’", "'") for m in _TOKEN_RE.finditer(text or "")]


def _command(text: str) -> str:
    """Whole utterance in lower case without punctuation, wake phrase or polite words."""
    out = _WAKE_RE.sub("", " ".join(words(text)))
    return _TAIL_RE.sub("", _LEAD_RE.sub("", out))


def is_start(text: str) -> bool:
    return _START_RE.fullmatch(_command(text)) is not None


def is_stop(text: str, *, in_practice: bool = False) -> bool:
    """True for "stop practice"; inside practice also for a plain "stop" or at the end of an answer."""
    command = _command(text)
    if _STOP_RE.fullmatch(command):
        return True
    if not in_practice:
        return False
    if command in _BARE_STOPS:
        return True
    match = _STOP_AT_END_RE.search(command)
    if match is None:
        return False
    before = command[: match.start("phrase")].split()
    return not before or before[-1] not in _NOT_A_COMMAND_AFTER


def is_repeat(text: str) -> bool:
    return _REPEAT_RE.fullmatch(_command(text)) is not None


def is_delete_recordings(text: str) -> bool:
    return _DELETE_RE.fullmatch(_command(text)) is not None


def mentions_english(text: str) -> bool:
    return re.search(r"\b(?:english|inglish|angrezi)\b", _command(text)) is not None


def strip_wake(text: str) -> tuple[str, bool]:
    """Cut a leading "Hey Perla" off. The second value says whether there was one."""
    found = list(_TOKEN_RE.finditer(text or ""))
    match = _WAKE_RE.match(" ".join(words(text)))
    if match is None:
        return text, False
    skipped = len(match.group().split())
    return (text[found[skipped].start() :] if skipped < len(found) else ""), True


def split_done(text: str) -> tuple[str, bool]:
    """Cut a closing "that's my answer" / "bas itna hi" off an answer."""
    tokens = list(_TOKEN_RE.finditer(text or ""))
    match = _DONE_AT_END_RE.search(" ".join(words(text)))
    if match is None:
        return text, False
    kept = len(match.string[: match.start()].split())
    return text[: tokens[kept].start()].rstrip(" ,.;:-"), True


def parse_yes_no(text: str) -> Optional[bool]:
    """Answer to "Sahi suna?": True, False, or None when it is neither."""
    said = " ".join(words(text))
    if _HEARD_WRONG_RE.search(said):
        return False
    if _HEARD_RIGHT_RE.search(said):
        return True
    first = said.split(" ", 1)[0]
    if first in _NO_WORDS:
        return False
    return True if first in _YES_WORDS else None
