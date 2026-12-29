"""What the AI is asked about one practice answer, and what is kept from its reply."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Optional

from perla.english.phrases import words
from perla.mentor.prompts import parse_and_strip_trailer
from perla.stt.whisper_mlx import devanagari_to_roman

EVAL_TAG = "ENGLISH_EVAL"
MAX_ATTEMPTS = 3
MAX_LANGUAGE_POINTS = 2
_MAX_CONTENT_SENTENCES = 2
_MAX_HEARD_WORDS = 30

_TURN_RE = re.compile(r"\[English Practice #([\w-]+):")

# Things a transcript cannot show, or that would not help the learner
_IGNORED_KINDS = ("pronunciation", "accent", "filler", "punctuation", "spelling", "capital")

_SUBJECT = r"(?:english|language|grammar|fluency|aapka|aapki|your)"
_BANNED_CLAIM_RE = re.compile(
    # "no mistakes", in either language
    r"\b(?:no|zero|without|bina)\s+(?:\w+\s+){0,2}(?:mistakes?|galti\w*)\b"
    r"|\b(?:no|zero)\s+(?:\w+\s+){0,2}errors?\b"
    r"|\bkoi\s+(?:\w+\s+){0,2}(?:mistakes?|errors?|galti\w*)\s+(?:\w+\s+)?nah?i\w*\b"
    r"|\b(?:mistake|error)[\s-]free\b|\bflawless\b|(?<!present )(?<!past )(?<!future )\bperfect\b"
    # things a transcript cannot show
    r"|\b(?:accent|pronunciation|pronounce\w*|uchcharan|fillers?)\b"
    # scores and levels
    r"|\b(?:cefr|ielts|toefl)\b|\bband\s+\d|\blevel\s+[abc][12]\b|\b[abc][12]\s+level\b"
    rf"|\b{_SUBJECT}\s+(?:\w+\s+){{0,2}}(?:scores?|marks|rating)\b"
    r"|\b(?:scores?|marks|rating)\W+(?:\w+\W+){0,2}\d"
    r"|\b\d+(?:\.\d+)?\s*(?:/|out\s+of)\s*(?:5|10|100)\b",
    re.IGNORECASE,
)
_SENTENCE_END_RE = re.compile(r"(?<=[.!?।])\s+")
_CONTRACTIONS = (
    (re.compile(r"^(?:can't|cannot)$"), "can not"),
    (re.compile(r"^won't$"), "will not"),
    (re.compile(r"^(\w+)n't$"), r"\1 not"),
    (re.compile(r"^(\w+)'m$"), r"\1 am"),
    (re.compile(r"^(\w+)'re$"), r"\1 are"),
    (re.compile(r"^(\w+)'ve$"), r"\1 have"),
    (re.compile(r"^(\w+)'ll$"), r"\1 will"),
)

_DIGITS = {
    word: str(n)
    for n, word in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())
}


@dataclass(frozen=True)
class LanguagePoint:
    heard: str
    target: str
    kind: str = "other"
    why: str = ""


@dataclass(frozen=True)
class Feedback:
    content: str = ""
    points: list[LanguagePoint] = field(default_factory=list)
    language_ok: bool = False  # False when the hidden trailer was missing or broken


def tokens(text: str) -> list[str]:
    """Words for comparing sentences: no case, punctuation, contraction or "5"/"five" differences."""
    out: list[str] = []
    for word in words(text):
        for pattern, full in _CONTRACTIONS:
            word = pattern.sub(full, word)
        out.extend(_DIGITS.get(w, w) for w in word.split())
    return out


def practice_turn_in_prompt(prompt: str) -> Optional[str]:
    """Return the practice turn a prompt was sent for (see `build_brief`), if any."""
    match = _TURN_RE.search(prompt or "")
    return match.group(1) if match else None


def _one_line(text: str) -> str:
    return " ".join(str(text or "").split())


def build_brief(
    *,
    turn_id: str,
    question: str,
    attempt: int,
    answer: str,
    targets: Sequence[str] = (),
    misheard: Sequence[str] = (),
) -> str:
    """One-line instructions plus the learner's answer, for whichever chat gives the feedback."""
    which = f"Attempt {attempt} of {MAX_ATTEMPTS}" if attempt <= MAX_ATTEMPTS else "New question, one attempt"
    extra = ""
    if targets:
        extra += f" Sentences already corrected today: {'; '.join(targets)}."
    if misheard:
        extra += f" Misheard earlier, do not raise again: {'; '.join(misheard)}."
    return _one_line(
        f"[English Practice #{turn_id}: a learner is practising spoken interview English. "
        f'Question: "{question}" {which}.{extra} '
        "The answer below is a speech recogniser's transcript, so it can contain words the learner never said; "
        "ignore punctuation, capitals, repeated words, fillers, names, accent and closing words such as 'that is my "
        "answer' at the end. Reply in plain text only: no "
        "tools, no files, no follow-up question. Write exactly ONE point about the content of the answer (what to "
        "add, cut or make clearer), in one or two short sentences of simple Roman-script Hinglish, never "
        "Devanagari. Do not mention language errors there, do not give scores, marks or levels, and never say "
        "there were no mistakes. Then pick at most TWO language errors that matter most, only ones you are sure "
        "about; use an empty list if there are none. End with exactly this one-line trailer, which is hidden from "
        f'the learner: [{EVAL_TAG}: {{"language": [{{"heard": "<up to 15 words copied exactly from the answer>", '
        '"target": "<the same words corrected with the smallest change>", "type": "<tense, article, plural, '
        'question_form, agreement, preposition, word_order or word_choice>", "why": "<one short reason in Roman '
        f"Hinglish>\"}}]}}]] Learner's answer: {answer}"
    )


def _sentences(text: str) -> list[str]:
    plain = devanagari_to_roman(re.sub(r"[*_`#>]+", "", _one_line(text)))
    return [s.strip() for s in _SENTENCE_END_RE.split(plain) if s.strip()]


def _contains(outer: Sequence[str], inner: Sequence[str]) -> bool:
    size = len(inner)
    return any(list(outer[i : i + size]) == list(inner) for i in range(len(outer) - size + 1))


def _language_point(item: Any, said: list[str], misheard: list[list[str]]) -> Optional[LanguagePoint]:
    if not isinstance(item, dict):
        return None
    heard, target = item.get("heard"), item.get("target")
    if not isinstance(heard, str) or not isinstance(target, str):
        return None
    heard_words, target_words = tokens(heard), tokens(target)
    kind = _one_line(item.get("type") or "other").lower()
    if (
        not heard_words
        or not target_words
        or heard_words == target_words
        or len(heard_words) > _MAX_HEARD_WORDS
        or not _contains(said, heard_words)
        or heard_words in misheard
        or any(word in kind for word in _IGNORED_KINDS)
    ):
        return None
    why = next((s for s in _sentences(str(item.get("why") or "")) if not _BANNED_CLAIM_RE.search(s)), "")
    return LanguagePoint(_one_line(heard).rstrip(" .,"), _one_line(target).rstrip(" .,"), kind, why[:200])


def parse_feedback(raw: str, answer: str, *, misheard: Sequence[str] = ()) -> Feedback:
    """Keep one short content point and up to two language points the transcript really contains."""
    visible, trailer = parse_and_strip_trailer(raw, EVAL_TAG)
    items = trailer.get("language") if trailer else None
    language_ok = isinstance(items, list)

    said, dropped = tokens(answer), [tokens(m) for m in misheard]
    points: list[LanguagePoint] = []
    for item in items if language_ok else []:
        point = _language_point(item, said, dropped)
        if point is not None and point not in points:
            points.append(point)
    points = points[:MAX_LANGUAGE_POINTS]

    targets = [tokens(p.target) for p in points]
    content = [
        s
        for s in _sentences(visible)
        if not _BANNED_CLAIM_RE.search(s) and not any(_contains(tokens(s), t) for t in targets)
    ]
    return Feedback(" ".join(content[:_MAX_CONTENT_SENTENCES]), points, language_ok)


def is_fixed(said: str, heard: str, target: str) -> bool:
    """True when the learner's new sentence carries the correction, even if other words differ."""
    said_words, heard_words, target_words = tokens(said), tokens(heard), tokens(target)
    said_count, heard_count, target_count = Counter(said_words), Counter(heard_words), Counter(target_words)
    added, removed = target_count - heard_count, heard_count - target_count
    likeness = SequenceMatcher(None, said_words, target_words, autojunk=False).ratio()
    if not added and not removed:  # only the word order changed
        return _contains(said_words, target_words) or likeness >= 0.95
    return (
        likeness >= 0.6
        and all(said_count[w] >= target_count[w] for w in added)
        and all(said_count[w] <= target_count[w] for w in removed)
    )
