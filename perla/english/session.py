"""One practice session as a state machine: text in, text to say out. No audio, threads or AI here."""

from __future__ import annotations

import secrets
from enum import Enum
from typing import Optional

from perla.english import phrases
from perla.english.feedback import (
    MAX_ATTEMPTS,
    LanguagePoint,
    build_brief,
    is_fixed,
    parse_feedback,
)
from perla.english.questions import pick_questions
from perla.english.store import PracticeStore

MIN_ANSWER_WORDS = 8
_AFTER_NUDGE_SECONDS = 60.0
_NEW_QUESTION_SECONDS = 15.0
_SHORT_REPLY_SECONDS = 20.0

_HINTS = {
    "tense": "Tense dekho.",
    "article": "a, an ya the dekho.",
    "plural": "Ek hai ya zyada, wo dekho.",
    "question_form": "do, does ya did dekho.",
    "agreement": "Verb ka form dekho, jaise go ya goes.",
    "preposition": "in, on, at, to jaise chhote words dekho.",
    "word_order": "Words ka order dekho.",
    "word_choice": "Ek word badalna hai.",
}
_CLOSING = {
    "completed": "Aaj ki practice poori ho gayi.",
    "stopped": "Theek hai, English practice band kar di.",
    "no_answer": "Koi jawab nahi aaya, isliye English practice band kar di. Dobara ke liye English practice bolo.",
    "error": "Practice mein dikkat aa gayi, isliye band kar di. Dobara ke liye English practice bolo.",
}


class Phase(Enum):
    ANSWER = "answer"
    EVALUATING = "evaluating"
    CONFIRM = "confirm"
    FIX = "fix"
    DONE = "done"


def _join(*parts: str) -> str:
    return " ".join(p for p in parts if p)


class PracticeSession:
    """Three attempts at one question, then one attempt at a new question of the same type."""

    def __init__(
        self,
        store: PracticeStore,
        *,
        backend: str = "",
        recogniser: str = "",
        planning_seconds: float = 60.0,
    ) -> None:
        self._store = store
        kind, self.question, self._new_question = pick_questions(store.recent_questions())
        self._session_id = store.start_session(kind, backend, recogniser)
        self._planning_seconds = planning_seconds
        self.phase = Phase.ANSWER
        self.attempt = 1
        self.attempt_id: Optional[int] = None
        self.brief = ""
        self.turn_id = ""
        self._answer = ""
        self._asked_again = False
        self._points: list[LanguagePoint] = []
        self._point = LanguagePoint("", "")
        self._error_id: Optional[int] = None
        self._corrected: list[str] = []
        self._misheard: list[str] = []

    @property
    def label(self) -> str:
        return f"Attempt {self.attempt}/{MAX_ATTEMPTS}" if self.attempt <= MAX_ATTEMPTS else "Naya question"

    @property
    def silence_limit(self) -> float:
        """Seconds without speech before `hear_silence` is due."""
        if self.phase is not Phase.ANSWER:
            return _SHORT_REPLY_SECONDS
        if self._asked_again:
            return _AFTER_NUDGE_SECONDS
        if self._answer or self.attempt > MAX_ATTEMPTS:
            return _NEW_QUESTION_SECONDS
        return self._planning_seconds

    def opening(self) -> str:
        return (
            "English practice shuru! Ek minute soch lo, phir English mein jawab do. Khatam hone par bolo "
            f"that's my answer. Rokna ho to bolo stop practice. Question: {self.question}"
        )

    def repeat(self) -> str:
        """Say again whatever the learner is expected to answer now."""
        if self.phase is Phase.CONFIRM:
            return self._confirm_question()
        if self.phase is Phase.FIX:
            return f'Maine suna tha: "{self._point.heard}". Ise sahi karke bolo.'
        if self.phase is Phase.ANSWER:
            return f"Question: {self.question}"
        return ""

    def hear_answer(self, text: str, *, finished: bool = False) -> str:
        """Take (part of) an answer. A few words before a pause are kept and joined to what follows."""
        answer, said_done = phrases.split_done(text)
        self._answer = _join(self._answer, answer)
        self._asked_again = False
        if len(phrases.words(self._answer)) < MIN_ANSWER_WORDS:
            if said_done or finished:
                return "Yeh bahut chhota jawab hai. Do teen sentences mein bolo."
            return ""
        self.attempt_id = self._store.add_attempt(
            self._session_id,
            question=self.question,
            attempt=self.attempt,
            is_new_question=self.attempt > MAX_ATTEMPTS,
            transcript=self._answer,
        )
        self.turn_id = f"{self._session_id or 0}-{self.attempt}-{secrets.token_hex(3)}"
        self.brief = build_brief(
            turn_id=self.turn_id,
            question=self.question,
            attempt=self.attempt,
            answer=self._answer,
            targets=self._corrected,
            misheard=self._misheard,
        )
        self.phase = Phase.EVALUATING
        return "Sun liya. Ek second."

    def hear_feedback(self, turn_id: str, raw: Optional[str]) -> str:
        """Take the AI's reply for one turn; None means it never came."""
        if self.phase is not Phase.EVALUATING or turn_id != self.turn_id:
            return ""
        if not (raw or "").strip():
            return _join("Is baar feedback nahi aaya, chalo aage badhte hain.", self._advance())
        feedback = parse_feedback(raw or "", self._answer, misheard=self._misheard)
        self._store.set_content_point(self.attempt_id, feedback.content)
        self._points = list(feedback.points)
        language = ""
        if not feedback.language_ok:
            language = "Language ka feedback theek se nahi aaya, isliye wo is baar chhod rahi hoon."
        elif not self._points:
            language = "Language mein is baar maine koi galti nahi pakdi."
        content = feedback.content or "Content ka feedback is baar theek se nahi aaya."
        return _join(content, language, self._next_point())

    def hear_reply(self, text: str) -> str:
        """Take the answer to "Sahi suna?", or the learner's own correction."""
        if self.phase is Phase.CONFIRM:
            verdict = phrases.parse_yes_no(text)
            if verdict is None:
                return self._confirm_unclear()
            if not verdict:
                self._misheard.append(self._point.heard)
                return _join("Achha, maine galat suna. Ise chhod dete hain.", self._next_point())
            self._error_id = self._store.add_error(
                self.attempt_id,
                heard=self._point.heard,
                target=self._point.target,
                error_type=self._point.kind,
                why=self._point.why,
            )
            self.phase = Phase.FIX
            self._asked_again = False
            return _join("Isme ek cheez badalni hai.", _HINTS.get(self._point.kind, ""), "Khud sahi karke bolo.")
        if self.phase is Phase.FIX:
            fixed = is_fixed(text, self._point.heard, self._point.target)
            return self._give_target(fixed)
        return ""

    def hear_silence(self) -> str:
        """Nothing was said for `silence_limit` seconds."""
        if self.phase is Phase.CONFIRM:
            return self._confirm_unclear()
        if self.phase is Phase.FIX:
            return self._give_target(False)
        if self.phase is not Phase.ANSWER:
            return ""
        if self._asked_again:
            return self.close("no_answer")
        self._asked_again = True
        return "Aage bolo, main sun rahi hoon." if self._answer else "Jab ready ho, bolna shuru karo."

    def close(self, reason: str) -> str:
        if self.phase is Phase.DONE:
            return ""
        self.phase = Phase.DONE
        self._store.end_session(self._session_id, reason)
        remember = ""
        if reason == "completed" and self._corrected:
            remember = "Ye yaad rakhna: " + " Aur: ".join(f'"{t}".' for t in self._corrected[-2:])
        unsaved = "Is practice ka kuch hissa save nahi ho paya." if self._store.failed else ""
        return _join(_CLOSING.get(reason, ""), remember, unsaved)

    def _confirm_question(self) -> str:
        return f'Maine ye suna: "{self._point.heard}". Sahi suna?'

    def _confirm_unclear(self) -> str:
        if self._asked_again:
            return _join("Theek hai, ise chhod dete hain.", self._next_point())
        self._asked_again = True
        return _join("Haan ya nahi bolo.", self._confirm_question())

    def _give_target(self, fixed: bool) -> str:
        self._store.set_self_fixed(self._error_id, fixed)
        self._corrected.append(self._point.target)
        lead = "Haan, ab maine sahi suna:" if fixed else "Sahi sentence hai:"
        return _join(f'{lead} "{self._point.target}".', self._point.why, self._next_point())

    def _next_point(self) -> str:
        if not self._points:
            return self._advance()
        self._point = self._points.pop(0)
        self._asked_again = False
        self.phase = Phase.CONFIRM
        return self._confirm_question()

    def _advance(self) -> str:
        self.attempt += 1
        self._answer = ""
        self._asked_again = False
        if self.attempt > MAX_ATTEMPTS + 1:
            return self.close("completed")
        self.phase = Phase.ANSWER
        if self.attempt <= MAX_ATTEMPTS:
            return f"Ab attempt {self.attempt}, wahi question: {self.question}"
        self.question = self._new_question
        return f"Ab ek naya question, bina ruke jawab do: {self.question}"
