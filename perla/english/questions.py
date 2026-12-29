"""Interview questions grouped by type, so the closing question can be a new one of the same type."""

from __future__ import annotations

from collections.abc import Sequence

QUESTIONS: dict[str, tuple[str, ...]] = {
    "about_you": (
        "Tell me about yourself and the work you do these days.",
        "How did you get into this field, and what do you enjoy about it?",
        "What does a normal working day look like for you?",
        "What are you good at, and what are you trying to get better at?",
    ),
    "project": (
        "Tell me about a project you are proud of. What did you do in it?",
        "Describe something you built or improved recently. How did it help people?",
        "Tell me about the most difficult project you have worked on.",
        "Describe a project where the plan changed in the middle. What did you do?",
    ),
    "problem_solving": (
        "Tell me about a difficult problem you solved. How did you find the cause?",
        "Describe a time when something broke at work. What did you do first?",
        "Tell me about a time you had to finish something with very little time.",
        "Describe a decision you made without having all the information.",
    ),
    "teamwork": (
        "Tell me about a time you disagreed with someone in your team.",
        "Describe a time you helped a colleague who was stuck.",
        "Tell me about feedback you received that was hard to hear.",
        "Describe a time you had to explain a delay to someone who was waiting.",
    ),
    "learning": (
        "Tell me about a mistake you made at work and what you learned from it.",
        "Describe something new you learned in the last few months.",
        "Tell me about a time you failed at something. What happened next?",
        "How do you learn a tool or topic you have never used before?",
    ),
    "explain": (
        "Explain a tool you use every day to someone who has never seen it.",
        "Explain what happens when a person opens a website, in simple words.",
        "Explain why testing matters to a person who does not write code.",
        "Explain the difference between two tools you have used, and when you choose each.",
    ),
    "motivation": (
        "Why are you looking for a new role now?",
        "What kind of team do you want to work with, and why?",
        "Where do you want to be in three years, and how will you get there?",
        "Why should we choose you for this role?",
    ),
}


def pick_questions(recent: Sequence[str]) -> tuple[str, str, str]:
    """Return (type, question, new question of the same type), least recently asked first.

    `recent` holds questions asked before, newest first.
    """
    age = {question: position for position, question in reversed(list(enumerate(recent)))}
    never = len(recent)

    def _last_used(question: str) -> int:
        return age.get(question, never)

    # max() keeps the first of equals, so the order above decides between unused ones
    kind = max(QUESTIONS, key=lambda k: min(_last_used(q) for q in QUESTIONS[k]))
    first, second = sorted(QUESTIONS[kind], key=_last_used, reverse=True)[:2]
    return kind, first, second
