"""Zero-latency deterministic intent router for Perla Orchestrator."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from perla.orchestrator.commands import is_orchestrator_command

RouteKind = Literal["orchestrator_cmd", "direct", "delegate_worker"]

# Explicit delegation triggers (English & Hinglish), matched as prefix or suffix
_EXPLICIT_PREFIX_RE = re.compile(
    r"^(?:please\s+|(?:hey\s+)?perla[,\s]+)?"
    r"(?:"
    r"background\s+me(?:in)?|"
    r"worker\s+ko\s+de(?:\s*do)?|"
    r"delegate\s+kar(?:o|\s+do)|"
    r"run\s+in\s+background|"
    r"agent\s+chalao|"
    r"async\s+chalao|"
    r"p(?:ee|i)che\s+chala\s+do"
    r")\b[\s:,\-—–]*",
    re.IGNORECASE,
)

_EXPLICIT_SUFFIX_RE = re.compile(
    r"[\s:,\-—–]*\b(?:"
    r"in\s+(?:the\s+)?background|"
    r"background\s+me(?:in)?|"
    r"(?:ko\s+)?worker\s+ko\s+de(?:\s*do)?|"
    r"(?:ko\s+)?delegate\s+kar(?:o|\s+do)|"
    r"run\s+in\s+background|"
    r"agent\s+chalao|"
    r"async\s+chalao|"
    r"p(?:ee|i)che\s+chala\s+do"
    r")\s*[.!?।]*$",
    re.IGNORECASE,
)

_EXPLICIT_INLINE_RE = re.compile(
    r"\b(?:"
    r"background\s+me(?:in)?|"
    r"worker\s+ko\s+de(?:\s*do)?|"
    r"delegate\s+kar(?:o|\s+do)|"
    r"run\s+in\s+background|"
    r"agent\s+chalao|"
    r"async\s+chalao|"
    r"p(?:ee|i)che\s+chala\s+do"
    r")\b",
    re.IGNORECASE,
)

# Direct chat / conversational / memory / todo / timer guards (NEVER auto-delegate these)
_DIRECT_CHAT_PREFIX_RE = re.compile(
    r"^(?:please\s+|(?:hey\s+)?perla[,\s]+)?"
    r"(?:"
    r"what\s+(?:is|are|was|were|does|do)\b|"
    r"who\s+(?:is|are|was)\b|"
    r"when\s+(?:is|was|did)\b|"
    r"where\s+(?:is|are)\b|"
    r"why\s+(?:is|are|does|do)\b|"
    r"how\s+(?:does|do|is|are|to)\b|"
    r"(?:(?:can|could)\s+you\s+)?explain\b|"
    r"define\b|"
    r"tell\s+me\s+(?:about|a\s+joke|the\s+time|the\s+weather)\b|"
    r"kya\s+haal\s+hai\b|"
    r"kaise\s+ho\b|"
    r"kaisi\s+ho\b|"
    r"weather\b|"
    r"time\s+kya\s+hua\b|"
    r"samjhao\b|"
    r"remember\s+(?:that|this|ki)\b|"
    r"yaad\s+rakho\b|"
    r"(?:add|create|show|list)\s+(?:a\s+)?(?:todo|to-do|reminder|timer|alarm)\b|"
    r"set\s+(?:a\s+)?(?:timer|alarm|reminder)\b|"
    r"remind\s+me\b|"
    r"timer\s+lagao\b|"
    r"alarm\s+lagao\b|"
    r"git\s+status\b|"
    r"voiceprint\b|"
    r"session\s+\S+"
    r")",
    re.IGNORECASE,
)

# Heavy coding / QA / multi-file implementation cues
_CODING_TASK_RE = re.compile(
    r"\b(?:"
    r"full\s+test(?:\s+suite)?|"
    r"verify\.sh|"
    r"skeptic\s+qa|"
    r"refactor(?:ing)?|"
    r"implement(?:ation)?|"
    r"build\s+(?:a\s+|the\s+)?feature|"
    r"fix\s+all|"
    r"pr\s+review|"
    r"pull\s+request\s+review|"
    r"codebase\s+audit|"
    r"audit\s+(?:the\s+)?codebase|"
    r"run\s+(?:the\s+)?(?:full\s+)?(?:pytest|test\s+suite|ci)"
    r")\b",
    re.IGNORECASE,
)

# Deep research / architecture / comparison cues (read-only, parallel-safe)
_RESEARCH_TASK_RE = re.compile(
    r"\b(?:"
    r"deep\s+research|"
    r"research\s+kar(?:o|\s+do)|"
    r"detailed\s+comparison|"
    r"analy[sz]e\s+(?:the\s+)?codebase|"
    r"architecture\s+design|"
    r"design\s+(?:the\s+)?architecture|"
    r"deep\s+dive\s+into"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RouteDecision:
    """Routing decision emitted by ``OrchestratorRouter.classify()``."""

    route: RouteKind
    kind: str = "general"
    worker_type: str = "brain_deep"
    reason: str = ""
    cleaned_prompt: str = ""
    needs_write_lock: bool = False


def _coding_worker_for_backend(active_backend: str) -> str:
    return "claude_headless" if (active_backend or "").strip().lower() == "claude" else "agy_headless"


def _strip_explicit_delegation(text: str) -> tuple[bool, str]:
    """Detect and cleanly strip explicit delegation markers from ``text``."""
    stripped = (text or "").strip()
    if not stripped:
        return (False, "")

    m_pre = _EXPLICIT_PREFIX_RE.match(stripped)
    if m_pre:
        cleaned = stripped[m_pre.end() :].strip(" :,-—–")
        # Also remove any trailing redundant delegation cue
        cleaned = _EXPLICIT_SUFFIX_RE.sub("", cleaned).strip(" :,-—–")
        return (True, cleaned or stripped)

    if _EXPLICIT_SUFFIX_RE.search(stripped):
        cleaned = _EXPLICIT_SUFFIX_RE.sub("", stripped).strip(" :,-—–")
        return (True, cleaned or stripped)

    if _EXPLICIT_INLINE_RE.search(stripped):
        cleaned = _EXPLICIT_INLINE_RE.sub(" ", stripped)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" :,-—–")
        return (True, cleaned or stripped)

    return (False, stripped)


def _infer_task_profile(prompt: str, active_backend: str) -> tuple[str, str, bool]:
    """Infer ``(kind, worker_type, needs_write_lock)`` for a delegated prompt."""
    if _CODING_TASK_RE.search(prompt):
        return ("coding", _coding_worker_for_backend(active_backend), True)
    if _RESEARCH_TASK_RE.search(prompt):
        return ("research", "brain_deep", False)
    return ("general", "brain_deep", False)


class OrchestratorRouter:
    """Classifies user utterances into orchestrator commands, direct turns, or background workers."""

    @staticmethod
    def classify(
        text: str,
        *,
        active_backend: str = "agy",
        auto_delegate: bool = True,
    ) -> RouteDecision:
        stripped = (text or "").strip()
        if not stripped:
            return RouteDecision(
                route="direct",
                kind="general",
                worker_type="brain_deep",
                reason="empty_input",
                cleaned_prompt="",
                needs_write_lock=False,
            )

        # 1. Orchestrator control commands take top priority
        if is_orchestrator_command(stripped):
            return RouteDecision(
                route="orchestrator_cmd",
                kind="general",
                worker_type="custom",
                reason="orchestrator_command",
                cleaned_prompt=stripped,
                needs_write_lock=False,
            )

        # 2. Explicit user delegation phrases ALWAYS delegate (even if auto_delegate=False)
        is_explicit, cleaned = _strip_explicit_delegation(stripped)
        if is_explicit:
            kind, worker_type, needs_write_lock = _infer_task_profile(cleaned, active_backend)
            return RouteDecision(
                route="delegate_worker",
                kind=kind,
                worker_type=worker_type,
                reason="explicit_delegation",
                cleaned_prompt=cleaned,
                needs_write_lock=needs_write_lock,
            )

        # 3. Direct conversation / simple Q&A / memory / todo / timer guard
        if _DIRECT_CHAT_PREFIX_RE.match(stripped):
            return RouteDecision(
                route="direct",
                kind="general",
                worker_type="brain_deep",
                reason="direct_conversational_guard",
                cleaned_prompt=stripped,
                needs_write_lock=False,
            )

        # 4. Optional auto-delegation for genuinely heavy tasks
        if auto_delegate:
            if _CODING_TASK_RE.search(stripped):
                return RouteDecision(
                    route="delegate_worker",
                    kind="coding",
                    worker_type=_coding_worker_for_backend(active_backend),
                    reason="auto_delegate_coding",
                    cleaned_prompt=stripped,
                    needs_write_lock=True,
                )
            if _RESEARCH_TASK_RE.search(stripped):
                return RouteDecision(
                    route="delegate_worker",
                    kind="research",
                    worker_type="brain_deep",
                    reason="auto_delegate_research",
                    cleaned_prompt=stripped,
                    needs_write_lock=False,
                )

        return RouteDecision(
            route="direct",
            kind="general",
            worker_type="brain_deep",
            reason="direct_default",
            cleaned_prompt=stripped,
            needs_write_lock=False,
        )
