"""Core data models for the Perla Multi-Worker Orchestrator Engine."""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from perla.utils.logging_manager import redact_secrets

TASK_KINDS: tuple[str, ...] = ("coding", "research", "cli", "session", "general")
WORKER_TYPES: tuple[str, ...] = (
    "agy_headless",
    "claude_headless",
    "session_relay",
    "brain_deep",
    "custom",
)
TASK_SOURCES: tuple[str, ...] = ("voice", "telegram", "dashboard", "brain")
TASK_STATUSES: tuple[str, ...] = ("queued", "running", "completed", "failed", "cancelled")

_WS_RE = re.compile(r"\s+")


def make_task_title(text: str, max_len: int = 80) -> str:
    """Create a short, single-line, secret-redacted task label (<= ``max_len`` chars)."""
    limit = max(8, int(max_len))
    cleaned = _WS_RE.sub(" ", redact_secrets((text or "").strip())).strip()
    if not cleaned:
        return "Background task"
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "…"


@dataclass
class OrchestratorTask:
    """Thread-safe state container representing one orchestrated background worker task."""

    task_id: int
    title: str
    prompt: str
    kind: str = "general"
    worker_type: str = "custom"
    source: str = "voice"
    status: str = "queued"
    repo_key: Optional[str] = None
    progress: str = ""
    summary: str = ""
    error: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    cancel_event: threading.Event = field(
        default_factory=threading.Event,
        repr=False,
        compare=False,
    )
    needs_write_lock: bool = False

    def __post_init__(self) -> None:
        self.title = make_task_title(self.title or self.prompt, max_len=80)
        if self.progress:
            self.progress = redact_secrets(self.progress)
        if self.summary:
            self.summary = redact_secrets(self.summary)
        if self.error:
            self.error = redact_secrets(self.error)

    @property
    def is_active(self) -> bool:
        """Return True while the task is queued or actively running."""
        return self.status in ("queued", "running")

    @property
    def elapsed_seconds(self) -> float:
        """Return elapsed runtime in seconds (or queue wait time if never started)."""
        end = self.finished_at if self.finished_at is not None else time.time()
        start = self.started_at if self.started_at is not None else self.created_at
        return round(max(0.0, float(end) - float(start)), 3)

    def to_dict(self) -> dict[str, Any]:
        """Serialize safe, secret-redacted metadata for dashboards/APIs (never exposes raw prompt)."""
        return {
            "task_id": self.task_id,
            "title": make_task_title(self.title, max_len=80),
            "kind": self.kind,
            "worker_type": self.worker_type,
            "source": self.source,
            "status": self.status,
            "is_active": self.is_active,
            "repo_key": redact_secrets(self.repo_key) if self.repo_key else None,
            "needs_write_lock": bool(self.needs_write_lock),
            "progress": redact_secrets(self.progress),
            "summary": redact_secrets(self.summary),
            "error": redact_secrets(self.error),
            "created_at": round(float(self.created_at), 3),
            "started_at": round(float(self.started_at), 3) if self.started_at is not None else None,
            "finished_at": round(float(self.finished_at), 3) if self.finished_at is not None else None,
            "elapsed_seconds": self.elapsed_seconds,
        }
