"""Natural English & Hinglish control commands for the Perla WorkerPool."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from perla.orchestrator.models import OrchestratorTask
from perla.orchestrator.pool import WorkerPool
from perla.utils.logging_manager import redact_secrets

_PREFIX = r"^(?:please\s+|(?:hey\s+)?perla[,\s]+)?"
_SUFFIX = r"[?!.।]*$"

# Status / list patterns — intentionally strict so "git status batao", "voiceprint status",
# "session status", bare "status batao", and personal Todo commands ("my tasks", "mere tasks",
# "mere tasks batao", "show my tasks", "list all tasks", etc.) are NEVER hijacked.
_LIST_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"{_PREFIX}/(?:workers|tasks){_SUFFIX}", re.IGNORECASE),
    re.compile(rf"{_PREFIX}workers{_SUFFIX}", re.IGNORECASE),
    re.compile(
        rf"{_PREFIX}(?:orchestrator\s+status(?:\s+(?:batao|bata\s+do|dikhao|check\s+karo))?){_SUFFIX}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_PREFIX}(?:(?:show|list|check|get|mere|my|all|active|running|background)\s+)?"
        r"(?:background\s+)?workers?\s+"
        r"(?:ka\s+)?(?:status(?:\s+(?:batao|bata\s+do|dikhao|check\s+karo))?|"
        r"dikhao|batao|bata\s+do|list(?:\s+karo)?|show(?:\s+karo)?)"
        rf"{_SUFFIX}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_PREFIX}(?:(?:active|running|background)\s+)?tasks?\s+"
        r"(?:ka\s+)?(?:status(?:\s+(?:batao|bata\s+do|dikhao|check\s+karo))?|"
        r"dikhao|batao|bata\s+do|list(?:\s+karo)?|show(?:\s+karo)?)"
        rf"{_SUFFIX}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_PREFIX}(?:(?:list|show|mere|my|all)\s+)?(?:running|active|background)\s+(?:workers?|tasks?)"
        rf"(?:\s+(?:batao|bata\s+do|dikhao|kaun\s*se\s+hai[n]?))?{_SUFFIX}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_PREFIX}(?:list|show)\s+(?:all\s+|my\s+|mere\s+)?(?:background\s+)?workers?{_SUFFIX}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_PREFIX}(?:mere|my)\s+(?:background\s+)?workers?{_SUFFIX}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_PREFIX}(?:kaun\s*se|kaunse|kitne|what|which)\s+(?:background\s+)?(?:workers?|tasks?)\s+"
        rf"(?:chal\s+rah[ae](?:\s+hai[n]?)?|(?:is|are)\s+running){_SUFFIX}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_PREFIX}status\s+batao\s+(?:mere\s+|all\s+)?(?:(?:background\s+)?workers?|(?:running|active|background)\s+tasks?)(?:\s+ka)?{_SUFFIX}",
        re.IGNORECASE,
    ),
)

_CANCEL_ALL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"{_PREFIX}/(?:cancel|stop)\s+all(?:\s+(?:workers?|tasks?))?{_SUFFIX}", re.IGNORECASE),
    re.compile(
        rf"{_PREFIX}(?:cancel|stop|kill|abort)\s+all\s+(?:background\s+)?(?:tasks?|workers?){_SUFFIX}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_PREFIX}(?:sab|sabhi|saare|all)\s+(?:background\s+)?(?:tasks?|workers?)\s+"
        rf"(?:ko\s+)?(?:cancel|band|stop|kill|ruko|roko)(?:\s+(?:karo|kar\s+do))?{_SUFFIX}",
        re.IGNORECASE,
    ),
)

_CANCEL_ONE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"{_PREFIX}/(?:cancel|stop)\s+(?:(?:task|worker)\s+)?#?(?P<id>\d+){_SUFFIX}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_PREFIX}(?:cancel|stop|kill|abort|ruko|roko)\s+(?:task|worker)\s+#?(?P<id>\d+){_SUFFIX}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_PREFIX}(?:task|worker)\s+#?(?P<id>\d+)\s+(?:ko\s+)?"
        rf"(?:cancel|band|stop|kill|abort|ruko|roko)(?:\s+(?:karo|kar\s+do))?{_SUFFIX}",
        re.IGNORECASE,
    ),
)

_INSPECT_ID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"{_PREFIX}(?:task|worker)\s+#?(?P<id>\d+)\s+(?:ka\s+)?"
        rf"(?:result|output|summary|status)(?:\s+(?:batao|bata\s+do|dikhao|show\s+karo))?{_SUFFIX}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_PREFIX}(?:show|get|check)\s+(?:task|worker)\s+#?(?P<id>\d+)"
        rf"(?:\s+(?:result|output|summary|status))?{_SUFFIX}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_PREFIX}(?:result|output|summary|status)\s+(?:of|for)\s+(?:task|worker)\s+#?(?P<id>\d+){_SUFFIX}",
        re.IGNORECASE,
    ),
)

_INSPECT_LAST_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"{_PREFIX}(?:last|latest|pichle|pichla)\s+(?:background\s+)?(?:task|worker)\s+"
        rf"(?:ka\s+)?(?:result|output|summary|status)(?:\s+(?:batao|bata\s+do|dikhao))?{_SUFFIX}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_PREFIX}(?:result|output|summary|status)\s+(?:of|for)\s+(?:the\s+)?(?:last|latest)\s+"
        rf"(?:task|worker){_SUFFIX}",
        re.IGNORECASE,
    ),
)

# Guard against hijacking non-orchestrator status/list domains
_EXCLUDED_DOMAIN_RE = re.compile(
    r"\b(?:git|voiceprint|session|sessions|todo|todos|alarm|timer|reminder|calendar|meeting)\b",
    re.IGNORECASE,
)


@dataclass
class OrchestratorCommandResult:
    """Result returned by ``OrchestratorCommandHandler.handle()``."""

    matched: bool
    message: str = ""
    action: str = ""
    task_id: Optional[int] = None


def _normalize_command_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _match_command(text: str) -> tuple[str, Optional[int]]:
    """Parse ``text`` into ``(action, task_id)`` or ``("", None)`` if not a command."""
    clean = _normalize_command_text(text)
    if not clean:
        return ("", None)

    if _EXCLUDED_DOMAIN_RE.search(clean):
        return ("", None)

    for pat in _CANCEL_ALL_PATTERNS:
        if pat.match(clean):
            return ("cancel_all", None)

    for pat in _CANCEL_ONE_PATTERNS:
        m = pat.match(clean)
        if m:
            return ("cancel_one", int(m.group("id")))

    for pat in _INSPECT_ID_PATTERNS:
        m = pat.match(clean)
        if m:
            return ("inspect", int(m.group("id")))

    for pat in _INSPECT_LAST_PATTERNS:
        if pat.match(clean):
            return ("inspect_last", None)

    for pat in _LIST_PATTERNS:
        if pat.match(clean):
            return ("list", None)

    return ("", None)


def is_orchestrator_command(text: str) -> bool:
    """Return True if ``text`` is an orchestrator control command (status, cancel, inspect)."""
    action, _task_id = _match_command(text)
    return bool(action)


def _format_task_detail(task: OrchestratorTask) -> str:
    data = task.to_dict()
    tid = data["task_id"]
    status = data["status"]
    title = data["title"]
    elapsed = data["elapsed_seconds"]

    if status == "completed":
        body = data["summary"] or "Koi detailed summary nahi mili."
        return redact_secrets(f"Task #{tid} ({title}) complete ho gaya hai ({elapsed:.1f}s). Result: {body}")
    if status == "failed":
        err = data["error"] or "Unknown error"
        return redact_secrets(f"Task #{tid} ({title}) fail ho gaya hai ({elapsed:.1f}s). Error: {err}")
    if status == "cancelled":
        return redact_secrets(f"Task #{tid} ({title}) cancel ho gaya tha.")
    if status == "running":
        prog = data["progress"] or "chal raha hai"
        return redact_secrets(f"Task #{tid} ({title}) abhi running hai ({elapsed:.1f}s) — {prog}.")
    return redact_secrets(f"Task #{tid} ({title}) abhi queue mein wait kar raha hai.")


class OrchestratorCommandHandler:
    """Executes voice/Telegram/dashboard control commands against a ``WorkerPool``."""

    def __init__(self, pool: WorkerPool) -> None:
        self.pool = pool

    def handle(self, text: str) -> OrchestratorCommandResult:
        action, task_id = _match_command(text)
        if not action:
            return OrchestratorCommandResult(matched=False)

        if action == "list":
            tasks = self.pool.list_tasks(limit=10)
            if not tasks:
                return OrchestratorCommandResult(
                    matched=True,
                    action="list",
                    message="Abhi koi background worker ya task nahi chal raha hai.",
                )
            active = sum(1 for t in tasks if t.is_active)
            lines = [
                f"Orchestrator status: {active} active, {len(tasks)} recent task(s):"
            ]
            for t in tasks:
                d = t.to_dict()
                extra = f" — {d['progress']}" if d["is_active"] and d["progress"] else ""
                lines.append(f"#{d['task_id']} [{d['status']}] {d['title']}{extra}")
            return OrchestratorCommandResult(
                matched=True,
                action="list",
                message=redact_secrets("\n".join(lines)),
            )

        if action == "cancel_all":
            cancelled_count = self.pool.cancel_all()
            if cancelled_count == 0:
                msg = "Abhi koi active background worker nahi chal raha hai."
            elif cancelled_count == 1:
                msg = "1 active background worker cancel kar diya hai."
            else:
                msg = f"{cancelled_count} active background workers cancel kar diye hain."
            return OrchestratorCommandResult(
                matched=True,
                action="cancel_all",
                message=msg,
            )

        if action == "cancel_one" and task_id is not None:
            task = self.pool.get_task(task_id)
            if task is None:
                return OrchestratorCommandResult(
                    matched=True,
                    action="cancel_one",
                    task_id=task_id,
                    message=f"Task #{task_id} nahi mila.",
                )
            if not task.is_active:
                return OrchestratorCommandResult(
                    matched=True,
                    action="cancel_one",
                    task_id=task_id,
                    message=f"Task #{task_id} pehle se {task.status} hai.",
                )
            cancelled = self.pool.cancel(task_id)
            title = task.to_dict()["title"]
            if cancelled:
                msg = f"Task #{task_id} ({title}) cancel kar diya hai."
            else:
                msg = f"Task #{task_id} abhi {task.status} hai, cancel nahi ho saka."
            return OrchestratorCommandResult(
                matched=True,
                action="cancel_one",
                task_id=task_id,
                message=redact_secrets(msg),
            )

        if action == "inspect" and task_id is not None:
            task = self.pool.get_task(task_id)
            if task is None:
                return OrchestratorCommandResult(
                    matched=True,
                    action="inspect",
                    task_id=task_id,
                    message=f"Task #{task_id} nahi mila.",
                )
            return OrchestratorCommandResult(
                matched=True,
                action="inspect",
                task_id=task.task_id,
                message=_format_task_detail(task),
            )

        if action == "inspect_last":
            recent = self.pool.list_tasks(limit=1)
            if not recent:
                return OrchestratorCommandResult(
                    matched=True,
                    action="inspect",
                    message="Abhi koi recent task nahi mila.",
                )
            latest = recent[0]
            return OrchestratorCommandResult(
                matched=True,
                action="inspect",
                task_id=latest.task_id,
                message=_format_task_detail(latest),
            )

        return OrchestratorCommandResult(matched=False)
