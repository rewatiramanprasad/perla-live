"""Perla Multi-Worker Orchestrator Engine.

Provides zero-dependency, thread-safe orchestration primitives:
- ``OrchestratorTask``: task state & secret-redacted serialization.
- ``OrchestratorRouter`` / ``RouteDecision``: deterministic English & Hinglish intent routing.
- ``WorkerPool`` / ``WorkerRunner``: bounded concurrent pool with per-repo write locks.
- ``OrchestratorCommandHandler`` / ``is_orchestrator_command``: voice/text worker control.
- ``OrchestratorNotifier``: voice acks, spoken summaries, Telegram markdown, and HUD pills.
"""

from __future__ import annotations

from perla.orchestrator.commands import (
    OrchestratorCommandHandler,
    OrchestratorCommandResult,
    is_orchestrator_command,
)
from perla.orchestrator.models import (
    TASK_KINDS,
    TASK_SOURCES,
    TASK_STATUSES,
    WORKER_TYPES,
    OrchestratorTask,
    make_task_title,
)
from perla.orchestrator.notifier import OrchestratorNotifier
from perla.orchestrator.pool import WorkerPool, WorkerRunner
from perla.orchestrator.router import OrchestratorRouter, RouteDecision

__all__ = [
    "OrchestratorCommandHandler",
    "OrchestratorCommandResult",
    "OrchestratorNotifier",
    "OrchestratorRouter",
    "OrchestratorTask",
    "RouteDecision",
    "TASK_KINDS",
    "TASK_SOURCES",
    "TASK_STATUSES",
    "WORKER_TYPES",
    "WorkerPool",
    "WorkerRunner",
    "is_orchestrator_command",
    "make_task_title",
]
