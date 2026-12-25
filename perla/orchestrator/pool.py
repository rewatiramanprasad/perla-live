"""Thread-safe WorkerPool with concurrency limits, per-repo write locks, and clean cancellation."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from perla.orchestrator.models import OrchestratorTask, make_task_title
from perla.utils.logging_manager import log_event, redact_secrets

logger = logging.getLogger(__name__)

WorkerRunner = Callable[[OrchestratorTask, Callable[[str], None]], str]

_MAX_PROGRESS_CHARS = 240
_MAX_SUMMARY_CHARS = 4000
_MAX_ERROR_CHARS = 500
_WS_RE = re.compile(r"\s+")


def _normalize_repo_key(repo_key: Optional[str]) -> Optional[str]:
    if not repo_key:
        return None
    raw = str(repo_key).strip()
    if not raw:
        return None
    if raw.startswith(("~", "/", ".")) or "/" in raw or "\\" in raw:
        try:
            return str(Path(raw).expanduser().resolve(strict=False))
        except OSError:
            return os.path.normpath(os.path.expanduser(raw))
    return raw.lower()


def _clean_progress(msg: str) -> str:
    cleaned = _WS_RE.sub(" ", redact_secrets((msg or "").strip())).strip()
    if len(cleaned) <= _MAX_PROGRESS_CHARS:
        return cleaned
    return cleaned[: _MAX_PROGRESS_CHARS - 1].rstrip() + "…"


def _clean_summary(text: str) -> str:
    cleaned = redact_secrets((text or "").strip())
    if len(cleaned) <= _MAX_SUMMARY_CHARS:
        return cleaned
    return cleaned[: _MAX_SUMMARY_CHARS - 1].rstrip() + "…"


def _clean_error(text: str) -> str:
    cleaned = _WS_RE.sub(" ", redact_secrets((text or "").strip())).strip()
    if len(cleaned) <= _MAX_ERROR_CHARS:
        return cleaned
    return cleaned[: _MAX_ERROR_CHARS - 1].rstrip() + "…"


class WorkerPool:
    """Bounded concurrent background worker pool with per-repo write-lock serialization."""

    def __init__(
        self,
        *,
        max_concurrent: int = 4,
        max_history: int = 50,
        on_spawn: Optional[Callable[[OrchestratorTask], None]] = None,
        on_progress: Optional[Callable[[OrchestratorTask, str], None]] = None,
        on_done: Optional[Callable[[OrchestratorTask], None]] = None,
        on_state_change: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        self.max_concurrent: int = max(1, int(max_concurrent))
        self.max_history: int = max(1, int(max_history))
        self._on_spawn = on_spawn
        self._on_progress = on_progress
        self._on_done = on_done
        self._on_state_change = on_state_change

        self._lock = threading.RLock()
        self._wait_cond = threading.Condition(self._lock)
        self._shutdown_event = threading.Event()

        self._next_id: int = 1
        self._tasks: dict[int, OrchestratorTask] = {}
        self._task_order: list[int] = []
        self._running_count: int = 0
        self._locked_repos: set[str] = set()
        self._threads: dict[int, threading.Thread] = {}

    def _safe_callback(self, cb: Optional[Callable[..., Any]], *args: Any) -> None:
        if cb is None:
            return
        try:
            cb(*args)
        except Exception as exc:
            logger.debug("WorkerPool callback error (%s): %s", getattr(cb, "__name__", cb), exc)

    def _emit_state_change(self) -> None:
        if self._on_state_change is None:
            return
        snapshot = self.status_snapshot()
        self._safe_callback(self._on_state_change, snapshot)

    def _prune_history_locked(self) -> None:
        if len(self._task_order) <= self.max_history:
            return
        excess = len(self._task_order) - self.max_history
        kept: list[int] = []
        removed = 0
        for tid in self._task_order:
            task = self._tasks.get(tid)
            if removed < excess and task is not None and not task.is_active:
                self._tasks.pop(tid, None)
                th = self._threads.get(tid)
                if th is not None and th.ident is not None and not th.is_alive():
                    self._threads.pop(tid, None)
                removed += 1
            else:
                kept.append(tid)
        self._task_order = kept

    def _prune_dead_threads_locked(self) -> None:
        dead = [
            tid
            for tid, th in self._threads.items()
            if th.ident is not None and not th.is_alive()
        ]
        for tid in dead:
            self._threads.pop(tid, None)

    def submit(
        self,
        prompt: str,
        *,
        runner: WorkerRunner,
        title: str = "",
        kind: str = "general",
        worker_type: str = "custom",
        source: str = "voice",
        repo_key: Optional[str] = None,
        needs_write_lock: bool = False,
    ) -> OrchestratorTask:
        """Enqueue a task and launch a managed daemon worker thread."""
        if not callable(runner):
            raise TypeError("runner must be callable")

        norm_repo = _normalize_repo_key(repo_key)
        task_title = make_task_title(title or prompt, max_len=80)

        with self._lock:
            if self._shutdown_event.is_set():
                raise RuntimeError("WorkerPool has been shut down")

            self._prune_dead_threads_locked()
            task_id = self._next_id
            self._next_id += 1

            task = OrchestratorTask(
                task_id=task_id,
                title=task_title,
                prompt=str(prompt or ""),
                kind=str(kind or "general"),
                worker_type=str(worker_type or "custom"),
                source=str(source or "voice"),
                status="queued",
                repo_key=norm_repo,
                progress="Queued",
                needs_write_lock=bool(needs_write_lock and norm_repo),
            )
            self._tasks[task_id] = task
            self._task_order.append(task_id)
            self._prune_history_locked()

            worker_thread = threading.Thread(
                target=self._run_worker,
                args=(task, runner, norm_repo),
                name=f"perla-worker-{task_id}",
                daemon=True,
            )
            self._threads[task_id] = worker_thread

        log_event(
            "orchestrator.task_spawned",
            task_id=task.task_id,
            title=task.title,
            kind=task.kind,
            worker_type=task.worker_type,
            source=task.source,
            needs_write_lock=task.needs_write_lock,
        )
        self._safe_callback(self._on_spawn, task)
        self._emit_state_change()

        aborted_on_shutdown = False
        with self._lock:
            if self._shutdown_event.is_set():
                task.cancel_event.set()
                task.status = "cancelled"
                if task.finished_at is None:
                    task.finished_at = time.time()
                task.progress = "Cancelled"
                self._threads.pop(task_id, None)
                aborted_on_shutdown = True
            else:
                self._threads[task_id] = worker_thread
                worker_thread.start()
        if aborted_on_shutdown:
            self._emit_state_change()
        return task

    def set_max_concurrent(self, max_concurrent: int) -> None:
        """Dynamically adjust the concurrency cap (clamped to [1, 8]) and wake waiting workers."""
        with self._wait_cond:
            new_cap = max(1, min(8, int(max_concurrent)))
            changed = new_cap != self.max_concurrent
            self.max_concurrent = new_cap
            self._wait_cond.notify_all()
        if changed:
            self._emit_state_change()

    def _acquire_slot(self, task: OrchestratorTask, norm_repo: Optional[str]) -> bool:
        """Wait for concurrency slot & optional per-repo write-lock; abort fast on cancel."""
        with self._wait_cond:
            while True:
                if task.cancel_event.is_set() or self._shutdown_event.is_set():
                    if task.status in ("queued", "running"):
                        task.status = "cancelled"
                    if task.finished_at is None:
                        task.finished_at = time.time()
                    if not task.progress or task.progress == "Queued":
                        task.progress = "Cancelled before start"
                    return False

                repo_busy = bool(
                    task.needs_write_lock
                    and norm_repo
                    and norm_repo in self._locked_repos
                )
                if self._running_count < self.max_concurrent and not repo_busy:
                    self._running_count += 1
                    if task.needs_write_lock and norm_repo:
                        self._locked_repos.add(norm_repo)
                    task.status = "running"
                    task.started_at = time.time()
                    task.progress = "Running"
                    return True

                self._wait_cond.wait(timeout=0.05)

    def _release_slot(self, task: OrchestratorTask, norm_repo: Optional[str]) -> None:
        with self._wait_cond:
            self._running_count = max(0, self._running_count - 1)
            if task.needs_write_lock and norm_repo:
                self._locked_repos.discard(norm_repo)
            self._wait_cond.notify_all()

    def _run_worker(
        self,
        task: OrchestratorTask,
        runner: WorkerRunner,
        norm_repo: Optional[str],
    ) -> None:
        acquired = self._acquire_slot(task, norm_repo)
        if not acquired:
            log_event(
                "orchestrator.task_cancelled",
                task_id=task.task_id,
                title=task.title,
                stage="queued",
            )
            self._safe_callback(self._on_done, task)
            self._emit_state_change()
            return

        self._emit_state_change()

        def report_progress(msg: str) -> None:
            cleaned = _clean_progress(msg)
            with self._lock:
                if not task.is_active:
                    return
                task.progress = cleaned
            self._safe_callback(self._on_progress, task, cleaned)
            self._emit_state_change()

        try:
            result = runner(task, report_progress)
            now = time.time()
            with self._lock:
                if task.cancel_event.is_set() or self._shutdown_event.is_set():
                    task.status = "cancelled"
                    task.finished_at = now
                    task.progress = "Cancelled"
                    if result:
                        task.summary = _clean_summary(str(result))
                else:
                    task.status = "completed"
                    task.finished_at = now
                    task.progress = "Completed"
                    task.summary = _clean_summary(str(result or ""))
        except Exception as exc:
            now = time.time()
            with self._lock:
                if task.cancel_event.is_set() or self._shutdown_event.is_set():
                    task.status = "cancelled"
                    task.finished_at = now
                    task.progress = "Cancelled"
                else:
                    task.status = "failed"
                    task.finished_at = now
                    task.progress = "Failed"
                    task.error = _clean_error(f"{type(exc).__name__}: {exc}")
        finally:
            self._release_slot(task, norm_repo)

        with self._lock:
            final_status = task.status
            elapsed = task.elapsed_seconds
            err_text = task.error

        if final_status == "completed":
            log_event(
                "orchestrator.task_completed",
                task_id=task.task_id,
                title=task.title,
                kind=task.kind,
                worker_type=task.worker_type,
                elapsed_seconds=elapsed,
            )
        elif final_status == "cancelled":
            log_event(
                "orchestrator.task_cancelled",
                task_id=task.task_id,
                title=task.title,
                stage="running",
                elapsed_seconds=elapsed,
            )
        else:
            log_event(
                "orchestrator.task_failed",
                level="ERROR",
                task_id=task.task_id,
                title=task.title,
                kind=task.kind,
                worker_type=task.worker_type,
                elapsed_seconds=elapsed,
                error=err_text,
            )

        self._safe_callback(self._on_done, task)
        self._emit_state_change()

    def cancel(self, task_id: int) -> bool:
        """Request cooperative cancellation of a queued or running task."""
        changed = False
        with self._wait_cond:
            task = self._tasks.get(int(task_id))
            if task is None or not task.is_active or task.cancel_event.is_set():
                return False
            task.cancel_event.set()
            if task.status == "queued":
                task.status = "cancelled"
                task.finished_at = time.time()
                task.progress = "Cancelled"
            else:
                task.progress = "Cancelling…"
            changed = True
            self._wait_cond.notify_all()
        if changed:
            self._emit_state_change()
        return True

    def cancel_all(self) -> int:
        """Cancel all queued and running tasks; returns number of tasks cancelled."""
        cancelled = 0
        with self._wait_cond:
            now = time.time()
            for task in self._tasks.values():
                if task.is_active and not task.cancel_event.is_set():
                    task.cancel_event.set()
                    if task.status == "queued":
                        task.status = "cancelled"
                        task.finished_at = now
                        task.progress = "Cancelled"
                    else:
                        task.progress = "Cancelling…"
                    cancelled += 1
            if cancelled > 0:
                self._wait_cond.notify_all()
        if cancelled > 0:
            self._emit_state_change()
        return cancelled

    def get_task(self, task_id: int) -> Optional[OrchestratorTask]:
        with self._lock:
            return self._tasks.get(int(task_id))

    def list_tasks(
        self,
        limit: int = 20,
        active_only: bool = False,
    ) -> list[OrchestratorTask]:
        """Return tasks ordered newest-first, optionally filtered to active tasks."""
        cap = max(0, int(limit))
        if cap == 0:
            return []
        with self._lock:
            ordered = [
                self._tasks[tid]
                for tid in reversed(self._task_order)
                if tid in self._tasks
            ]
            if active_only:
                ordered = [t for t in ordered if t.is_active]
            return ordered[:cap]

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for t in self._tasks.values() if t.is_active)

    def status_snapshot(self, limit: int = 20) -> dict[str, Any]:
        """Return a JSON-serializable, secret-redacted snapshot for Dashboard & SSE."""
        with self._lock:
            all_tasks = [
                self._tasks[tid]
                for tid in reversed(self._task_order)
                if tid in self._tasks
            ]
            running_count = sum(1 for t in all_tasks if t.status == "running")
            queued_count = sum(1 for t in all_tasks if t.status == "queued")
            active_count = running_count + queued_count
            locked_repos = sorted(redact_secrets(r) for r in self._locked_repos)
            serialized = [t.to_dict() for t in all_tasks[: max(0, int(limit))]]
            return {
                "max_concurrent": self.max_concurrent,
                "active_count": active_count,
                "running_count": running_count,
                "queued_count": queued_count,
                "total_tasks": len(all_tasks),
                "locked_repos": locked_repos,
                "tasks": serialized,
            }

    def shutdown(self, timeout: float = 2.0) -> None:
        """Cancel all active tasks and join tracked worker threads cleanly within ``timeout``."""
        with self._wait_cond:
            self._shutdown_event.set()
            now = time.time()
            for task in self._tasks.values():
                if task.is_active:
                    task.cancel_event.set()
                    if task.status == "queued":
                        task.status = "cancelled"
                        task.finished_at = now
                        task.progress = "Cancelled"
            self._wait_cond.notify_all()
            threads = list(self._threads.values())

        deadline = time.monotonic() + max(0.05, float(timeout))
        for th in threads:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if th.is_alive() and th is not threading.current_thread():
                th.join(timeout=remaining)

        with self._lock:
            self._prune_dead_threads_locked()
