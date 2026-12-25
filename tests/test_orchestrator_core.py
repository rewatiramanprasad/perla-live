"""Unmocked tests for the Perla Multi-Worker Orchestrator Core Engine."""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from perla.brain.engine import StandaloneBrain
from perla.brain.tools import BrainToolRegistry
from perla.config import OrchestratorConfig
from perla.gateway.session_watcher import _run_subprocess_cancellable
from perla.orchestrator import (
    OrchestratorCommandHandler,
    OrchestratorCommandResult,
    OrchestratorNotifier,
    OrchestratorRouter,
    OrchestratorTask,
    RouteDecision,
    WorkerPool,
    is_orchestrator_command,
    make_task_title,
)


def _wait_until(predicate, timeout: float = 3.0, interval: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


# ---------------------------------------------------------------------------
# 1. Models & Secret Redaction
# ---------------------------------------------------------------------------


def test_task_model_title_clipping_and_secret_redaction() -> None:
    secret_prompt = (
        "Run audit with api_key=sk-supersecret1234567890 and "
        "token gsk_abcdef1234567890 and password=mySecretPass! "
        + ("x" * 120)
    )
    task = OrchestratorTask(
        task_id=7,
        title="",
        prompt=secret_prompt,
        kind="coding",
        worker_type="agy_headless",
        source="voice",
        status="running",
        progress="Checking Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3OCJ9.sig1234567890",
        summary="Finished using ghp_1234567890abcdef1234567890 and AIzaSyD1234567890abc",
        error="Failed connecting to postgres://admin:topsecret@db.internal:5432/app",
    )

    assert len(task.title) <= 80
    assert task.is_active is True
    assert task.elapsed_seconds >= 0.0

    data = task.to_dict()
    assert "prompt" not in data
    serialized = str(data)
    for leaked in (
        "sk-supersecret1234567890",
        "gsk_abcdef1234567890",
        "mySecretPass!",
        "eyJhbGciOiJIUzI1NiJ9",
        "ghp_1234567890abcdef1234567890",
        "AIzaSyD1234567890abc",
        "topsecret",
    ):
        assert leaked not in serialized

    assert make_task_title("   short   title  ") == "short title"
    assert len(make_task_title("a" * 200, max_len=80)) <= 80


def test_task_elapsed_and_active_lifecycle() -> None:
    t = OrchestratorTask(task_id=1, title="Test", prompt="Test", status="queued")
    assert t.is_active is True
    t.started_at = t.created_at + 0.1
    t.status = "running"
    assert t.is_active is True
    t.finished_at = t.started_at + 1.25
    t.status = "completed"
    assert t.is_active is False
    assert t.elapsed_seconds == pytest.approx(1.25, abs=0.01)


# ---------------------------------------------------------------------------
# 2. Router (English & Hinglish, Positive & Negative)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "utterance",
    [
        "workers",
        "workers status",
        "tasks status",
        "tasks dikhao",
        "tasks batao",
        "running tasks",
        "active tasks",
        "running workers",
        "active workers",
        "background tasks",
        "background workers",
        "mere workers",
        "orchestrator status",
        "/workers",
        "/tasks",
        "workers ka status batao",
        "cancel task 2",
        "task 2 cancel karo",
        "ruko task 2",
        "stop worker 2",
        "worker 2 band karo",
        "cancel all tasks",
        "sab tasks cancel karo",
        "sab workers band karo",
        "stop all workers",
        "task 2 ka result batao",
        "task 2 status",
        "last task result",
        "last worker result",
    ],
)
def test_router_recognizes_orchestrator_commands(utterance: str) -> None:
    assert is_orchestrator_command(utterance) is True
    dec = OrchestratorRouter.classify(utterance, auto_delegate=False)
    assert isinstance(dec, RouteDecision)
    assert dec.route == "orchestrator_cmd"


@pytest.mark.parametrize(
    ("utterance", "expected_clean"),
    [
        ("background mein refactor auth module", "refactor auth module"),
        ("background me run verify.sh", "run verify.sh"),
        ("worker ko de: full test suite chalao", "full test suite chalao"),
        ("delegate karo: deep research on sqlite wal", "deep research on sqlite wal"),
        ("run in background: codebase audit", "codebase audit"),
        ("agent chalao fix all linter errors", "fix all linter errors"),
        ("async chalao architecture design for sync", "architecture design for sync"),
        ("peeche chala do pull request review", "pull request review"),
        ("implement oauth refresh in background", "implement oauth refresh"),
    ],
)
def test_router_explicit_delegation_phrases_always_delegate(
    utterance: str,
    expected_clean: str,
) -> None:
    dec_agy = OrchestratorRouter.classify(utterance, active_backend="agy", auto_delegate=False)
    assert dec_agy.route == "delegate_worker"
    assert dec_agy.cleaned_prompt.lower() == expected_clean.lower()

    dec_claude = OrchestratorRouter.classify(utterance, active_backend="claude", auto_delegate=False)
    assert dec_claude.route == "delegate_worker"
    if dec_claude.kind == "coding":
        assert dec_claude.worker_type == "claude_headless"
        assert dec_agy.worker_type == "agy_headless"
        assert dec_claude.needs_write_lock is True
    elif dec_claude.kind == "research":
        assert dec_claude.worker_type == "brain_deep"
        assert dec_claude.needs_write_lock is False


@pytest.mark.parametrize(
    "utterance",
    [
        "Run the full test suite",
        "Please run verify.sh on this repo",
        "Do skeptic qa on the orchestrator",
        "Refactor the payment handler across modules",
        "Implement dark mode toggle",
        "Build feature for export to csv",
        "Fix all type errors in gateway",
        "Do a PR review for branch feat/auth",
        "Pull request review for #42",
        "Run a codebase audit for security",
    ],
)
def test_router_auto_delegates_heavy_coding_tasks(utterance: str) -> None:
    dec_agy = OrchestratorRouter.classify(utterance, active_backend="agy", auto_delegate=True)
    assert dec_agy.route == "delegate_worker"
    assert dec_agy.kind == "coding"
    assert dec_agy.worker_type == "agy_headless"
    assert dec_agy.needs_write_lock is True

    dec_claude = OrchestratorRouter.classify(utterance, active_backend="claude", auto_delegate=True)
    assert dec_claude.route == "delegate_worker"
    assert dec_claude.kind == "coding"
    assert dec_claude.worker_type == "claude_headless"
    assert dec_claude.needs_write_lock is True

    dec_off = OrchestratorRouter.classify(utterance, active_backend="agy", auto_delegate=False)
    assert dec_off.route == "direct"


@pytest.mark.parametrize(
    "utterance",
    [
        "Do deep research on vector quantization",
        "WebRTC audio buffering par research karo",
        "Give me a detailed comparison of Redis vs Valkey",
        "Analyze codebase for dependency cycles",
        "Create an architecture design for multi-region sync",
    ],
)
def test_router_auto_delegates_deep_research_without_write_lock(utterance: str) -> None:
    dec = OrchestratorRouter.classify(utterance, active_backend="claude", auto_delegate=True)
    assert dec.route == "delegate_worker"
    assert dec.kind == "research"
    assert dec.worker_type == "brain_deep"
    assert dec.needs_write_lock is False


@pytest.mark.parametrize(
    "utterance",
    [
        "",
        "   ",
        "what is refactoring?",
        "what is a codebase audit?",
        "explain how to implement OAuth",
        "can you explain architecture design?",
        "kya haal hai",
        "weather batao",
        "time kya hua",
        "remember that my standup is at 10am",
        "yaad rakho ki deploy Friday ko hai",
        "add todo buy coffee",
        "set timer for 5 minutes",
        "timer lagao 10 minute ka",
        "git status batao",
        "voiceprint status",
        "session status",
        "session 2 ka status batao",
        "status batao",
        "todo list dikhao",
    ],
)
def test_router_never_hijacks_normal_chat_or_other_domains(utterance: str) -> None:
    assert is_orchestrator_command(utterance) is False
    dec = OrchestratorRouter.classify(utterance, active_backend="agy", auto_delegate=True)
    assert dec.route == "direct", f"Unexpected route {dec} for {utterance!r}"


# ---------------------------------------------------------------------------
# 3. WorkerPool Concurrency, Repo Write-Lock Serialization, Cancellation
# ---------------------------------------------------------------------------


def test_pool_enforces_max_concurrent_and_callback_ordering() -> None:
    events: list[tuple[str, int]] = []
    events_lock = threading.Lock()
    active_lock = threading.Lock()
    current_active = 0
    peak_active = 0
    gate = threading.Event()
    started_two = threading.Event()

    def on_spawn(task: OrchestratorTask) -> None:
        with events_lock:
            events.append(("spawn", task.task_id))

    def on_progress(task: OrchestratorTask, msg: str) -> None:
        with events_lock:
            events.append(("progress", task.task_id))

    def on_done(task: OrchestratorTask) -> None:
        with events_lock:
            events.append(("done", task.task_id))

    pool = WorkerPool(
        max_concurrent=2,
        on_spawn=on_spawn,
        on_progress=on_progress,
        on_done=on_done,
    )
    try:
        def runner(task: OrchestratorTask, report_progress) -> str:
            nonlocal current_active, peak_active
            with active_lock:
                current_active += 1
                peak_active = max(peak_active, current_active)
                if current_active >= 2:
                    started_two.set()
            try:
                report_progress(f"working on {task.task_id}")
                gate.wait(timeout=2.0)
                return f"done-{task.task_id}"
            finally:
                with active_lock:
                    current_active -= 1

        tasks = [pool.submit(f"job {i}", runner=runner, kind="research") for i in range(5)]
        assert started_two.wait(timeout=2.0)
        # Allow queued threads to reach _acquire_slot and confirm cap holds
        time.sleep(0.05)
        assert peak_active == 2
        snap = pool.status_snapshot()
        assert snap["running_count"] == 2
        assert snap["queued_count"] == 3
        assert snap["active_count"] == 5

        gate.set()
        assert _wait_until(lambda: pool.active_count() == 0, timeout=3.0)
        assert peak_active == 2

        for t in tasks:
            assert t.status == "completed"
            assert t.summary == f"done-{t.task_id}"
            # Verify spawn always preceded done for every task
            idx_spawn = events.index(("spawn", t.task_id))
            idx_done = events.index(("done", t.task_id))
            assert idx_spawn < idx_done
    finally:
        pool.shutdown(timeout=2.0)


def test_pool_serializes_same_repo_write_locks_while_running_research_in_parallel(
    tmp_path: Path,
) -> None:
    repo_a = tmp_path / "repo-a"
    repo_a_alias = f"{repo_a}/."
    repo_b = tmp_path / "repo-b"

    coding1_started = threading.Event()
    coding1_release = threading.Event()
    research_ran_during_coding1 = threading.Event()
    other_repo_ran_during_coding1 = threading.Event()

    repo_a_overlap = False
    repo_a_in_flight = 0
    guard = threading.Lock()

    pool = WorkerPool(max_concurrent=4)
    try:
        def coding_repo_a_runner(task: OrchestratorTask, report_progress) -> str:
            nonlocal repo_a_in_flight, repo_a_overlap
            with guard:
                repo_a_in_flight += 1
                if repo_a_in_flight > 1:
                    repo_a_overlap = True
            try:
                if task.task_id == 1:
                    coding1_started.set()
                    coding1_release.wait(timeout=2.0)
                else:
                    time.sleep(0.02)
                return f"edited-{task.task_id}"
            finally:
                with guard:
                    repo_a_in_flight -= 1

        def research_runner(task: OrchestratorTask, report_progress) -> str:
            if coding1_started.is_set() and not coding1_release.is_set():
                research_ran_during_coding1.set()
            return "research-complete"

        def coding_repo_b_runner(task: OrchestratorTask, report_progress) -> str:
            if coding1_started.is_set() and not coding1_release.is_set():
                other_repo_ran_during_coding1.set()
            return "repo-b-complete"

        t1 = pool.submit(
            "refactor repo a step 1",
            runner=coding_repo_a_runner,
            kind="coding",
            repo_key=str(repo_a),
            needs_write_lock=True,
        )
        assert coding1_started.wait(timeout=2.0)

        # Second write-locked task on same repo (via alias path) must wait
        t2 = pool.submit(
            "refactor repo a step 2",
            runner=coding_repo_a_runner,
            kind="coding",
            repo_key=repo_a_alias,
            needs_write_lock=True,
        )
        # Read-only research task on SAME repo runs in parallel immediately!
        t3 = pool.submit(
            "analyze repo a architecture",
            runner=research_runner,
            kind="research",
            repo_key=str(repo_a),
            needs_write_lock=False,
        )
        # Write-locked coding task on DIFFERENT repo runs in parallel immediately!
        t4 = pool.submit(
            "refactor repo b",
            runner=coding_repo_b_runner,
            kind="coding",
            repo_key=str(repo_b),
            needs_write_lock=True,
        )

        assert research_ran_during_coding1.wait(timeout=2.0)
        assert other_repo_ran_during_coding1.wait(timeout=2.0)
        assert _wait_until(lambda: t3.status == "completed" and t4.status == "completed")
        # t2 must still be queued while t1 holds repo_a write lock
        assert t2.status == "queued"

        coding1_release.set()
        assert _wait_until(lambda: pool.active_count() == 0, timeout=3.0)
        assert repo_a_overlap is False
        assert t1.status == "completed"
        assert t2.status == "completed"
    finally:
        coding1_release.set()
        pool.shutdown(timeout=2.0)


def test_pool_cancel_task_waiting_on_repo_write_lock_aborts_immediately(
    tmp_path: Path,
) -> None:
    repo = str(tmp_path / "locked-repo")
    t1_started = threading.Event()
    t1_release = threading.Event()
    t2_invoked = threading.Event()

    pool = WorkerPool(max_concurrent=4)
    try:
        t1 = pool.submit(
            "hold repo lock",
            runner=lambda t, p: (t1_started.set(), t1_release.wait(2.0)) and "ok",
            kind="coding",
            repo_key=repo,
            needs_write_lock=True,
        )
        assert t1_started.wait(timeout=2.0)

        t2 = pool.submit(
            "wait on repo lock",
            runner=lambda t, p: (t2_invoked.set(), "should-not-run")[1],
            kind="coding",
            repo_key=repo,
            needs_write_lock=True,
        )
        assert t2.status == "queued"
        assert len(pool.list_tasks(active_only=True)) == 2

        assert pool.cancel(t2.task_id) is True
        assert t2.status == "cancelled"
        assert len(pool.list_tasks(active_only=True)) == 1

        t1_release.set()
        assert _wait_until(lambda: pool.active_count() == 0, timeout=2.0)
        assert t1.status == "completed"
        assert t2_invoked.is_set() is False
    finally:
        t1_release.set()
        pool.shutdown(timeout=2.0)


def test_pool_cancellation_of_queued_and_running_tasks_and_clean_shutdown() -> None:
    t1_started = threading.Event()
    t2_invoked = threading.Event()
    done_ids: list[int] = []
    done_lock = threading.Lock()

    def on_done(task: OrchestratorTask) -> None:
        with done_lock:
            done_ids.append(task.task_id)

    pool = WorkerPool(max_concurrent=1, on_done=on_done)
    try:
        def blocking_runner(task: OrchestratorTask, report_progress) -> str:
            t1_started.set()
            while not task.cancel_event.wait(timeout=0.02):
                pass
            return "partial-ignored"

        def never_should_run(task: OrchestratorTask, report_progress) -> str:
            t2_invoked.set()
            return "oops"

        t1 = pool.submit("long task 1", runner=blocking_runner)
        assert t1_started.wait(timeout=2.0)

        t2 = pool.submit("queued task 2", runner=never_should_run)
        assert t2.status == "queued"

        # Cancel queued task first — must abort immediately without invoking runner
        assert pool.cancel(t2.task_id) is True
        assert pool.cancel(t2.task_id) is False  # idempotent
        assert t2.status == "cancelled"
        assert _wait_until(lambda: t2.task_id in done_ids, timeout=2.0)
        assert t2_invoked.is_set() is False

        # Cancel running task
        assert pool.cancel(t1.task_id) is True
        assert _wait_until(lambda: t1.status == "cancelled", timeout=2.0)
        assert _wait_until(lambda: pool.active_count() == 0, timeout=2.0)

        # Test cancel_all on fresh tasks
        t3_started = threading.Event()

        def blocker3(task: OrchestratorTask, report_progress) -> str:
            t3_started.set()
            task.cancel_event.wait(timeout=5.0)
            return ""

        t3 = pool.submit("long task 3", runner=blocker3)
        assert t3_started.wait(timeout=2.0)
        t4 = pool.submit("queued task 4", runner=never_should_run)

        cancelled_n = pool.cancel_all()
        assert cancelled_n == 2
        assert _wait_until(lambda: pool.active_count() == 0, timeout=2.0)
        assert t3.status == "cancelled"
        assert t4.status == "cancelled"
        assert t2_invoked.is_set() is False
    finally:
        pool.shutdown(timeout=2.0)

    # Zero leaked worker threads after shutdown
    leaked = [th.name for th in threading.enumerate() if th.name.startswith("perla-worker-") and th.is_alive()]
    assert leaked == []

    # Submitting after shutdown fails cleanly
    with pytest.raises(RuntimeError):
        pool.submit("after shutdown", runner=lambda t, p: "no")


def test_pool_callback_exceptions_and_runner_failures_are_isolated() -> None:
    def exploding_cb(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("callback bug!")

    pool = WorkerPool(
        max_concurrent=2,
        max_history=3,
        on_spawn=exploding_cb,
        on_progress=exploding_cb,
        on_done=exploding_cb,
        on_state_change=exploding_cb,
    )
    try:
        def failing_runner(task: OrchestratorTask, report_progress) -> str:
            report_progress("Using sk-secret9876543210")
            raise ValueError("auth failed with api_key=gsk_leak1234567890")

        t_fail = pool.submit("fail test", runner=failing_runner)
        assert _wait_until(lambda: not t_fail.is_active, timeout=2.0)
        assert t_fail.status == "failed"
        assert "gsk_leak1234567890" not in t_fail.error
        assert "sk-secret9876543210" not in t_fail.progress

        # Pool still healthy and prunes history beyond max_history=3
        finished_tasks = []
        for i in range(4):
            finished_tasks.append(pool.submit(f"ok {i}", runner=lambda t, p: f"res-{t.task_id}"))
        assert _wait_until(lambda: pool.active_count() == 0, timeout=2.0)
        assert len(pool.list_tasks(limit=20)) == 3
        assert pool.get_task(t_fail.task_id) is None
        assert pool.get_task(finished_tasks[-1].task_id) is not None
    finally:
        pool.shutdown(timeout=2.0)


# ---------------------------------------------------------------------------
# 4. Commands Handler (Real WorkerPool Integration)
# ---------------------------------------------------------------------------


def test_command_handler_list_inspect_and_cancel() -> None:
    started = threading.Event()
    pool = WorkerPool(max_concurrent=2)
    handler = OrchestratorCommandHandler(pool)

    try:
        # Idle list
        res_idle = handler.handle("workers status")
        assert isinstance(res_idle, OrchestratorCommandResult)
        assert res_idle.matched is True
        assert res_idle.action == "list"
        assert "nahi chal raha" in res_idle.message.lower()

        # Negative commands must NOT match
        for non_cmd in (
            "git status batao",
            "voiceprint status",
            "session status",
            "status batao",
            "my tasks",
            "mere tasks",
            "show my tasks",
            "list my tasks",
            "mere tasks batao",
            "mere tasks dikhao",
            "list all tasks",
            "show all tasks",
        ):
            res_neg = handler.handle(non_cmd)
            assert res_neg.matched is False, f"Personal/other command hijacked: {non_cmd!r}"
            assert is_orchestrator_command(non_cmd) is False

        # Submit one fast completed task with a secret in its summary
        t1 = pool.submit(
            "audit api",
            runner=lambda t, p: "Audit passed, scrubbed sk-abc1234567890123",
            kind="coding",
        )
        assert _wait_until(lambda: t1.status == "completed", timeout=2.0)

        # Inspect by ID and last task result
        res_id = handler.handle(f"task {t1.task_id} ka result batao")
        assert res_id.matched is True
        assert res_id.action == "inspect"
        assert res_id.task_id == t1.task_id
        assert "Audit passed" in res_id.message
        assert "sk-abc1234567890123" not in res_id.message

        res_last = handler.handle("last worker result")
        assert res_last.matched is True
        assert res_last.task_id == t1.task_id

        # Submit a blocking task and cancel via Hinglish command
        def waiter(task: OrchestratorTask, report_progress) -> str:
            report_progress("running step 1")
            started.set()
            task.cancel_event.wait(timeout=5.0)
            return ""

        t2 = pool.submit("long runner", runner=waiter, kind="research")
        assert started.wait(timeout=2.0)

        res_list = handler.handle("/workers")
        assert res_list.matched is True
        assert f"#{t2.task_id}" in res_list.message

        res_cancel = handler.handle(f"worker {t2.task_id} band karo")
        assert res_cancel.matched is True
        assert res_cancel.action == "cancel_one"
        assert res_cancel.task_id == t2.task_id
        assert _wait_until(lambda: t2.status == "cancelled", timeout=2.0)

        # Cancel all with two fresh blocking tasks
        s3 = threading.Event()
        pool.submit("bg 3", runner=lambda t, p: (s3.set(), t.cancel_event.wait(5.0)) and "")
        assert s3.wait(timeout=2.0)
        pool.submit("bg 4", runner=lambda t, p: (t.cancel_event.wait(5.0)) and "")

        res_all = handler.handle("sab workers band karo")
        assert res_all.matched is True
        assert res_all.action == "cancel_all"
        assert "2" in res_all.message
        assert _wait_until(lambda: pool.active_count() == 0, timeout=2.0)
    finally:
        pool.shutdown(timeout=2.0)


# ---------------------------------------------------------------------------
# 5. Notifier (Voice Ack, Spoken Summary, Telegram Markdown, HUD Pill)
# ---------------------------------------------------------------------------


def test_notifier_formats_voice_telegram_and_hud_safely() -> None:
    task = OrchestratorTask(
        task_id=1,
        title="Refactor auth with gsk_secret99887766",
        prompt="Refactor auth",
        kind="coding",
        worker_type="agy_headless",
        source="voice",
        status="completed",
        summary=(
            "## Summary\n"
            "- Auth middleware passed (commit deadbeef1234)\n"
            "- Token sk-secret0011223344 scrubbed\n"
            "- All 42 tests green!"
        ),
    )

    ack = OrchestratorNotifier.format_spawn_ack(task)
    assert ack == (
        "Task #1 background worker ko de diya hai — "
        "aap aage baat kar sakte hain, complete hote hi bataungi!"
    )

    spoken = OrchestratorNotifier.format_completion_speech(task)
    assert "Task #1" in spoken
    assert "complete" in spoken.lower()
    assert "sk-secret0011223344" not in spoken
    assert "gsk_secret99887766" not in spoken
    assert "##" not in spoken

    tg = OrchestratorNotifier.format_telegram_update(task)
    assert "**Task #1" in tg
    assert "Completed" in tg
    assert "sk-secret0011223344" not in tg
    assert "gsk_secret99887766" not in tg

    # Failed & cancelled speech
    failed_task = OrchestratorTask(
        task_id=2,
        title="Deploy",
        prompt="Deploy",
        status="failed",
        error="Connection refused with password=supersecret",
    )
    failed_speech = OrchestratorNotifier.format_completion_speech(failed_task)
    assert "Task #2" in failed_speech
    assert "fail" in failed_speech.lower()
    assert "supersecret" not in failed_speech

    cancelled_task = OrchestratorTask(task_id=3, title="Build", prompt="Build", status="cancelled")
    assert "Task #3" in OrchestratorNotifier.format_completion_speech(cancelled_task)
    assert "cancel" in OrchestratorNotifier.format_completion_speech(cancelled_task).lower()

    # HUD pill reflects live WorkerPool active count
    gate = threading.Event()
    s1 = threading.Event()
    s2 = threading.Event()
    pool = WorkerPool(max_concurrent=2)
    try:
        assert OrchestratorNotifier.format_hud_pill(pool) == ""
        pool.submit("w1", runner=lambda t, p: (s1.set(), gate.wait(3.0)) and "ok")
        assert s1.wait(timeout=2.0)
        assert OrchestratorNotifier.format_hud_pill(pool) == "1 worker running"

        pool.submit("w2", runner=lambda t, p: (s2.set(), gate.wait(3.0)) and "ok")
        assert s2.wait(timeout=2.0)
        assert OrchestratorNotifier.format_hud_pill(pool) == "2 workers running"

        gate.set()
        assert _wait_until(lambda: pool.active_count() == 0, timeout=2.0)
        assert OrchestratorNotifier.format_hud_pill(pool) == ""
    finally:
        gate.set()
        pool.shutdown(timeout=2.0)


# ---------------------------------------------------------------------------
# 6. QA Hardening: Concurrency, Subprocess Tree Kill, Config, Brain/Tools
# ---------------------------------------------------------------------------


def test_pool_rapid_submit_and_shutdown_leaks_zero_threads() -> None:
    """Rapid concurrent submit() + shutdown() must never leave orphaned live worker threads."""
    for _round in range(5):
        pool = WorkerPool(max_concurrent=4, max_history=4)
        stop_submitting = threading.Event()
        errors: list[Exception] = []

        def submitter() -> None:
            while not stop_submitting.is_set():
                try:
                    pool.submit(
                        "rapid job",
                        runner=lambda t, p: (t.cancel_event.wait(timeout=0.05), "ok")[1],
                        kind="research",
                    )
                except RuntimeError:
                    break
                except Exception as exc:  # pragma: no cover - defensive
                    errors.append(exc)
                    break

        submit_threads = [threading.Thread(target=submitter) for _ in range(4)]
        for st in submit_threads:
            st.start()

        time.sleep(0.03)
        pool.shutdown(timeout=3.0)
        stop_submitting.set()
        for st in submit_threads:
            st.join(timeout=2.0)

        assert errors == []
        leaked = [
            th.name
            for th in threading.enumerate()
            if th.name.startswith("perla-worker-") and th.is_alive()
        ]
        assert leaked == []


def test_pool_set_max_concurrent_clamps_and_wakes_queued_worker() -> None:
    started1 = threading.Event()
    started2 = threading.Event()
    release = threading.Event()

    pool = WorkerPool(max_concurrent=1)
    try:
        pool.submit(
            "job 1",
            runner=lambda t, p: (started1.set(), release.wait(timeout=3.0), "ok1")[2],
            kind="research",
        )
        assert started1.wait(timeout=2.0)

        t2 = pool.submit(
            "job 2",
            runner=lambda t, p: (started2.set(), release.wait(timeout=3.0), "ok2")[2],
            kind="research",
        )
        time.sleep(0.05)
        assert t2.status == "queued"
        assert started2.is_set() is False

        # Bumping concurrency dynamically must immediately wake queued job 2
        pool.set_max_concurrent(2)
        assert pool.max_concurrent == 2
        assert started2.wait(timeout=2.0)

        # Clamping bounds [1, 8]
        pool.set_max_concurrent(99)
        assert pool.max_concurrent == 8
        pool.set_max_concurrent(0)
        assert pool.max_concurrent == 1
    finally:
        release.set()
        pool.shutdown(timeout=2.0)


def test_run_subprocess_cancellable_utf8_and_kills_grandchild(tmp_path: Path) -> None:
    # 1) UTF-8 Hinglish & emojis work cleanly both with and without cancel_event
    emoji_script = "print('Namaste Perla 🚀🔥 — sab theek hai!')"
    timed_out, cancelled, rc, out, err = _run_subprocess_cancellable(
        [sys.executable, "-c", emoji_script],
        timeout=5.0,
        cancel_event=None,
    )
    assert (timed_out, cancelled, rc) == (False, False, 0)
    assert "🚀🔥" in out
    assert err == ""

    ev_ok = threading.Event()
    timed_out2, cancelled2, rc2, out2, _ = _run_subprocess_cancellable(
        [sys.executable, "-c", emoji_script],
        timeout=5.0,
        cancel_event=ev_ok,
    )
    assert (timed_out2, cancelled2, rc2) == (False, False, 0)
    assert "🚀🔥" in out2

    # 2) Cancelling kills not only the direct child, but also any spawned grandchild process
    pid_file = tmp_path / "grandchild.pid"
    parent_script = (
        "import pathlib, subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8')\n"
        "time.sleep(30)\n"
    )
    cancel_ev = threading.Event()
    result_box: list[tuple[bool, bool, int, str, str]] = []

    def _run() -> None:
        result_box.append(
            _run_subprocess_cancellable(
                [sys.executable, "-c", parent_script],
                timeout=15.0,
                cancel_event=cancel_ev,
            )
        )

    th = threading.Thread(target=_run)
    th.start()

    grandchild_pid: int | None = None
    try:
        assert _wait_until(
            lambda: pid_file.is_file() and pid_file.read_text(encoding="utf-8").strip().isdigit(),
            timeout=5.0,
        )
        grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())

        cancel_ev.set()
        th.join(timeout=5.0)
        assert not th.is_alive()
        assert len(result_box) == 1
        t_out, c_flag, ret_code, _, _ = result_box[0]
        assert t_out is False
        assert c_flag is True
        assert ret_code == -1

        if os.name == "posix":
            def _pid_gone() -> bool:
                try:
                    os.kill(grandchild_pid, 0)
                    return False
                except ProcessLookupError:
                    return True
                except PermissionError:
                    return False

            assert _wait_until(_pid_gone, timeout=3.0), (
                f"Grandchild PID {grandchild_pid} survived process-group cancellation!"
            )
    finally:
        cancel_ev.set()
        if grandchild_pid is not None and os.name == "posix":
            try:
                os.kill(grandchild_pid, 9)
            except OSError:
                pass
        th.join(timeout=2.0)


def test_orchestrator_config_validates_timeout_bounds_and_non_finite() -> None:
    assert OrchestratorConfig(worker_timeout_seconds=float("nan")).worker_timeout_seconds == 300.0
    assert OrchestratorConfig(worker_timeout_seconds=float("inf")).worker_timeout_seconds == 300.0
    assert OrchestratorConfig(worker_timeout_seconds=float("-inf")).worker_timeout_seconds == 300.0
    assert OrchestratorConfig(worker_timeout_seconds=1.0).worker_timeout_seconds == 10.0
    assert OrchestratorConfig(worker_timeout_seconds=99999.0).worker_timeout_seconds == 3600.0
    assert math.isfinite(OrchestratorConfig(worker_timeout_seconds="invalid").worker_timeout_seconds)  # type: ignore[arg-type]


def test_list_worker_tasks_tool_bounds_count_and_keeps_valid_json() -> None:
    pool = WorkerPool(max_concurrent=4, max_history=20)
    try:
        for i in range(12):
            pool.submit(
                f"verbose task {i}",
                runner=lambda t, p: (p("P" * 230), "S" * 1500)[1],
                kind="research",
            )
        assert _wait_until(lambda: pool.active_count() == 0, timeout=3.0)

        reg = BrainToolRegistry(worker_pool=pool)
        raw_out = reg.execute("list_worker_tasks", {})
        parsed = json.loads(raw_out)
        assert len(parsed["tasks"]) <= 8
        for item in parsed["tasks"]:
            assert "prompt" not in item
            assert len(item["summary"]) <= 200
            assert len(item["progress"]) <= 200
    finally:
        pool.shutdown(timeout=2.0)


def test_standalone_brain_apple_fm_lazy_init_is_thread_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[object] = []
    create_lock = threading.Lock()

    class _DummyFM:
        def __init__(self) -> None:
            time.sleep(0.02)
            with create_lock:
                created.append(self)

        def close(self) -> None:
            pass

    monkeypatch.setattr("perla.brain.engine.AppleFoundationModelsClient", _DummyFM)
    brain = StandaloneBrain()
    barrier = threading.Barrier(6)
    results: list[object] = []
    res_lock = threading.Lock()

    def worker() -> None:
        barrier.wait(timeout=2.0)
        inst = brain._get_apple_fm_client()
        with res_lock:
            results.append(inst)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=3.0)

    assert len(created) == 1
    assert len(results) == 6
    assert all(r is created[0] for r in results)
