"""Real integration tests for the Perla Multi-Worker Orchestrator across Config, Brain Tools, Telegram, Dashboard, and Live PTY."""

from __future__ import annotations

import json
import queue
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from perla import live_pty as live_pty_mod
from perla.brain.engine import StandaloneBrain
from perla.brain.providers import ResolvedProvider
from perla.brain.streaming_client import StreamResult
from perla.brain.tools import BrainToolRegistry
from perla.bridge.telegram import (
    REMOTE_SAFE_BRAIN_TOOLS,
    TelegramBridge,
    build_bridge_from_config,
)
from perla.config import OrchestratorConfig, PerlaConfig, load_config
from perla.live_pty import PerlaLivePTY
from perla.memory import PersonalMemoryManager
from perla.orchestrator import RouteDecision, WorkerPool
from perla.utils.notes_timers import NotesAndTimersManager

REPO_ROOT = Path(__file__).resolve().parent.parent


def _wait_until(predicate, timeout: float = 4.0, interval: float = 0.015) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def _drain_speech(app: PerlaLivePTY) -> list[Any]:
    items: list[Any] = []
    while True:
        try:
            items.append(app._speak_queue.get_nowait())
        except queue.Empty:
            break
    return items


def _make_app(
    tmp_path: Path,
    *,
    backend: str = "agy",
    headless: bool = False,
    dashboard_enabled: bool = False,
    extra_yaml: str = "",
) -> PerlaLivePTY:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "ui:",
                "  enabled: false",
                "logging:",
                "  enabled: false",
                "dashboard:",
                f"  enabled: {'true' if dashboard_enabled else 'false'}",
                "  port: 0",
                "proactive:",
                "  enabled: false",
                "rag:",
                "  enabled: false",
                "memory:",
                "  enabled: false",
                "meetings:",
                "  enabled: false",
                "mentor:",
                "  enabled: false",
                "shell_hook:",
                "  enabled: false",
                "conversation:",
                "  vad_enabled: false",
                "  auto_persona: false",
                "brain:",
                "  backchannels_enabled: false",
                "gateway:",
                "  voice_style_prompt: false",
                extra_yaml,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    app = PerlaLivePTY(
        cfg,
        tmp_path,
        backend=backend,
        config_path=cfg_path,
        headless=headless,
    )
    app.hud = MagicMock()
    app.cues = MagicMock()
    app.playback = MagicMock()
    app.playback.is_playing = False
    app.kws._ready = False
    # Deterministic proactive gate defaults (not in call, not DND)
    app._get_proactive_gate_context = lambda: {  # type: ignore[method-assign]
        "is_muted": app._muted_event.is_set(),
        "mode": app.modes.name,
        "dnd_active": False,
        "active_app": "Terminal",
        "active_title": "zsh",
        "mic_busy": False,
    }
    return app


# ---------------------------------------------------------------------------
# 1. Config & YAML Integration
# ---------------------------------------------------------------------------


def test_orchestrator_config_defaults_yaml_overrides_and_clamping(tmp_path: Path) -> None:
    # Repo config.yaml has orchestrator enabled by default
    repo_cfg = load_config(REPO_ROOT / "config.yaml")
    assert repo_cfg.orchestrator.enabled is True
    assert repo_cfg.orchestrator.max_concurrent == 4
    assert repo_cfg.orchestrator.auto_delegate is True
    assert repo_cfg.orchestrator.speak_completions is True
    assert repo_cfg.orchestrator.telegram_notifications is True
    assert repo_cfg.orchestrator.worker_timeout_seconds == 300.0

    # Custom YAML overrides + bounds clamping
    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text(
        "orchestrator:\n"
        "  enabled: true\n"
        "  max_concurrent: 99\n"
        "  auto_delegate: false\n"
        "  speak_completions: false\n"
        "  telegram_notifications: false\n"
        "  worker_timeout_seconds: 2.5\n",
        encoding="utf-8",
    )
    loaded = load_config(custom_yaml)
    assert loaded.orchestrator.enabled is True
    assert loaded.orchestrator.max_concurrent == 8
    assert loaded.orchestrator.auto_delegate is False
    assert loaded.orchestrator.speak_completions is False
    assert loaded.orchestrator.telegram_notifications is False
    assert loaded.orchestrator.worker_timeout_seconds == 10.0

    low_cfg = OrchestratorConfig(max_concurrent=0, worker_timeout_seconds=-5.0)
    assert low_cfg.max_concurrent == 1
    assert low_cfg.worker_timeout_seconds == 10.0

    default_cfg = PerlaConfig()
    assert isinstance(default_cfg.orchestrator, OrchestratorConfig)
    assert default_cfg.orchestrator.enabled is True


# ---------------------------------------------------------------------------
# 2. Voice Delegation, Instant Ack, Completion Speech & Proactive Gates
# ---------------------------------------------------------------------------


def test_voice_explicit_background_delegation_never_injects_pty_and_speaks_with_follow_up_false(
    tmp_path: Path,
) -> None:
    app = _make_app(tmp_path, backend="agy")
    injected: list[str] = []
    app._inject_prompt = lambda p: injected.append(p)  # type: ignore[method-assign]

    allow_finish = threading.Event()
    started = threading.Event()
    seen_prompts: list[str] = []

    def _fake_runner_factory(decision: RouteDecision):
        def _runner(task, report_progress):
            seen_prompts.append(task.prompt)
            report_progress("Scanning repository files...")
            started.set()
            allow_finish.wait(timeout=3.0)
            return "Audit complete: zero critical issues found across 12 modules."

        return _runner

    app._build_worker_runner = _fake_runner_factory  # type: ignore[method-assign]

    # Attach fake Telegram bridge to verify completion notification push
    pushed_tg: list[str] = []
    fake_tg = MagicMock()
    fake_tg.is_configured = True
    fake_tg.send_proactive_message.side_effect = lambda msg, **_kw: pushed_tg.append(msg) or True
    app.telegram_bridge = fake_tg  # type: ignore[assignment]

    try:
        app._dispatch_user_query("background mein codebase audit karo")

        # NEVER calls _inject_prompt
        assert injected == []
        assert _wait_until(started.is_set)
        assert seen_prompts == ["codebase audit karo"]

        # Instant Hinglish ack queued with follow_up=False
        ack_items = _drain_speech(app)
        assert len(ack_items) == 1
        assert "Task #1" in str(ack_items[0])
        assert getattr(ack_items[0], "follow_up", True) is False

        # Let worker finish
        allow_finish.set()
        assert _wait_until(lambda: app.worker_pool.active_count() == 0)
        assert _wait_until(lambda: not app._speak_queue.empty())

        done_items = _drain_speech(app)
        assert len(done_items) == 1
        assert "Task #1 complete ho gaya hai" in str(done_items[0])
        assert getattr(done_items[0], "follow_up", True) is False

        # Telegram notification sent
        assert _wait_until(lambda: len(pushed_tg) == 1)
        assert "Task #1" in pushed_tg[0]
        assert "Audit complete" in pushed_tg[0]
    finally:
        app._cleanup_runtime()


def test_worker_completion_respects_call_dnd_mute_and_focus_gates(tmp_path: Path) -> None:
    app = _make_app(tmp_path, backend="agy")
    app._build_worker_runner = lambda _dec: (lambda _t, _p: "Done quietly.")  # type: ignore[method-assign]

    try:
        # 1) Muted -> suppresses completion speech
        app._muted_event.set()
        app._dispatch_user_query("background mein quick check")
        assert _wait_until(lambda: app.worker_pool.active_count() == 0)
        time.sleep(0.05)
        assert _drain_speech(app) == []
        app._muted_event.clear()

        # 2) DND active -> suppresses completion speech
        app._get_proactive_gate_context = lambda: {  # type: ignore[method-assign]
            "is_muted": False,
            "mode": "normal",
            "dnd_active": True,
            "active_app": "Terminal",
            "active_title": "zsh",
            "mic_busy": False,
        }
        app._dispatch_user_query("background mein dnd check")
        _drain_speech(app)  # drain ack
        assert _wait_until(lambda: app.worker_pool.active_count() == 0)
        time.sleep(0.05)
        assert _drain_speech(app) == []

        # 3) Active Zoom call -> suppresses completion speech
        app._get_proactive_gate_context = lambda: {  # type: ignore[method-assign]
            "is_muted": False,
            "mode": "normal",
            "dnd_active": False,
            "active_app": "zoom.us",
            "active_title": "Zoom Meeting",
            "mic_busy": False,
        }
        app._dispatch_user_query("background mein call check")
        _drain_speech(app)  # drain ack
        assert _wait_until(lambda: app.worker_pool.active_count() == 0)
        time.sleep(0.05)
        assert _drain_speech(app) == []
    finally:
        app._cleanup_runtime()


def test_normal_prompts_stay_direct_and_never_divert_to_worker_pool(tmp_path: Path) -> None:
    app = _make_app(tmp_path, backend="agy")
    injected: list[str] = []
    app._inject_prompt = lambda p: injected.append(p)  # type: ignore[method-assign]

    try:
        for prompt in (
            "Fix the Tailwind navbar layout in my frontend",
            "git status batao",
            "Run pytest now",
            "What is the capital of Japan?",
        ):
            app._clear_inflight_query()
            app._dispatch_user_query(prompt)
        assert len(injected) == 4
        assert app.worker_pool.status_snapshot()["total_tasks"] == 0
    finally:
        app._cleanup_runtime()


# ---------------------------------------------------------------------------
# 3. Voice Orchestrator Commands & Non-Blocking Session Relay
# ---------------------------------------------------------------------------


def test_voice_orchestrator_commands_in_handle_quick_command(tmp_path: Path) -> None:
    app = _make_app(tmp_path, backend="agy")

    gate1 = threading.Event()
    gate2 = threading.Event()
    started1 = threading.Event()
    started2 = threading.Event()

    def _blocking_runner(gate: threading.Event, started: threading.Event):
        def _run(task, report_progress):
            report_progress("Working...")
            started.set()
            while not gate.is_set() and not task.cancel_event.is_set():
                time.sleep(0.02)
            return "Finished cleanly"

        return _run

    try:
        t1 = app.worker_pool.submit(
            "Audit auth module",
            runner=_blocking_runner(gate1, started1),
            title="Audit auth module",
        )
        t2 = app.worker_pool.submit(
            "Benchmark parser",
            runner=_blocking_runner(gate2, started2),
            title="Benchmark parser",
        )
        assert _wait_until(lambda: started1.is_set() and started2.is_set())

        # "workers status"
        assert app._handle_quick_command("workers status") is True
        msgs = _drain_speech(app)
        assert msgs and "2 active" in str(msgs[-1])

        # "cancel task 1"
        assert app._handle_quick_command(f"cancel task {t1.task_id}") is True
        msgs = _drain_speech(app)
        assert msgs and f"Task #{t1.task_id}" in str(msgs[-1])
        assert _wait_until(lambda: app.worker_pool.get_task(t1.task_id).status == "cancelled")

        # Complete task 2 and inspect result via voice
        gate2.set()
        assert _wait_until(lambda: app.worker_pool.get_task(t2.task_id).status == "completed")
        _drain_speech(app)

        assert app._handle_quick_command(f"task {t2.task_id} ka result batao") is True
        msgs = _drain_speech(app)
        assert msgs and "Finished cleanly" in str(msgs[-1])

        # Spawn another task and test "sab tasks cancel karo"
        gate3 = threading.Event()
        started3 = threading.Event()
        t3 = app.worker_pool.submit(
            "Long lint pass",
            runner=_blocking_runner(gate3, started3),
            title="Long lint pass",
        )
        assert _wait_until(started3.is_set)
        assert app._handle_quick_command("sab tasks cancel karo") is True
        msgs = _drain_speech(app)
        assert msgs and "cancel" in str(msgs[-1]).lower()
        assert _wait_until(lambda: app.worker_pool.get_task(t3.task_id).status == "cancelled")
    finally:
        gate1.set()
        gate2.set()
        app._cleanup_runtime()


def test_slow_session_command_delegates_async_while_list_stays_sync(tmp_path: Path) -> None:
    app = _make_app(tmp_path, backend="agy")
    relay_started = threading.Event()
    relay_allow = threading.Event()

    class _FakeSessionWatcher:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def handle(self, text: str, **kwargs: Any):
            self.calls.append(text)
            if "ko bolo" in text.lower():
                relay_started.set()
                relay_allow.wait(timeout=3.0)
                return SimpleNamespace(
                    matched=True,
                    message="Session #1 replied: build green.",
                    speak=True,
                    spoken_summary="Build green.",
                )
            return SimpleNamespace(
                matched=True,
                message="Sessions: #1 agy",
                speak=True,
                spoken_summary="1 session active.",
            )

        def stop(self, timeout: float = 2.0) -> None:
            return None

    fake_sw = _FakeSessionWatcher()
    app.session_watcher = fake_sw  # type: ignore[assignment]

    try:
        # Instant list stays synchronous (does not spawn worker task)
        assert app._handle_quick_command("sessions batao") is True
        assert app.worker_pool.status_snapshot()["total_tasks"] == 0
        _drain_speech(app)

        # Slow session prompt delegates asynchronously and returns immediately
        t0 = time.monotonic()
        assert app._handle_quick_command("session 1 ko bolo run build checks") is True
        elapsed = time.monotonic() - t0
        assert elapsed < 0.5
        assert _wait_until(relay_started.is_set)
        assert app.worker_pool.status_snapshot()["total_tasks"] == 1
        assert app.worker_pool.get_task(1).worker_type == "session_relay"

        relay_allow.set()
        assert _wait_until(lambda: app.worker_pool.active_count() == 0)
        assert "build green" in (app.worker_pool.get_task(1).summary or "").lower()
    finally:
        relay_allow.set()
        app._cleanup_runtime()


# ---------------------------------------------------------------------------
# 4. BrainToolRegistry Orchestrator Tools & Safety
# ---------------------------------------------------------------------------


def test_brain_tool_registry_orchestrator_tools_and_backward_compat(tmp_path: Path) -> None:
    mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
    nt = NotesAndTimersManager(
        notes_path=tmp_path / "notes.md",
        state_path=tmp_path / "tasks_state.json",
    )

    try:
        # 1) Without worker_pool: NO orchestrator tools registered (preserves existing tool list)
        reg_plain = BrainToolRegistry(memory=mem, notes_timers=nt)
        plain_names = {s["function"]["name"] for s in reg_plain.schemas()}
        assert "delegate_task" not in plain_names
        assert "list_worker_tasks" not in plain_names
        assert "cancel_worker_task" not in plain_names

        # 2) With worker_pool + delegate_fn: all 3 tools registered and executable
        pool = WorkerPool(max_concurrent=2)
        gate = threading.Event()
        started = threading.Event()

        def _delegate(prompt: str, kind: str, title: str) -> dict[str, Any]:
            def _run(task, _prog):
                started.set()
                while not gate.is_set() and not task.cancel_event.is_set():
                    time.sleep(0.02)
                return f"Done: {prompt}"

            t = pool.submit(prompt, runner=_run, kind=kind, title=title or prompt, source="brain")
            return {
                "ok": True,
                "task_id": t.task_id,
                "status": t.status,
                "message": f"Task #{t.task_id} spawned.",
            }

        reg_orch = BrainToolRegistry(
            memory=mem,
            notes_timers=nt,
            worker_pool=pool,
            delegate_fn=_delegate,
        )
        orch_names = {s["function"]["name"] for s in reg_orch.schemas()}
        assert {"delegate_task", "list_worker_tasks", "cancel_worker_task"}.issubset(orch_names)

        # Execute delegate_task
        delegated = json.loads(
            reg_orch.execute(
                "delegate_task",
                {"prompt": "Deep research on WAL checkpoints", "kind": "research", "title": "WAL study"},
            )
        )
        assert delegated["ok"] is True
        tid = delegated["task_id"]
        assert _wait_until(started.is_set)

        # Execute list_worker_tasks
        listed = json.loads(reg_orch.execute("list_worker_tasks", {"active_only": True}))
        assert listed["active_count"] == 1
        assert listed["tasks"][0]["task_id"] == tid

        # Execute cancel_worker_task
        cancelled = json.loads(reg_orch.execute("cancel_worker_task", {"task_id": tid}))
        assert cancelled["ok"] is True
        assert _wait_until(lambda: pool.get_task(tid).status == "cancelled")

        # 3) Remote safety: list_worker_tasks & cancel_worker_task are in REMOTE_SAFE_BRAIN_TOOLS
        assert "list_worker_tasks" in REMOTE_SAFE_BRAIN_TOOLS
        assert "cancel_worker_task" in REMOTE_SAFE_BRAIN_TOOLS
        reg_remote = BrainToolRegistry(
            memory=mem,
            notes_timers=nt,
            worker_pool=pool,
            delegate_fn=_delegate,
            allowed_tools=REMOTE_SAFE_BRAIN_TOOLS | {"delegate_task"},
        )
        blocked = json.loads(
            reg_remote.execute("delegate_task", {"prompt": "sudo rm -rf /tmp/bad"})
        )
        assert blocked["ok"] is False
        assert blocked["status"] == "blocked"
        pool.shutdown(timeout=2.0)
    finally:
        nt.shutdown()


def test_standalone_live_pty_wires_worker_pool_into_brain_tools(tmp_path: Path) -> None:
    app = _make_app(tmp_path, backend="auto", headless=True)
    try:
        assert app.brain is not None
        assert app.brain.tools.worker_pool is app.worker_pool
        names = {s["function"]["name"] for s in app.brain.tools.schemas()}
        assert {"delegate_task", "list_worker_tasks", "cancel_worker_task"}.issubset(names)
    finally:
        app._cleanup_runtime()


# ---------------------------------------------------------------------------
# 5. TelegramBridge Orchestrator Control Commands
# ---------------------------------------------------------------------------


def test_telegram_bridge_answers_orchestrator_commands_instantly(tmp_path: Path) -> None:
    pool = WorkerPool(max_concurrent=2)
    gate = threading.Event()
    started = threading.Event()

    def _run(task, report_progress):
        report_progress("Running security scan")
        started.set()
        while not gate.is_set() and not task.cancel_event.is_set():
            time.sleep(0.02)
        return "All checks passed."

    sent: list[str] = []
    fake_api = MagicMock()
    fake_api.send_message.side_effect = lambda chat_id, text, **_kw: sent.append(text) or {"message_id": 1}

    mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
    nt = NotesAndTimersManager(
        notes_path=tmp_path / "notes.md",
        state_path=tmp_path / "tasks_state.json",
    )

    bridge = TelegramBridge(
        bot_token="123456:TESTTOKEN",
        allowed_chat_id="424242",
        memory=mem,
        notes_timers=nt,
        api_client=fake_api,
        chat_log_path=tmp_path / "tg_chat.jsonl",
        worker_pool=pool,
    )

    try:
        t1 = pool.submit("Security scan", runner=_run, title="Security scan")
        assert _wait_until(started.is_set)

        # /workers via handle_update (zero LLM stall)
        reply_list = bridge.handle_update(
            {"update_id": 1, "message": {"chat": {"id": 424242}, "text": "/workers"}}
        )
        assert reply_list is not None
        assert f"#{t1.task_id}" in reply_list
        assert "Security scan" in reply_list

        # cancel task 1 via handle_update
        reply_cancel = bridge.handle_update(
            {"update_id": 2, "message": {"chat": {"id": 424242}, "text": f"cancel task {t1.task_id}"}}
        )
        assert reply_cancel is not None
        assert "cancel" in reply_cancel.lower()
        assert _wait_until(lambda: pool.get_task(t1.task_id).status == "cancelled")

        # Existing `jobs` and `/mission` remain 100% intact
        reply_jobs = bridge.handle_update(
            {"update_id": 3, "message": {"chat": {"id": 424242}, "text": "jobs"}}
        )
        assert reply_jobs is not None and "job" in reply_jobs.lower()

        reply_mission = bridge.handle_update(
            {"update_id": 4, "message": {"chat": {"id": 424242}, "text": "/mission"}}
        )
        assert reply_mission is not None and "Mission Control" in reply_mission

        # build_bridge_from_config also wires worker_pool cleanly
        cfg = PerlaConfig()
        cfg.mentor.enabled = False
        built = build_bridge_from_config(cfg, memory=mem, notes_timers=nt, worker_pool=pool)
        try:
            assert built.worker_pool is pool
            assert built.orchestrator_commands is not None
            assert "Orchestrator status" in built.process_text("workers status")
        finally:
            built.stop()
    finally:
        gate.set()
        bridge.stop()
        pool.shutdown(timeout=2.0)
        nt.shutdown()


# ---------------------------------------------------------------------------
# 6. DashboardServer Live /api/workers Wiring
# ---------------------------------------------------------------------------


def test_live_pty_wires_worker_pool_into_dashboard_and_serves_api_workers(tmp_path: Path) -> None:
    app = _make_app(tmp_path, backend="agy", dashboard_enabled=True)
    gate = threading.Event()
    started = threading.Event()

    def _run(task, report_progress):
        report_progress("Indexing modules")
        started.set()
        while not gate.is_set() and not task.cancel_event.is_set():
            time.sleep(0.02)
        return "Indexed 42 modules."

    try:
        assert app.dashboard is not None
        assert app.dashboard._worker_pool is app.worker_pool
        app.dashboard.start()

        t1 = app.worker_pool.submit("Index modules", runner=_run, title="Index modules")
        assert _wait_until(started.is_set)

        with urllib.request.urlopen(f"{app.dashboard.url}/api/workers", timeout=3.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        assert payload["active_count"] == 1
        assert payload["tasks"][0]["task_id"] == t1.task_id
        assert payload["tasks"][0]["title"] == "Index modules"

        # Cancel via dashboard API
        req = urllib.request.Request(
            f"{app.dashboard.url}/api/workers/{t1.task_id}/cancel",
            data=b"{}",
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-Perla-CSRF": app.dashboard.csrf_token,
            },
        )
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            cancel_payload = json.loads(resp.read().decode("utf-8"))
        assert cancel_payload["cancelled"] is True
        assert _wait_until(lambda: app.worker_pool.get_task(t1.task_id).status == "cancelled")
    finally:
        gate.set()
        app._cleanup_runtime()


# ---------------------------------------------------------------------------
# 7. Clean Shutdown & Config Hot-Reload
# ---------------------------------------------------------------------------


def test_cleanup_runtime_cancels_workers_without_thread_leaks_and_reload_updates_config(
    tmp_path: Path,
) -> None:
    app = _make_app(tmp_path, backend="agy")
    started = threading.Event()

    def _long_worker(task, report_progress):
        report_progress("Busy working")
        started.set()
        while not task.cancel_event.is_set():
            time.sleep(0.02)
        return ""

    # Hot-reload updates orchestrator.max_concurrent live
    app.config_path.write_text(
        app.config_path.read_text(encoding="utf-8")
        + "\norchestrator:\n  enabled: true\n  max_concurrent: 6\n  auto_delegate: false\n",
        encoding="utf-8",
    )
    assert app.reload_config() is True
    assert app.worker_pool.max_concurrent == 6
    assert app.config.orchestrator.auto_delegate is False

    # Start running worker and verify _cleanup_runtime shuts it down cleanly
    task = app.worker_pool.submit("Long running task", runner=_long_worker, title="Long running task")
    assert _wait_until(started.is_set)
    assert app.worker_pool.active_count() == 1

    app._cleanup_runtime()

    assert task.cancel_event.is_set() is True
    assert task.status == "cancelled"
    assert app.worker_pool.active_count() == 0
    alive_worker_threads = [
        th for th in threading.enumerate() if th.name == f"perla-worker-{task.task_id}" and th.is_alive()
    ]
    assert alive_worker_threads == []


# ---------------------------------------------------------------------------
# 8. QA Regression Tests (Routing, Isolation, CLI Hardening, Gates & Relays)
# ---------------------------------------------------------------------------


def test_todo_list_phrases_route_to_notes_timers_not_orchestrator(tmp_path: Path) -> None:
    """With orchestrator.enabled=True, personal todo queries still hit NotesAndTimersManager."""
    app = _make_app(tmp_path, backend="agy")
    isolated_nt = NotesAndTimersManager(
        notes_path=tmp_path / "notes.md",
        state_path=tmp_path / "tasks_state.json",
    )
    app.notes_timers.shutdown()
    app.notes_timers = isolated_nt

    try:
        assert app.config.orchestrator.enabled is True
        app.notes_timers.add_todo("Review PR 42")

        for phrase in ("my tasks", "show my tasks", "mere tasks batao"):
            _drain_speech(app)
            assert app._handle_quick_command(phrase) is True
            spoken = _drain_speech(app)
            assert len(spoken) == 1
            msg = str(spoken[0])
            assert "Review PR 42" in msg
            assert "Orchestrator status" not in msg
            assert "background worker" not in msg.lower()
    finally:
        app._cleanup_runtime()


def test_orchestrator_disabled_skips_command_interception(tmp_path: Path) -> None:
    """Setting orchestrator.enabled=False disables OrchestratorCommandHandler in _handle_quick_command."""
    app = _make_app(
        tmp_path,
        backend="agy",
        extra_yaml="orchestrator:\n  enabled: false\n",
    )
    gate = threading.Event()
    started = threading.Event()

    def _run(task, _prog):
        started.set()
        while not gate.is_set() and not task.cancel_event.is_set():
            time.sleep(0.02)
        return "ok"

    try:
        assert app.config.orchestrator.enabled is False
        t1 = app.worker_pool.submit("Manual task", runner=_run, title="Manual task")
        assert _wait_until(started.is_set)

        assert app._handle_quick_command("workers status") is False
        assert app._handle_quick_command(f"cancel task {t1.task_id}") is False
        assert app._handle_quick_command("sab tasks cancel karo") is False
        assert _drain_speech(app) == []
        assert t1.cancel_event.is_set() is False
    finally:
        gate.set()
        app._cleanup_runtime()


def test_run_brain_deep_disables_tools_and_mentor_eval_and_isolates_apple_fm(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """_run_brain_deep always passes allow_tools=False, strip_mentor_eval=False, and isolates apple-fm/None."""
    app = _make_app(tmp_path, backend="auto", headless=True)

    try:
        assert app.brain is not None

        # 1) Unmocked StandaloneBrain with an active mentor drill + real BrainToolRegistry (with delegate_task)
        drill_consumed = {"count": 0}
        eval_applied = {"count": 0}

        class _ActiveDrillMentor:
            is_drill_active = True

            def build_drill_prompt(self, **_kw: Any) -> str:
                return "DRILL PROMPT SHOULD NOT BE INJECTED"

            def should_inject_context(self, **_kw: Any) -> bool:
                return True

            def build_mentor_context_snippet(self, **_kw: Any) -> str:
                return "MENTOR CONTEXT SHOULD NOT BE INJECTED"

            def apply_eval_trailer_if_active(self, text: str):
                eval_applied["count"] += 1
                return text, None

            def consume_pending_drill_turn(self):
                drill_consumed["count"] += 1
                return ("next drill question", False)

        captured_client_calls: list[dict[str, Any]] = []

        class _FakeStreamClient:
            def stream_chat(
                self,
                provider,
                messages,
                *,
                tools=None,
                on_token=None,
                cancel_event=None,
                **_kw: Any,
            ) -> StreamResult:
                captured_client_calls.append({"messages": messages, "tools": tools})
                text = "Deep analysis result."
                if on_token:
                    on_token(text)
                return StreamResult(content=text, finish_reason="stop")

        app.brain.mentor = _ActiveDrillMentor()
        app.brain.client = _FakeStreamClient()  # type: ignore[assignment]
        app.brain.get_provider_chain = lambda provider_override=None: [  # type: ignore[method-assign]
            ResolvedProvider(
                name="groq",
                display_name="Groq",
                base_url="https://api.groq.com/openai/v1",
                api_key="test-key",
                model="llama-3.3-70b-versatile",
            )
        ]

        # Spy on respond kwargs without replacing StandaloneBrain.respond execution
        respond_calls: list[dict[str, Any]] = []
        orig_respond = app.brain.respond

        def _spy_respond(user_text: str, **kwargs: Any):
            respond_calls.append(dict(kwargs))
            return orig_respond(user_text, **kwargs)

        monkeypatch.setattr(app.brain, "respond", _spy_respond)

        runner = app._build_worker_runner(
            RouteDecision(
                route="delegate_worker",
                kind="research",
                worker_type="brain_deep",
                reason="explicit_delegation",
                cleaned_prompt="Compare WAL vs rollback journal",
            )
        )
        t1 = app.worker_pool.submit("Compare WAL vs rollback journal", runner=runner, worker_type="brain_deep")
        assert _wait_until(lambda: app.worker_pool.get_task(t1.task_id).status == "completed")
        assert "Deep analysis result." in (app.worker_pool.get_task(t1.task_id).summary or "")

        assert len(respond_calls) == 1
        assert respond_calls[0]["save_to_session"] is False
        assert respond_calls[0]["auto_persona"] is False
        assert respond_calls[0]["allow_tools"] is False
        assert respond_calls[0]["strip_mentor_eval"] is False
        # Active mentor drill was never touched and no tools (incl. delegate_task) were exposed
        assert drill_consumed["count"] == 0
        assert eval_applied["count"] == 0
        assert len(captured_client_calls) == 1
        assert captured_client_calls[0]["tools"] is None

        # 2) When self.brain.config.provider == "apple-fm", an isolated StandaloneBrain is built
        created_brains: list[StandaloneBrain] = []
        orig_sb_init = StandaloneBrain.__init__

        def _track_sb_init(self_sb, *args, **kwargs):
            orig_sb_init(self_sb, *args, **kwargs)
            created_brains.append(self_sb)

        def _fake_isolated_respond(self_sb, prompt, **kwargs):
            assert kwargs.get("allow_tools") is False
            assert kwargs.get("strip_mentor_eval") is False
            assert self_sb.mentor is None
            assert self_sb.tools.mcp_manager is None
            assert self_sb.tools.allowed_tools == frozenset()
            return SimpleNamespace(text="Isolated Apple FM reply.", error="", cancelled=False)

        monkeypatch.setattr(StandaloneBrain, "__init__", _track_sb_init)
        monkeypatch.setattr(StandaloneBrain, "respond", _fake_isolated_respond)
        app.brain.config.provider = "apple-fm"

        t2 = app.worker_pool.submit("Isolated apple fm task", runner=runner, worker_type="brain_deep")
        assert _wait_until(lambda: app.worker_pool.get_task(t2.task_id).status == "completed")
        assert len(created_brains) == 1
        assert created_brains[0] is not app.brain
        assert "Isolated Apple FM reply." in (app.worker_pool.get_task(t2.task_id).summary or "")
    finally:
        app._cleanup_runtime()


def test_run_claude_cli_hardening_flags_and_double_dash(tmp_path: Path, monkeypatch) -> None:
    """_run_claude invokes [--print, --output-format, text, --disable-slash-commands, --, prompt]."""
    app = _make_app(tmp_path, backend="claude")
    captured: list[list[str]] = []

    monkeypatch.setattr(live_pty_mod.shutil, "which", lambda _b: "/usr/local/bin/claude")

    def _fake_subproc(cmd, *, timeout, cancel_event=None):
        captured.append(list(cmd))
        return (False, False, 0, "Claude hardened output", "")

    monkeypatch.setattr(live_pty_mod, "_run_subprocess_cancellable", _fake_subproc)

    try:
        runner = app._build_worker_runner(
            RouteDecision(
                route="delegate_worker",
                kind="coding",
                worker_type="claude_headless",
                reason="explicit_delegation",
                cleaned_prompt="--dangerously-skip-permissions /clear",
            )
        )
        t1 = app.worker_pool.submit(
            "--dangerously-skip-permissions /clear",
            runner=runner,
            worker_type="claude_headless",
        )
        assert _wait_until(lambda: app.worker_pool.get_task(t1.task_id).status == "completed")
        assert captured == [
            [
                "/usr/local/bin/claude",
                "--print",
                "--output-format",
                "text",
                "--disable-slash-commands",
                "--",
                "--dangerously-skip-permissions /clear",
            ]
        ]
    finally:
        app._cleanup_runtime()


def test_run_agy_strips_live_conversation_flags(tmp_path: Path, monkeypatch) -> None:
    """_run_agy strips --conversation, -r, and --resume (both forms) before headless execution."""
    app = _make_app(tmp_path, backend="agy")
    app.config.gateway.backends["agy"]["extra_args"] = [
        "--conversation",
        "live-conv-1",
        "--model",
        "gemini-2.5-pro",
        "-r",
        "live-conv-2",
        "--resume",
        "live-conv-3",
        "--conversation=eq-1",
        "--resume=eq-2",
        "-r=eq-3",
        "--sandbox",
    ]
    seen_extra: list[list[str]] = []

    monkeypatch.setattr(live_pty_mod.shutil, "which", lambda _b: "/usr/local/bin/agy")

    def _fake_agy_headless(prompt, *, timeout, binary, extra_args, cancel_event=None):
        seen_extra.append(list(extra_args or []))
        return (True, "Agy isolated result")

    monkeypatch.setattr(live_pty_mod, "run_agy_headless_query", _fake_agy_headless)

    try:
        runner = app._build_worker_runner(
            RouteDecision(
                route="delegate_worker",
                kind="coding",
                worker_type="agy_headless",
                reason="explicit_delegation",
                cleaned_prompt="Audit router",
            )
        )
        t1 = app.worker_pool.submit("Audit router", runner=runner, worker_type="agy_headless")
        assert _wait_until(lambda: app.worker_pool.get_task(t1.task_id).status == "completed")
        assert seen_extra == [["--model", "gemini-2.5-pro", "--sandbox"]]
    finally:
        app._cleanup_runtime()


def test_on_worker_task_done_muted_cancelled_and_nonblocking_telegram(tmp_path: Path) -> None:
    """_on_worker_task_done skips HUD/TTS when muted, skips spam on cancelled, and pushes Telegram async."""
    app = _make_app(tmp_path, backend="agy")
    hud_calls: list[tuple[str, str, str]] = []
    app._hud = lambda state, title, body="": hud_calls.append((state, title, body))  # type: ignore[method-assign]

    tg_block = threading.Event()
    tg_started = threading.Event()
    tg_messages: list[str] = []

    fake_tg = MagicMock()
    fake_tg.is_configured = True

    def _slow_tg_send(msg: str, **_kw: Any) -> bool:
        tg_started.set()
        tg_messages.append(msg)
        tg_block.wait(timeout=3.0)
        return True

    fake_tg.send_proactive_message.side_effect = _slow_tg_send
    app.telegram_bridge = fake_tg  # type: ignore[assignment]

    try:
        # 1) Muted (PROACTIVE_SUPPRESS): neither HUD nor TTS is triggered
        app._muted_event.set()
        hud_calls.clear()
        tg_messages.clear()
        tg_block.set()
        t_muted = app.worker_pool.submit("Muted job", runner=lambda _t, _p: "Muted result")
        assert _wait_until(lambda: app.worker_pool.get_task(t_muted.task_id).status == "completed")
        time.sleep(0.05)
        assert hud_calls == []
        assert _drain_speech(app) == []
        app._muted_event.clear()

        # 2) Cancelled task: returns early with no HUD clobber, no duplicate TTS, no Telegram spam
        hud_calls.clear()
        tg_messages.clear()
        started_c = threading.Event()

        def _cancel_runner(task, _p):
            started_c.set()
            while not task.cancel_event.is_set():
                time.sleep(0.01)
            return ""

        t_cancel = app.worker_pool.submit("Cancel job", runner=_cancel_runner)
        assert _wait_until(started_c.is_set)
        assert app.worker_pool.cancel(t_cancel.task_id) is True
        assert _wait_until(lambda: app.worker_pool.get_task(t_cancel.task_id).status == "cancelled")
        time.sleep(0.05)
        assert hud_calls == []
        assert _drain_speech(app) == []
        assert tg_messages == []

        # 3) Slow Telegram push must NOT block local TTS enqueue or WorkerPool completion
        hud_calls.clear()
        tg_messages.clear()
        tg_started.clear()
        tg_block.clear()

        t0 = time.monotonic()
        t_async = app.worker_pool.submit("Async TG job", runner=lambda _t, _p: "Ready fast.")
        assert _wait_until(lambda: not app._speak_queue.empty(), timeout=1.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.8
        assert _wait_until(tg_started.is_set, timeout=1.0)
        # Local TTS already queued with follow_up=False while Telegram thread is still blocked!
        spoken = _drain_speech(app)
        assert len(spoken) == 1
        assert getattr(spoken[0], "follow_up", True) is False
        assert "Ready fast." in str(spoken[0])
        assert len(hud_calls) == 1
        assert app.worker_pool.get_task(t_async.task_id).status == "completed"
        assert app.worker_pool.active_count() == 0
    finally:
        tg_block.set()
        app._cleanup_runtime()


def test_run_session_relay_propagates_errors_to_failed_status(tmp_path: Path) -> None:
    """_run_session_relay raises RuntimeError on *_error or unmatched so tasks finish as failed."""
    app = _make_app(tmp_path, backend="agy")
    responses = [
        SimpleNamespace(matched=True, action="send_prompt_error", message="Target session offline"),
        SimpleNamespace(matched=True, action="relay_error", message="Relay destination missing"),
        SimpleNamespace(matched=False, action="", message=""),
    ]

    class _FailingSessionWatcher:
        def handle(self, text: str, **kwargs: Any):
            return responses.pop(0)

        def stop(self, timeout: float = 2.0) -> None:
            return None

    app.session_watcher = _FailingSessionWatcher()  # type: ignore[assignment]

    try:
        runner = app._build_worker_runner(
            RouteDecision(
                route="delegate_worker",
                kind="session_relay",
                worker_type="session_relay",
                reason="session_relay_async",
                cleaned_prompt="session 1 ko bolo run tests",
            )
        )

        t1 = app.worker_pool.submit("session 1 ko bolo run tests", runner=runner, worker_type="session_relay")
        assert _wait_until(lambda: app.worker_pool.get_task(t1.task_id).status == "failed")
        assert "Target session offline" in (app.worker_pool.get_task(t1.task_id).error or "")

        t2 = app.worker_pool.submit("relay session 1 to session 2", runner=runner, worker_type="session_relay")
        assert _wait_until(lambda: app.worker_pool.get_task(t2.task_id).status == "failed")
        assert "Relay destination missing" in (app.worker_pool.get_task(t2.task_id).error or "")

        t3 = app.worker_pool.submit("session 9 ko bolo ping", runner=runner, worker_type="session_relay")
        assert _wait_until(lambda: app.worker_pool.get_task(t3.task_id).status == "failed")
        assert "Session relay failed." in (app.worker_pool.get_task(t3.task_id).error or "")
    finally:
        app._cleanup_runtime()
