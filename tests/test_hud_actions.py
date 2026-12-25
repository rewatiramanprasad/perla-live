"""Tests for PerlaHUD mini-button action dispatch, error logging, and Swift HUD contracts."""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

from perla.config import load_config
from perla.live_pty import PerlaLivePTY
from perla.ui.hud import PerlaHUD

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_hud_action_dispatch_for_all_mini_buttons(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    received: list[tuple[str, str | None]] = []

    def on_action(action: str, value: str | None = None) -> None:
        received.append((action, value))

    hud = PerlaHUD(tmp_path, enabled=False, on_action=on_action)
    lines = [
        json.dumps({"action": "push_to_talk"}),
        json.dumps({"action": "toggle_mute"}),
        json.dumps({"action": "stop_now"}),
        json.dumps({"action": "capture_screen"}),
        json.dumps({"action": "set_mode", "value": "brief"}),
    ]
    hud._proc = SimpleNamespace(stdout=io.StringIO("\n".join(lines) + "\n"))  # type: ignore[assignment]

    with caplog.at_level(logging.INFO, logger="perla.ui.hud"):
        hud._read_actions()

    assert received == [
        ("push_to_talk", None),
        ("toggle_mute", None),
        ("stop_now", None),
        ("capture_screen", None),
        ("set_mode", "brief"),
    ]
    info_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert any("push_to_talk" in m for m in info_msgs)
    assert any("toggle_mute" in m for m in info_msgs)
    assert any("stop_now" in m for m in info_msgs)
    assert any("capture_screen" in m for m in info_msgs)
    assert any("set_mode" in m and "brief" in m for m in info_msgs)


def test_hud_action_handler_exception_logged_at_warning_and_reader_survives(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    handled: list[str] = []

    def flaky_handler(action: str, value: str | None = None) -> None:
        if action == "capture_screen":
            raise RuntimeError("screen capture exploded")
        handled.append(action)

    hud = PerlaHUD(tmp_path, enabled=False, on_action=flaky_handler)
    stream = io.StringIO(
        "\n".join(
            [
                json.dumps({"action": "push_to_talk"}),
                json.dumps({"action": "capture_screen"}),
                json.dumps({"action": "toggle_mute"}),
                json.dumps({"action": "stop_now"}),
            ]
        )
        + "\n"
    )
    hud._proc = SimpleNamespace(stdout=stream)  # type: ignore[assignment]

    with caplog.at_level(logging.WARNING, logger="perla.ui.hud"):
        reader = threading.Thread(target=hud._read_actions, daemon=True)
        reader.start()
        reader.join(timeout=2.0)

    assert not reader.is_alive(), "Reader thread should have finished reading stream cleanly"
    assert handled == ["push_to_talk", "toggle_mute", "stop_now"]

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "capture_screen" in warnings[0].getMessage()
    assert "screen capture exploded" in warnings[0].getMessage()


def test_hud_dictate_toggle_exception_logged_at_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    handled: list[str] = []

    def broken_dictate() -> None:
        raise ValueError("dictate callback failed")

    hud = PerlaHUD(
        tmp_path,
        enabled=False,
        on_action=lambda a: handled.append(a),
        on_dictate_toggle=broken_dictate,
    )
    stream = io.StringIO(
        "\n".join(
            [
                json.dumps({"action": "dictate_toggle"}),
                json.dumps({"action": "stop_now"}),
            ]
        )
        + "\n"
    )
    hud._proc = SimpleNamespace(stdout=stream)  # type: ignore[assignment]

    with caplog.at_level(logging.WARNING, logger="perla.ui.hud"):
        hud._read_actions()

    assert handled == ["stop_now"]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "dictate_toggle" in warnings[0].getMessage()
    assert "dictate callback failed" in warnings[0].getMessage()


@pytest.mark.ui
def test_swift_hud_mini_buttons_and_hover_stability_contracts() -> None:
    swift_src = REPO_ROOT / "ui" / "PerlaHUD.swift"
    src = swift_src.read_text(encoding="utf-8")

    # 1. Non-draggable action bar prevents window drag from hijacking mini-button clicks
    assert "class NonDraggableActionBarView: NSView" in src
    assert "override var mouseDownCanMoveWindow: Bool { false }" in src
    assert "actionBar = NonDraggableActionBarView(" in src

    # 2. Mini-buttons: press highlight, generous 28x28 hit frame, and immediate hover collapse on click
    assert "class MiniActionButton: NSButton" in src
    assert "setButtonType(.momentaryPushIn)" in src
    assert "width: 28, height: 28" in src
    assert "collapseOrbHoverImmediately" in src
    for selector_fn in (
        "onMenuPushToTalk",
        "onMenuToggleMute",
        "onMenuStopNow",
        "onMenuCaptureScreen",
    ):
        assert f"func {selector_fn}()" in src

    # 3. Hover stability: .assumeInside in updateTrackingAreas + cursor-in-rect guard in handleOrbHover
    assert ".assumeInside" in src
    assert "panel.convertToScreen" in src
    assert "NSEvent.mouseLocation" in src
    assert "isCursorInsideGlassView" in src

    # 4. Screen state included in pop-out bubble chain and active bubble states
    assert 'state == "screen" && !sub.isEmpty' in src
    assert 'currentState == "screen"' in src
    assert 'prevState == "screen"' in src


@pytest.mark.ui
@pytest.mark.skipif(
    sys.platform != "darwin" or bool(os.environ.get("CI")),
    reason="macOS compiled Swift HUD binary check",
)
def test_compiled_hud_binary_fresh_and_handles_screen_bubble() -> None:
    swift_src = REPO_ROOT / "ui" / "PerlaHUD.swift"
    binary = REPO_ROOT / "ui" / "perla-hud"

    assert binary.is_file() and os.access(binary, os.X_OK)
    assert binary.stat().st_mtime >= swift_src.stat().st_mtime - 2.0

    proc = subprocess.Popen(
        [str(binary), "--position", "top-right", "--theme", "pearl", "--ephemeral"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None
    try:
        for payload in (
            {"state": "screen", "title": "Perla · Watching Screen...", "subtitle": "Looking at your screen..."},
            {"state": "action", "title": "Perla · Action", "subtitle": "Done"},
            {"state": "idle", "title": "Perla · Ready", "subtitle": ""},
        ):
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
            time.sleep(0.06)
        proc.stdin.close()
        rc = proc.wait(timeout=5.0)
        err = proc.stderr.read() if proc.stderr else ""
        assert rc == 0, f"HUD exited with rc={rc}, stderr={err!r}"
        assert err == "", f"Unexpected HUD stderr: {err!r}"
    finally:
        if proc.poll() is None:
            proc.kill()


def _make_live_app(tmp_path: Path, *, backend: str = "agy", headless: bool = False) -> PerlaLivePTY:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"ui": {"enabled": False}, "conversation": {"vad_enabled": False}}),
        encoding="utf-8",
    )
    cfg = load_config(str(cfg_path))
    app = PerlaLivePTY(cfg, tmp_path, backend=backend, config_path=cfg_path, headless=headless)
    app.playback = MagicMock()
    app.playback.is_playing = False
    app.hud = MagicMock()
    return app


def test_trigger_stop_now_cancels_inflight_query_backchannel_tts_and_updates_hud(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path, backend="agy", headless=False)
    r_fd, w_fd = os.pipe()
    try:
        app._master_fd = w_fd
        app._inject_prompt = lambda *args, **kwargs: None  # type: ignore[method-assign]
        cancel_spy = MagicMock(wraps=app._cancel_inflight_pty_generation)
        app._cancel_inflight_pty_generation = cancel_spy  # type: ignore[method-assign]

        # Simulate active inflight PTY query + active BackchannelTimer + queued/playing TTS
        app._dispatch_user_query("Explain quantum entanglement")
        assert app._has_inflight_query() is True

        bc_timer = MagicMock()
        bc_cancel = threading.Event()
        with app._backchannel_lock:
            app._active_backchannel = bc_timer
            app._active_bc_cancel = bc_cancel

        app.playback.is_playing = True
        app._speak_queue.put("queued speech")
        app.hud.reset_mock()

        app.trigger_stop_now()

        cancel_spy.assert_called_once()
        assert os.read(r_fd, 16) == b"\x1b"
        assert app._has_inflight_query() is False
        assert app._pty_cancel_grace_until > time.monotonic()
        assert app._brain_cancel_event.is_set() is True
        assert app._barge_in_event.is_set() is True
        bc_timer.cancel.assert_called_once()
        assert bc_cancel.is_set() is True
        app.playback.stop.assert_called_once()
        assert app._speak_queue.empty()

        app.hud.update.assert_called()
        hud_kwargs = app.hud.update.call_args.kwargs
        assert hud_kwargs["state"] == "action"
        assert hud_kwargs["title"] == "Perla · Stopped"
        assert hud_kwargs["subtitle"] == "Cancelled active response"
    finally:
        app._master_fd = None
        os.close(r_fd)
        os.close(w_fd)
        app.dictation.close()


def test_trigger_stop_now_when_idle_emits_brief_hud_feedback(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path, backend="agy", headless=False)
    try:
        cancel_spy = MagicMock()
        app._cancel_inflight_pty_generation = cancel_spy  # type: ignore[method-assign]
        app.hud.reset_mock()

        app.trigger_stop_now()

        cancel_spy.assert_not_called()
        app.playback.stop.assert_called_once()
        app.hud.update.assert_called()
        hud_kwargs = app.hud.update.call_args.kwargs
        assert hud_kwargs["state"] == "action"
        assert hud_kwargs["title"] == "Perla · Ready"
        assert hud_kwargs["subtitle"] == "Already idle"
    finally:
        app.dictation.close()


def test_handle_hud_action_logs_info_and_dispatches_mini_actions(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    app = _make_live_app(tmp_path, backend="agy", headless=True)
    try:
        app.trigger_push_to_talk = MagicMock()  # type: ignore[method-assign]
        app.toggle_mute = MagicMock()  # type: ignore[method-assign]
        app.trigger_stop_now = MagicMock()  # type: ignore[method-assign]

        screen_called = threading.Event()
        screen_prompts: list[str] = []

        def fake_screen(prompt: str) -> None:
            screen_prompts.append(prompt)
            screen_called.set()

        app._handle_screen_request = fake_screen  # type: ignore[method-assign]

        with caplog.at_level(logging.INFO, logger="perla_live"):
            app.handle_hud_action("push_to_talk")
            app.handle_hud_action("toggle_mute")
            app.handle_hud_action("stop_now")
            app.handle_hud_action("capture_screen")

        assert screen_called.wait(timeout=2.0), "capture_screen should dispatch _handle_screen_request"
        app.trigger_push_to_talk.assert_called_once()
        app.toggle_mute.assert_called_once()
        app.trigger_stop_now.assert_called_once()
        assert len(screen_prompts) == 1

        info_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        for action in ("push_to_talk", "toggle_mute", "stop_now", "capture_screen"):
            assert f"HUD action received: {action}" in info_msgs
    finally:
        app.dictation.close()


def test_trigger_stop_now_while_speaking_preserves_stopped_hud_and_skips_followup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
    app = _make_live_app(tmp_path, backend="agy", headless=False)
    started = threading.Event()
    finished = threading.Event()

    class _SlowStreamTTS:
        sample_rate = 24000

        def synthesize_stream(self, text: str, *, cancel_event=None, **_kw):
            started.set()
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if cancel_event is not None and cancel_event.is_set():
                    return
                yield np.full(240, 0.1, dtype=np.float32), 24000
                time.sleep(0.01)

    def _play_stream(chunk_iter, *, cancel_event=None, **_kw) -> bool:
        for _ in chunk_iter:
            if cancel_event is not None and cancel_event.is_set():
                return False
        return True

    app.tts = _SlowStreamTTS()
    app._can_use_persistent_turn_stream = lambda: False  # type: ignore[method-assign]
    app.playback.play_pcm_stream = _play_stream  # type: ignore[method-assign]
    app.modes.set_mode("study")

    def _run_speak() -> None:
        try:
            app._speak_text("Pehla sentence bol rahi hoon. Doosra sentence bhi lamba hai.")
        finally:
            finished.set()

    t = threading.Thread(target=_run_speak, daemon=True)
    t.start()
    try:
        assert started.wait(timeout=2.0), "Speech did not start"
        time.sleep(0.03)
        app.hud.reset_mock()

        app.trigger_stop_now()
        assert finished.wait(timeout=2.0), "_speak_text stalled after trigger_stop_now()"

        # Must NOT arm follow-up and must NOT overwrite "Perla · Stopped" with "Perla · Listening..."
        assert app._follow_up_event.is_set() is False
        assert app._manual_stop_event.is_set() is False
        assert app._barge_in_event.is_set() is False
        titles = [c.kwargs.get("title") for c in app.hud.update.call_args_list]
        assert "Perla · Stopped" in titles
        assert "Perla · Listening..." not in titles
        assert titles[-1] == "Perla · Stopped"
    finally:
        app._stop_event.set()
        t.join(timeout=2.0)
        app.dictation.close()


def test_trigger_stop_now_cancels_pty_turn_running_over_20_seconds(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path, backend="agy", headless=False)
    r_fd, w_fd = os.pipe()
    try:
        app._master_fd = w_fd
        app._inject_prompt = lambda text: None  # type: ignore[method-assign]
        app._dispatch_user_query("Run full integration audit across repo")

        # Simulate turn running for 45s (> 20s supersede window)
        with app._inflight_lock:
            app._inflight_ts = time.monotonic() - 45.0

        assert app._has_inflight_query() is False
        assert app._has_unanswered_inflight_query() is True

        app.hud.reset_mock()
        app.trigger_stop_now()

        assert os.read(r_fd, 16) == b"\x1b"
        assert app._has_unanswered_inflight_query() is False
        assert app.hud.update.call_args.kwargs["title"] == "Perla · Stopped"
    finally:
        app._master_fd = None
        os.close(r_fd)
        os.close(w_fd)
        app.dictation.close()
