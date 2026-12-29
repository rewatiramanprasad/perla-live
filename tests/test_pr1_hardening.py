"""Hardening & regression tests for PR #1: Claude Telegram routing, watcher scoping,
Focus Guardian call-gates/hot-reload, Dashboard custom voiceprints_dir, and atomic voiceprint adapt."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from perla.audio.voiceprint import OwnerVoiceprintVerifier, VoiceprintRegistry
from perla.config import load_config
from perla.gateway.claude_watcher import (
    ClaudeTranscriptWatcher,
    extract_claude_user_prompt,
    is_claude_turn_end,
    snapshot_claude_session_files,
)
from perla.live_pty import PerlaLivePTY, _claude_resume_session_id, _claude_uses_continue
from perla.proactive.focus_guardian import FocusGuardian
from perla.stt.whisper_mlx import filter_segments
from perla.web.dashboard import DashboardPaths, DashboardServer


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


class _FakeStream:
    seed = 0

    def accept_waveform(self, sr, sig):
        self.seed = int(round(float(sig[0]) * 1000))

    def input_finished(self):
        pass


class _FakeExtractor:
    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def create_stream(self):
        return _FakeStream()

    def compute(self, stream):
        rng = np.random.default_rng(int(stream.seed))
        return rng.normal(size=self.dim)


def _clip(seed: int) -> np.ndarray:
    sig = np.full(16000, 0.01, dtype=np.float32)
    sig[0] = seed / 1000.0
    return sig


# ---------- Claude watcher scoping & record parsing ----------


def test_extract_claude_user_prompt_and_turn_end():
    assert extract_claude_user_prompt({"type": "user", "message": {"content": "hello"}}) == "hello"
    assert (
        extract_claude_user_prompt(
            {
                "type": "user",
                "message": {
                    "content": [
                        {"type": "tool_result", "content": "ok"},
                        {"type": "text", "text": "[Telegram] check git"},
                    ]
                },
            }
        )
        == "[Telegram] check git"
    )
    assert extract_claude_user_prompt({"type": "user", "isSidechain": True, "content": "hi"}) == ""
    assert extract_claude_user_prompt({"type": "user", "isMeta": True, "content": "hi"}) == ""
    assert extract_claude_user_prompt({"type": "assistant", "content": "hi"}) == ""
    # P2 #8: toolUseResult + <system-reminder> records must NEVER flip turn_is_remote to False
    assert (
        extract_claude_user_prompt(
            {
                "type": "user",
                "toolUseResult": {"stdout": "clean"},
                "message": {
                    "content": [
                        {"type": "tool_result", "content": "ok"},
                        {"type": "text", "text": "<system-reminder>reminder text</system-reminder>"},
                    ]
                },
            }
        )
        == ""
    )
    assert (
        extract_claude_user_prompt(
            {
                "type": "user",
                "message": {
                    "content": [
                        {"type": "tool_result", "content": "ok"},
                        {"type": "text", "text": "<system-reminder>auto note</system-reminder>"},
                    ]
                },
            }
        )
        == ""
    )

    assert is_claude_turn_end({"type": "system", "subtype": "turn_duration"}) is True
    assert is_claude_turn_end({"type": "assistant", "message": {"stop_reason": "end_turn"}}) is True
    assert (
        is_claude_turn_end({"type": "assistant", "message": {"stop_reason": "stop_sequence"}})
        is True
    )
    assert (
        is_claude_turn_end({"type": "assistant", "message": {"stop_reason": "tool_use"}}) is False
    )


def test_claude_watcher_pinned_session_and_subagent_exclusion(tmp_path: Path):
    proj = tmp_path / "proj-a"
    pinned = proj / "sess-pinned.jsonl"
    other = proj / "sess-other.jsonl"
    subagent = proj / "sess-pinned" / "subagents" / "agent-1.jsonl"
    _append_jsonl(pinned, {"type": "assistant", "uuid": "u0", "message": {"role": "assistant", "content": "old"}})
    _append_jsonl(other, {"type": "assistant", "uuid": "o0", "message": {"role": "assistant", "content": "other old"}})

    watcher = ClaudeTranscriptWatcher(projects_dir=tmp_path, session_id="sess-pinned")

    _append_jsonl(other, {"type": "assistant", "uuid": "o1", "message": {"role": "assistant", "content": "other new"}})
    _append_jsonl(subagent, {"type": "assistant", "uuid": "s1", "message": {"role": "assistant", "content": "subagent text"}})
    _append_jsonl(pinned, {"type": "assistant", "uuid": "u1", "message": {"role": "assistant", "content": "pinned new"}})

    texts = watcher.poll()
    assert texts == ["pinned new"]


def test_claude_watcher_new_sessions_only_locks_newest_top_level_file(tmp_path: Path):
    proj = tmp_path / "proj-a"
    existing = proj / "old-session.jsonl"
    _append_jsonl(existing, {"type": "assistant", "uuid": "e0", "message": {"role": "assistant", "content": "old"}})

    watcher = ClaudeTranscriptWatcher(projects_dir=tmp_path, new_sessions_only=True)

    # Pre-existing session updates are ignored
    _append_jsonl(existing, {"type": "assistant", "uuid": "e1", "message": {"role": "assistant", "content": "from other tab"}})
    assert watcher.poll() == []

    # Two new top-level files appear; watcher locks onto the newest by mtime
    older_new = proj / "new-older.jsonl"
    newest = proj / "new-latest.jsonl"
    _append_jsonl(older_new, {"type": "assistant", "uuid": "n1", "message": {"role": "assistant", "content": "older new"}})
    os.utime(older_new, (1_700_000_000, 1_700_000_000))
    _append_jsonl(newest, {"type": "assistant", "uuid": "n2", "message": {"role": "assistant", "content": "my session"}})
    os.utime(newest, (1_700_000_100, 1_700_000_100))

    assert watcher.poll() == ["my session"]
    # Subsequent updates to the other new session remain ignored
    _append_jsonl(older_new, {"type": "assistant", "uuid": "n3", "message": {"role": "assistant", "content": "ignored"}})
    assert watcher.poll() == []


def test_claude_watcher_ignores_saved_copies_of_old_replies(tmp_path: Path):
    session = tmp_path / "proj" / "s.jsonl"
    watcher = ClaudeTranscriptWatcher(projects_dir=tmp_path)
    reply = {"role": "assistant", "content": [{"type": "text", "text": "hello"}]}
    _append_jsonl(session, {"type": "assistant", "uuid": "a1", "message": reply})
    # Claude Code also stores what it sent to the API, which repeats earlier replies
    _append_jsonl(session, {"type": "api-request-blob", "hash": "h1", "message": reply})
    assert watcher.poll() == ["hello"]


def test_claude_resume_session_id_variants(tmp_path: Path):
    for args, expected in (
        (["--resume", "abc-123"], "abc-123"),
        (["-r", "def-456"], "def-456"),
        (["--resume=ghi-789"], "ghi-789"),
        (["--verbose"], None),
    ):
        cfg = load_config(None)
        cfg.gateway.backends["claude"]["extra_args"] = args
        assert _claude_resume_session_id(cfg) == expected


# ---------- Claude Telegram live routing (no TTS leak) ----------


def test_claude_telegram_remote_turn_routes_back_without_laptop_tts(tmp_path: Path, monkeypatch):
    cfg = load_config(None)
    cfg.gateway.active_backend = "claude"
    cfg.gateway.backends["claude"]["extra_args"] = ["--resume", "live-claude-1"]

    projects_dir = tmp_path / "claude_projects"
    session_file = projects_dir / "workspace" / "live-claude-1.jsonl"
    session_file.parent.mkdir(parents=True, exist_ok=True)
    session_file.write_text("", encoding="utf-8")

    # Point ClaudeTranscriptWatcher default projects_dir at tmp_path for this test
    monkeypatch.setattr("perla.gateway.claude_watcher.DEFAULT_CLAUDE_PROJECTS_DIR", projects_dir)

    app = PerlaLivePTY(cfg, tmp_path, backend="claude")
    app.hud = MagicMock()
    app._master_fd = 1  # fake active PTY fd
    app._child_pid = os.getpid()

    spoken: list[str] = []
    injected: list[str] = []
    monkeypatch.setattr(app, "_enqueue_speech", lambda text, **kw: spoken.append(text))

    def _fake_inject(prompt: str) -> None:
        injected.append(prompt)
        # Simulate Claude Code writing user turn, interim tool text, final assistant end_turn
        _append_jsonl(session_file, {"type": "user", "message": {"content": prompt}})
        _append_jsonl(
            session_file,
            {
                "type": "assistant",
                "uuid": "r1",
                "message": {"role": "assistant", "stop_reason": "tool_use", "content": "Checking git..."},
            },
        )
        _append_jsonl(
            session_file,
            {
                "type": "assistant",
                "uuid": "r2",
                "message": {"role": "assistant", "stop_reason": "end_turn", "content": "Repo clean hai."},
            },
        )

    monkeypatch.setattr(app, "_inject_prompt", _fake_inject)

    watcher_thread = threading.Thread(target=app._transcript_watcher, daemon=True)
    watcher_thread.start()
    time.sleep(0.15)  # allow ClaudeTranscriptWatcher.seed_existing() to finish before inject
    try:
        ok, reply = app.dispatch_remote_agy_query("git status batao", timeout=5.0)
        assert ok is True
        assert reply == "Repo clean hai."
        assert injected == ["[Telegram] git status batao"]
        assert spoken == []  # zero laptop speaker TTS leak!

        # A subsequent local user turn MUST still speak normally
        _append_jsonl(session_file, {"type": "user", "message": {"content": "hello perla"}})
        _append_jsonl(
            session_file,
            {
                "type": "assistant",
                "uuid": "l1",
                "message": {"role": "assistant", "stop_reason": "end_turn", "content": "Hi Raman!"},
            },
        )
        deadline = time.monotonic() + 3.0
        while not spoken and time.monotonic() < deadline:
            time.sleep(0.05)
        assert spoken and "Hi Raman" in spoken[0]
    finally:
        app._stop_event.set()
        watcher_thread.join(timeout=2.0)


# ---------- Focus Guardian call-gate & hot-reload ----------


def test_focus_guardian_respects_call_gate_and_mute(tmp_path: Path, monkeypatch):
    cfg = load_config(None)
    cfg.focus_guardian.enabled = True
    cfg.focus_guardian.nudge_after_seconds = 30
    cfg.focus_guardian.stats_path = str(tmp_path / "focus.json")
    app = PerlaLivePTY(cfg, tmp_path, backend="agy")
    app.hud = MagicMock()

    spoken: list[tuple[str, dict]] = []
    huds: list[tuple[str, str, str]] = []
    monkeypatch.setattr(app, "_enqueue_speech", lambda text, **kw: spoken.append((text, kw)))
    monkeypatch.setattr(app, "_hud", lambda state, title, detail="": huds.append((state, title, detail)))
    monkeypatch.setattr("perla.live_pty.get_frontmost_app", lambda: "Google Chrome")
    monkeypatch.setattr(
        "perla.live_pty.get_active_browser_tab",
        lambda app_name, only_if_frontmost=False: ("Google Chrome", "YouTube", "https://youtube.com"),
    )

    # Prime FocusGuardian with real tick() behavior via monotonic timestamps
    t_now = [0.0]

    def _real_tick_wrapper(a: str, t: str, **kw):
        t_now[0] += 60.0
        return FocusGuardian.tick(app.focus_guardian, a, t, now=t_now[0], today="2026-12-25", **kw)

    app.focus_guardian.tick("Google Chrome", "YouTube", now=0.0, today="2026-12-25")
    monkeypatch.setattr(app.focus_guardian, "tick", _real_tick_wrapper)

    # 1. During an active Zoom/Meet call -> HUD pill ONLY, zero speech
    monkeypatch.setattr(
        app,
        "_get_proactive_gate_context",
        lambda: {
            "is_muted": False,
            "mode": "normal",
            "dnd_active": False,
            "active_app": "zoom.us",
            "active_title": "Zoom Meeting",
            "mic_busy": False,
        },
    )
    app._check_focus_guardian()
    assert len(huds) == 1
    assert spoken == []

    # 2. When muted -> fully suppressed (neither HUD nor speech, AND no phantom nudge counted!)
    huds.clear()
    app.focus_guardian._last_nudge = None
    nudges_before_mute = app.focus_guardian._stats["2026-12-25"]["nudges"]
    monkeypatch.setattr(
        app,
        "_get_proactive_gate_context",
        lambda: {
            "is_muted": True,
            "mode": "normal",
            "dnd_active": False,
            "active_app": "Google Chrome",
            "active_title": "YouTube",
            "mic_busy": False,
        },
    )
    app._check_focus_guardian()
    assert huds == []
    assert spoken == []
    assert app.focus_guardian._stats["2026-12-25"]["nudges"] == nudges_before_mute
    assert app.focus_guardian._last_nudge is None

    # 3. Normal unmuted non-call -> both HUD and speech, with follow_up=False (P1 #2)
    monkeypatch.setattr(
        app,
        "_get_proactive_gate_context",
        lambda: {
            "is_muted": False,
            "mode": "normal",
            "dnd_active": False,
            "active_app": "Google Chrome",
            "active_title": "YouTube",
            "mic_busy": False,
        },
    )
    app._check_focus_guardian()
    assert len(huds) == 1
    assert len(spoken) == 1
    assert spoken[0][1].get("follow_up") is False


def test_focus_guardian_hot_reload(tmp_path: Path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("focus_guardian:\n  enabled: false\n", encoding="utf-8")
    cfg = load_config(cfg_file)
    app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_file)
    app.hud = MagicMock()
    assert app.focus_guardian.enabled is False

    cfg_file.write_text(
        "focus_guardian:\n  enabled: true\n  distracting_sites: ['cricbuzz']\n  nudge_after_seconds: 45\n",
        encoding="utf-8",
    )
    assert app.reload_config() is True
    assert app.focus_guardian.enabled is True
    assert app.focus_guardian.distracting_sites == ("cricbuzz",)
    assert app.focus_guardian.nudge_after_seconds == 45.0


# ---------- Dashboard custom voiceprints_dir ----------


def test_dashboard_respects_custom_voiceprints_dir(tmp_path: Path):
    custom_dir = tmp_path / "custom_vps"
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        f"wake:\n  voiceprint_enabled: true\n  voiceprints_dir: {str(custom_dir)!r}\n",
        encoding="utf-8",
    )
    reg = VoiceprintRegistry(
        custom_dir,
        legacy_path=tmp_path / "legacy.npy",
        enabled=True,
        sherpa_model_path=__file__,
        extractor_factory=lambda _p: _FakeExtractor(),
    )
    reg.enroll("owner", [_clip(1)])

    paths = DashboardPaths(
        config_path=cfg_file,
        memory_dir=tmp_path / "memory",
        tasks_state_path=tmp_path / "tasks_state.json",
        mcp_config_path=tmp_path / "mcp.json",
        meetings_dir=tmp_path / "meetings",
        secrets_path=tmp_path / "secrets.env",
        voiceprint_path=tmp_path / "legacy.npy",
        routines_path=tmp_path / "routines.yaml",
        latency_path=tmp_path / "latency.jsonl",
        rag_db_path=tmp_path / "rag.db",
        telegram_chat_path=tmp_path / "tg.jsonl",
        automations_path=tmp_path / "auto.json",
        plugins_dir=tmp_path / "plugins",
    )
    server = DashboardServer(config_path=cfg_file, paths=paths, port=0)
    server.start()
    try:
        with urllib.request.urlopen(f"{server.url}/api/voiceprint", timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        assert data["enrolled"] is True
        assert data["path"] == str(custom_dir)
        assert [sp["name"] for sp in data["speakers"]] == ["owner"]

        req = urllib.request.Request(
            f"{server.url}/api/voiceprint/clear",
            data=b"{}",
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-Perla-CSRF": server.csrf_token,
            },
        )
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            cleared = json.loads(resp.read().decode("utf-8"))
        assert cleared["removed"] is True
        assert cleared["removed_speakers"] == ["owner"]
        assert reg.speakers() == []
    finally:
        server.stop()


# ---------- Voiceprint atomic adapt + concurrent delete safety ----------


def test_voiceprint_adapt_atomic_and_survives_concurrent_profile_delete(tmp_path: Path):
    reg = VoiceprintRegistry(
        tmp_path / "voiceprints",
        legacy_path=tmp_path / "vp.npy",
        enabled=True,
        threshold=0.5,
        sherpa_model_path=__file__,
        extractor_factory=lambda _p: _FakeExtractor(),
    )
    reg.enroll("p1", [_clip(1)])
    reg.enroll("p2", [_clip(2)])
    emb = reg.verify(_clip(3)).embedding
    assert emb is not None

    # Simulate another process deleting p2 right before adapt() updates _listing
    (tmp_path / "voiceprints" / "p2.npy").unlink()
    assert reg.adapt(emb, "p1", min_anchor_similarity=0.0) is True
    # No stray temp files left behind
    leftovers = list((tmp_path / "voiceprints").glob("*.tmp*"))
    assert leftovers == []


# ---------- Skeptic QA P1 & P2 regression contracts ----------


def test_claude_watcher_startup_race_preexisting_snapshot(tmp_path: Path):
    """P1 #1: Session created AFTER PTY spawn (before watcher init) must NOT be treated as preexisting."""
    proj = tmp_path / "proj"
    other_tab = proj / "other-tab.jsonl"
    _append_jsonl(other_tab, {"type": "assistant", "uuid": "x0", "message": {"role": "assistant", "content": "old"}})

    # Snapshot BEFORE PTY spawn
    preexisting = snapshot_claude_session_files(tmp_path)

    # Simulate Claude creating its own session + writing a reply while Whisper is still loading
    my_session = proj / "perla-claude-boot.jsonl"
    _append_jsonl(my_session, {"type": "assistant", "uuid": "m1", "message": {"role": "assistant", "content": "Boot reply!"}})

    watcher = ClaudeTranscriptWatcher(
        projects_dir=tmp_path,
        new_sessions_only=True,
        preexisting_files=preexisting,
    )
    # Other tab writes should still be ignored; our boot session is tailed from byte 0
    _append_jsonl(other_tab, {"type": "assistant", "uuid": "x1", "message": {"role": "assistant", "content": "other noise"}})
    assert watcher.poll() == ["Boot reply!"]


def test_claude_uses_continue_flag():
    cfg = load_config(None)
    cfg.gateway.backends["claude"]["extra_args"] = ["--continue"]
    assert _claude_uses_continue(cfg) is True
    cfg.gateway.backends["claude"]["extra_args"] = ["-c"]
    assert _claude_uses_continue(cfg) is True
    cfg.gateway.backends["claude"]["extra_args"] = ["--resume", "abc"]
    assert _claude_uses_continue(cfg) is False


def test_whisper_filter_segments_drops_punctuation_phantoms():
    """P1 #3: Production STT path (`filter_segments`) must drop punctuation-only phantoms."""
    for phantom in ("!", "...", "?", "—", ".,!"):
        assert filter_segments(phantom) == ""
    assert filter_segments("Hey Perla!") == "Hey Perla!"


def test_voiceprint_registry_mixed_engines_and_metadata_less_dsp(tmp_path: Path):
    """P1 #4: Mixed DSP + CAM++ profiles AND metadata-less DSP profiles must all verify cleanly."""
    # Speaker A enrolled via DSP (real sine wave) with NO sherpa model
    t = np.arange(16000, dtype=np.float32) / 16000.0
    dsp_sig = (0.25 * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.float32)

    dsp_only_reg = VoiceprintRegistry(
        tmp_path / "voiceprints",
        legacy_path=None,
        enabled=True,
        threshold=0.80,
        sherpa_model_path=None,
    )
    # Force pure DSP enrollment by patching model discovery on the helper
    dsp_only_reg._extractor._sherpa_checked = True
    dsp_only_reg._extractor._sherpa_extractor = None
    vp_dsp = OwnerVoiceprintVerifier(
        voiceprint_path=tmp_path / "voiceprints" / "dsp_user.npy",
        enabled=True,
        threshold=0.80,
    )
    vp_dsp._sherpa_checked = True
    vp_dsp._sherpa_extractor = None
    vp_dsp.enroll_from_samples([dsp_sig], sr=16000)
    # Remove `.json` metadata to simulate legacy metadata-less DSP profile
    vp_dsp.meta_path.unlink()

    # Now add a 16-dim fake sherpa speaker into the SAME registry
    mixed_reg = VoiceprintRegistry(
        tmp_path / "voiceprints",
        legacy_path=None,
        enabled=True,
        threshold=0.80,
        sherpa_model_path=__file__,
        extractor_factory=lambda _p: _FakeExtractor(dim=16),
    )
    mixed_reg.enroll("neural_user", [_clip(5)])

    # Both speakers must verify cleanly without engine_mismatch lockout!
    res_neural = mixed_reg.verify(_clip(5))
    assert res_neural.matched is True and res_neural.speaker == "neural_user"

    res_dsp = mixed_reg.verify(dsp_sig)
    assert res_dsp.matched is True and res_dsp.speaker == "dsp_user" and res_dsp.engine == "dsp_mfcc"


def test_focus_guardian_xcom_boundary_no_false_positives(tmp_path: Path):
    """P2 #5: 'x.com' must not match dropbox.com, linux.com, nginx.com, box.com, codex.com."""
    fg = FocusGuardian(enabled=True, stats_path=tmp_path / "focus.json")
    for work_url in (
        "https://www.dropbox.com/home",
        "https://box.com/files",
        "https://linux.com/docs",
        "https://nginx.com/resources",
        "https://codex.com/api",
        "https://vertex.com/dashboard",
    ):
        assert fg.match_distraction("Google Chrome", work_url) == "", work_url

    assert fg.match_distraction("Google Chrome", "Home / X - https://x.com/home") == "x.com"
    assert fg.match_distraction("Google Chrome", "https://www.x.com/explore") == "x.com"


def test_voiceprint_adapt_mid_call_delete_revokes_speaker(tmp_path: Path):
    """P2 #6: If p2 is deleted AFTER _refresh() inside adapt(), p2 must be evicted from memory."""
    reg = VoiceprintRegistry(
        tmp_path / "voiceprints",
        legacy_path=None,
        enabled=True,
        threshold=0.85,
        sherpa_model_path=__file__,
        extractor_factory=lambda _p: _FakeExtractor(),
    )
    reg.enroll("p1", [_clip(1)])
    reg.enroll("p2", [_clip(2)])
    emb = reg.verify(_clip(3)).embedding
    assert emb is not None

    # Delete p2.npy right during p1.adapt() (after reg._refresh(), before _listing stat loop)
    orig_adapt = reg._profiles["p1"].adapt

    def _adapt_with_concurrent_delete(*args, **kwargs):
        (tmp_path / "voiceprints" / "p2.npy").unlink()
        return orig_adapt(*args, **kwargs)

    reg._profiles["p1"].adapt = _adapt_with_concurrent_delete  # type: ignore[method-assign]
    assert reg.adapt(emb, "p1", min_anchor_similarity=0.0) is True
    # p2 MUST be revoked and no longer pass verify()
    assert reg.verify(_clip(2)).matched is False
    assert reg.speakers() == ["p1"]


def test_voiceprint_clear_legacy_owner_does_not_resurrect_on_restart(tmp_path: Path):
    """P2 #7: clear(name=legacy_name) must also clear legacy voiceprint.npy so it never resurrects."""
    legacy_path = tmp_path / "vp.npy"
    legacy = OwnerVoiceprintVerifier(
        voiceprint_path=legacy_path,
        enabled=True,
        sherpa_model_path=__file__,
        extractor_factory=lambda _p: _FakeExtractor(),
    )
    legacy.enroll_from_samples([_clip(1)])

    reg = VoiceprintRegistry(
        tmp_path / "voiceprints",
        legacy_path=legacy_path,
        legacy_name="owner",
        enabled=True,
        sherpa_model_path=__file__,
        extractor_factory=lambda _p: _FakeExtractor(),
    )
    assert reg.speakers() == ["owner"]
    assert reg.clear("owner") == ["owner"]
    assert not legacy_path.exists()

    # Fresh registry restart must stay empty (not resurrected from legacy)
    reg2 = VoiceprintRegistry(
        tmp_path / "voiceprints",
        legacy_path=legacy_path,
        legacy_name="owner",
        enabled=True,
        sherpa_model_path=__file__,
        extractor_factory=lambda _p: _FakeExtractor(),
    )
    assert reg2.speakers() == []


def test_reload_config_propagates_to_embedded_dashboard(tmp_path: Path):
    """P2 #10: PerlaLivePTY.reload_config() must update embedded self.dashboard.config."""
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("wake:\n  voiceprint_enabled: false\n", encoding="utf-8")
    cfg = load_config(cfg_file)
    app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_file)
    app.hud = MagicMock()
    dummy_dash = MagicMock()
    dummy_dash.config = cfg
    app.dashboard = dummy_dash

    cfg_file.write_text("wake:\n  voiceprint_enabled: true\n  voiceprint_threshold: 0.65\n", encoding="utf-8")
    assert app.reload_config() is True
    assert app.dashboard.config.wake.voiceprint_enabled is True
    assert app.dashboard.config.wake.voiceprint_threshold == 0.65


def test_config_normalization_resilient_to_malformed_yaml(tmp_path: Path):
    """P3: Bad owner name or string distracting_sites must normalize safely without crashing."""
    cfg_file = tmp_path / "bad.yaml"
    cfg_file.write_text(
        "wake:\n  voiceprint_owner_name: \"Raman's Mac!\"\n"
        "focus_guardian:\n  distracting_sites: 'youtube, reddit'\n  nudge_after_seconds: null\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.wake.voiceprint_owner_name == "owner"
    assert cfg.focus_guardian.distracting_sites == ["youtube", "reddit"]
    assert cfg.focus_guardian.nudge_after_seconds == 60

    unicode_cfg = tmp_path / "unicode.yaml"
    unicode_cfg.write_text('wake:\n  voiceprint_owner_name: "josé"\n', encoding="utf-8")
    assert load_config(unicode_cfg).wake.voiceprint_owner_name == "owner"

