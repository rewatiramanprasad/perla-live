"""Perla must follow whichever chat her own `claude` or `agy` process is on, even after a resume."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import threading
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from perla.config import load_config
from perla.gateway import agy_session
from perla.gateway import claude_watcher as cw
from perla.gateway.agy_session import agy_conversation_id_for_pid, agy_offset_since
from perla.gateway.claude_watcher import ClaudeTranscriptWatcher, claude_session_id_for_pid
from perla.live_pty import PerlaLivePTY
from perla.mentor.engine import MentorManager

TAG = '[MENTOR_EVAL: {"rating": 3, "missing": []}]'
ASK = "again, hard, good ya easy"


def _write(fp: Path, role: str, text: str, *, stop: str = "end_turn", ago: float = 0.0) -> None:
    fp.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromtimestamp(time.time() - ago, timezone.utc).isoformat()
    message: dict[str, Any] = {"role": role, "content": [{"type": "text", "text": text}]}
    if role == "assistant":
        message["stop_reason"] = stop
    record = {"type": role, "timestamp": stamp.replace("+00:00", "Z"), "message": message}
    record["uuid"] = f"{role}-{time.monotonic_ns()}"
    with open(fp, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


@pytest.fixture
def chats(tmp_path: Path) -> Path:
    return tmp_path / "projects" / "proj"


@pytest.fixture
def sessions(tmp_path: Path) -> Path:
    path = tmp_path / "sessions"
    path.mkdir()
    return path


def _set_chat(sessions: Path, session_id: str, pid: int = 0) -> Path:
    fp = sessions / f"{pid or os.getpid()}.json"
    fp.write_text(json.dumps({"pid": pid or os.getpid(), "sessionId": session_id}), encoding="utf-8")
    return fp


class TestSessionIdForPid:
    def test_reads_current_chat(self, sessions: Path):
        _set_chat(sessions, "chat-1", pid=42)
        assert claude_session_id_for_pid(42, sessions_dir=sessions) == "chat-1"

    def test_missing_or_half_written_file_is_none(self, sessions: Path):
        assert claude_session_id_for_pid(None, sessions_dir=sessions) is None
        assert claude_session_id_for_pid(42, sessions_dir=sessions) is None
        for bad in ('{"sessionId": "cha', "[]", '{"sessionId": 5}', '{"sessionId": " "}'):
            (sessions / "42.json").write_text(bad, encoding="utf-8")
            assert claude_session_id_for_pid(42, sessions_dir=sessions) is None

    def test_file_left_by_an_older_process_with_the_same_pid_is_ignored(self, sessions: Path):
        fp = _set_chat(sessions, "old-chat", pid=42)
        os.utime(fp, (1_700_000_000, 1_700_000_000))
        assert claude_session_id_for_pid(42, sessions_dir=sessions, not_before=time.time() - 5) is None


class TestWatcherFollowsLiveChat:
    @pytest.fixture
    def live(self) -> dict[str, Any]:
        return {"id": "fresh"}

    @pytest.fixture
    def watcher(self, chats: Path, live: dict[str, Any]) -> ClaudeTranscriptWatcher:
        _write(chats / "old.jsonl", "assistant", "old history", ago=3600)
        _write(chats / "other.jsonl", "assistant", "other history", ago=3600)
        return ClaudeTranscriptWatcher(
            projects_dir=chats.parent,
            new_sessions_only=True,
            live_session_id=lambda: live["id"],
            ignore_before=time.time() - 60,
        )

    def test_resume_speaks_new_replies_but_not_history_or_other_windows(self, chats, watcher, live):
        _write(chats / "fresh.jsonl", "assistant", "hello")
        assert watcher.poll() == ["hello"]
        # Used from another window after Perla launched, but before it was resumed here
        _write(chats / "old.jsonl", "assistant", "said in another window", ago=30)
        assert watcher.poll() == []

        live["id"] = "old"
        assert watcher.poll() == []
        _write(chats / "old.jsonl", "assistant", "new reply")
        _write(chats / "other.jsonl", "assistant", "other window")
        _write(chats / "fresh.jsonl", "assistant", "left behind")
        assert watcher.poll() == ["new reply"]

    def test_resumed_before_watcher_started_keeps_the_first_reply(self, chats, watcher, live):
        live["id"] = "old"
        _write(chats / "old.jsonl", "assistant", "first reply")
        assert watcher.poll() == ["first reply"]

    def test_clear_starts_a_new_chat_from_its_first_record(self, chats, watcher, live):
        _write(chats / "fresh.jsonl", "assistant", "hello")
        watcher.poll()
        live["id"] = "after-clear"
        _write(chats / "after-clear.jsonl", "user", "question")
        _write(chats / "after-clear.jsonl", "assistant", "answer")
        records = watcher.poll_records()
        assert [r[1]["type"] for r in records] == ["user", "assistant"]

    def test_unreadable_session_file_keeps_the_current_chat(self, chats, watcher, live):
        live["id"] = "old"
        watcher.poll()
        live["id"] = None
        _write(chats / "brand-new-in-other-window.jsonl", "assistant", "not mine")
        _write(chats / "old.jsonl", "assistant", "still mine")
        assert watcher.poll() == ["still mine"]


can_inspect_processes = pytest.mark.skipif(
    not Path("/proc/self/fd").is_dir() and shutil.which("lsof") is None,
    reason="needs /proc or lsof to see which chat agy has open",
)


def _agy_write(fp: Path, kind: str, text: str, *, ago: float = 0.0, **extra: Any) -> None:
    fp.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromtimestamp(time.time() - ago, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(fp, "a", encoding="utf-8") as f:
        f.write(json.dumps({"type": kind, "created_at": stamp, "content": text, **extra}) + "\n")


class _HeldChats:
    """Keeps one chat folder open in this process, the way a running `agy` does."""

    def __init__(self) -> None:
        self._fd: int | None = None

    def switch(self, folder: Path | None) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)
            self._fd = os.open(folder, os.O_RDONLY)


@pytest.fixture
def brain_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / ".gemini/antigravity-cli/brain"
    path.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    return path


@pytest.fixture
def held():
    chats = _HeldChats()
    yield chats
    chats.switch(None)


class TestAgyChatLookup:
    @can_inspect_processes
    def test_reports_the_chat_the_process_has_open(self, brain_dir, held):
        assert agy_conversation_id_for_pid(os.getpid()) is None
        held.switch(brain_dir / "chat-a")
        assert agy_conversation_id_for_pid(os.getpid()) == "chat-a"
        held.switch(brain_dir / "chat-b")
        assert agy_conversation_id_for_pid(os.getpid()) == "chat-b"

    @can_inspect_processes
    def test_a_second_open_chat_does_not_replace_the_current_one(self, brain_dir, held):
        held.switch(brain_dir / "mine")
        helper = _HeldChats()
        helper.switch(brain_dir / "helper-agent")
        _agy_write(agy_session.agy_transcript_path("helper-agent"), "PLANNER_RESPONSE", "x")
        try:
            assert agy_conversation_id_for_pid(os.getpid(), current="mine") == "mine"
            assert agy_conversation_id_for_pid(os.getpid()) == "helper-agent"
        finally:
            helper.switch(None)

    def test_no_process_is_none(self):
        assert agy_conversation_id_for_pid(None) is None
        assert agy_conversation_id_for_pid(2**30) is None

    def test_offset_skips_history_and_keeps_new_records(self, tmp_path: Path):
        fp = tmp_path / "transcript.jsonl"
        assert agy_offset_since(fp, 0.0) == 0
        _agy_write(fp, "PLANNER_RESPONSE", "old", ago=3600)
        history = fp.stat().st_size
        assert agy_offset_since(fp, time.time() - 60) == history
        _agy_write(fp, "USER_INPUT", "new")
        _agy_write(fp, "PLANNER_RESPONSE", "newer")
        assert agy_offset_since(fp, time.time() - 60) == history


class _ClaudeChat:
    def __init__(self, chats: Path, sessions: Path) -> None:
        self._chats, self._sessions = chats, sessions
        self.open("resumed")
        _write(self.fp, "assistant", "purani baat", ago=3600)

    def open(self, name: str) -> None:
        self.fp = self._chats / f"{name}.jsonl"
        _set_chat(self._sessions, name)

    def user(self, text: str) -> None:
        _write(self.fp, "user", text)

    def interim(self, text: str) -> None:
        _write(self.fp, "assistant", text, stop="tool_use")

    def reply(self, text: str, *, ago: float = 0.0) -> None:
        _write(self.fp, "assistant", text, ago=ago)


class _AgyChat:
    def __init__(self, held: _HeldChats) -> None:
        self._held = held
        self.open("resumed")
        self.reply("purani baat", ago=3600)

    def open(self, name: str) -> None:
        self.fp = agy_session.agy_transcript_path(name)
        self._held.switch(agy_session.agy_brain_dir() / name)

    def user(self, text: str) -> None:
        _agy_write(self.fp, "USER_INPUT", f"<USER_REQUEST>\n{text}\n</USER_REQUEST>")

    def interim(self, text: str) -> None:
        _agy_write(self.fp, "PLANNER_RESPONSE", text, tool_calls=[{"name": "view_file"}])

    def reply(self, text: str, *, ago: float = 0.0) -> None:
        _agy_write(self.fp, "PLANNER_RESPONSE", text, ago=ago)


@pytest.fixture(params=["claude", pytest.param("agy", marks=can_inspect_processes)])
def live_app(request, tmp_path, chats, sessions, brain_dir, held, monkeypatch):
    """Perla whose own CLI process has resumed an older chat, on each backend."""
    monkeypatch.setattr(cw, "DEFAULT_CLAUDE_PROJECTS_DIR", chats.parent)
    monkeypatch.setattr(cw, "DEFAULT_CLAUDE_SESSIONS_DIR", sessions)
    monkeypatch.setattr("perla.live_pty._AGY_CHAT_CHECK_SEC", 0.1)
    # Another window's chat is the most recently used one
    _agy_write(agy_session.agy_transcript_path("other"), "PLANNER_RESPONSE", "doosri window")
    started = time.time()
    chat = _ClaudeChat(chats, sessions) if request.param == "claude" else _AgyChat(held)

    cfg = load_config(None)
    cfg.gateway.active_backend = request.param
    cfg.gateway.backends[request.param]["extra_args"] = []
    app = PerlaLivePTY(cfg, tmp_path, backend=request.param)
    app.hud = MagicMock()
    app._master_fd = 1
    app._child_pid = os.getpid()
    # Taken before the chat was opened: on a busy Mac, building `app` alone can take over a second
    app._started_epoch = started - 1.0
    app._claude_preexisting_files = cw.snapshot_claude_session_files()
    app.mentor = MentorManager(db_path=tmp_path / "mentor.db")
    spoken: list[str] = []
    monkeypatch.setattr(app, "_enqueue_speech", lambda text, **_kw: spoken.append(str(text)))

    thread = threading.Thread(target=app._transcript_watcher, daemon=True)
    thread.start()
    yield app, chat, spoken
    app._stop_event.set()
    thread.join(timeout=2.0)
    app._cancel_hud_reset_timer()
    app.dictation.close()


def _wait(condition: Any, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.02)
    return bool(condition())


def _ratings(app: PerlaLivePTY) -> list[int]:
    with closing(sqlite3.connect(str(app.mentor.store.db_path))) as conn:
        return [r[0] for r in conn.execute("SELECT rating FROM review_logs ORDER BY id")]


class TestResumedChatEndToEnd:
    @pytest.fixture
    def drill(self, live_app):
        app, chat, spoken = live_app
        app.mentor.start_drill(limit=2)
        app.modes.set_mode("drill")
        return app, chat, spoken, f"{app.mentor.build_agent_drill_context()} mera jawab"

    def test_drill_answer_is_saved_once_and_next_card_is_spoken(self, drill):
        app, chat, spoken, prompt = drill
        chat.user(prompt)
        chat.interim("Ek minute, check karti hoon.")
        # Long feedback must not push the next question out of the spoken summary
        chat.reply(f"{'Yeh point bilkul sahi tha. ' * 25}{TAG}")
        assert _wait(lambda: any("Card 2 of 2" in s for s in spoken))
        assert _ratings(app) == [3]
        said = " ".join(spoken)
        assert ASK not in said and "MENTOR_EVAL" not in said and "purani baat" not in said

    def test_missing_grade_asks_only_after_the_final_text(self, drill):
        app, chat, spoken, prompt = drill
        chat.user(prompt)
        chat.interim("Check karti hoon.")
        assert _wait(lambda: spoken)
        assert ASK not in " ".join(spoken)
        chat.reply("Sahi jawab!")
        assert _wait(lambda: ASK in " ".join(spoken))
        assert _ratings(app) == []

    def test_reply_to_something_else_does_not_ask_for_a_rating(self, drill):
        app, chat, spoken, _prompt = drill
        chat.user("background task finished")
        chat.reply("Task poora ho gaya.")
        assert _wait(lambda: spoken)
        assert spoken == ["Task poora ho gaya."]
        assert _ratings(app) == []

    def test_late_reply_does_not_grade_the_next_card(self, drill):
        app, chat, spoken, prompt = drill
        app.mentor.skip_drill_card()
        chat.user(prompt)
        chat.reply(f"Sahi! {TAG}")
        assert _wait(lambda: spoken)
        assert _ratings(app) == []

    def test_switching_chat_midway_follows_the_new_one(self, live_app):
        app, chat, spoken = live_app
        chat.user("hello")
        chat.reply("Pehli chat ka jawab.")
        assert _wait(lambda: spoken == ["Pehli chat ka jawab."])
        chat.open("doosri-chat")
        chat.reply("bahut purani baat", ago=3600)
        chat.user("aur batao")
        chat.reply("Nayi chat ka jawab.")
        assert _wait(lambda: len(spoken) > 1)
        assert spoken == ["Pehli chat ka jawab.", "Nayi chat ka jawab."]

    @pytest.mark.parametrize("live_app", ["agy"], indirect=True)
    def test_study_worker_chat_is_not_mistaken_for_the_main_chat(self, live_app, held):
        app, _chat, spoken = live_app
        # `agy` was just started and has no chat yet; the study worker already speaks its own replies
        held.switch(None)
        app._transcript_path = None
        app._study_voice_session_id = "study-chat"
        _agy_write(agy_session.agy_transcript_path("study-chat"), "PLANNER_RESPONSE", "study jawab")
        assert app._resolve_agy_transcript_path() != agy_session.agy_transcript_path("study-chat")
        assert spoken == []

    def test_telegram_question_gets_its_answer_back(self, live_app, monkeypatch):
        app, chat, spoken = live_app

        def _inject(prompt: str) -> None:
            chat.user(prompt)
            chat.reply("Sab theek hai.")

        monkeypatch.setattr(app, "_inject_prompt", _inject)
        assert app.dispatch_remote_agy_query("status batao", timeout=3.0) == (True, "Sab theek hai.")
        assert spoken == []


@pytest.mark.parametrize("live_app", ["claude"], indirect=True)
def test_claude_answer_sent_while_busy_is_saved(live_app):
    app, chat, spoken = live_app
    app.mentor.start_drill(limit=2)
    app.modes.set_mode("drill")
    prompt = f"{app.mentor.build_agent_drill_context()} mera jawab"
    chat.user("ek aur kaam karo")
    queued = {"type": "queued_command", "commandMode": "prompt", "prompt": prompt}
    with open(chat.fp, "a", encoding="utf-8") as f:
        f.write(json.dumps({"type": "attachment", "attachment": queued}) + "\n")
    chat.reply(f"Sahi! {TAG}")
    assert _wait(lambda: spoken)
    assert _ratings(app) == [3]
