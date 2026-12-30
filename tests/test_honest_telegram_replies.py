"""Telegram answers: the right question, the final text, a label on backup answers, and late answers once."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import pytest

from perla.bridge import TelegramBridge
from perla.bridge import honest_replies as hr
from perla.gateway.remote_turns import RemoteTurns, TurnFollower
from perla.memory import PersonalMemoryManager
from perla.utils.notes_timers import NotesAndTimersManager
from tests.test_resumed_chat import (  # noqa: F401  (fixtures: both backends on a fake transcript)
    _agy_write,
    _wait,
    brain_dir,
    chats,
    held,
    live_app,
    sessions,
)

OWNER = 555001


class _Inbox:
    """Collects late answers, which arrive on their own thread."""

    def __init__(self) -> None:
        self.got: list[str] = []

    def __call__(self, text: str) -> None:
        self.got.append(text)


def _ask(turns: RemoteTurns, text: str, late: Optional[Callable[[str], None]] = None):
    return turns.ask(text, on_late=late)


class TestMatchingAnswersToQuestions:
    @pytest.fixture
    def turns(self) -> RemoteTurns:
        return RemoteTurns()

    def test_two_questions_in_flight_each_get_their_own_answer(self, turns):
        first, second = _ask(turns, "repo ka status"), _ask(turns, "mausam batao")
        chat = TurnFollower(turns)
        chat.start("[Telegram] mausam batao")
        chat.add("Dhoop hai.", final=True)
        chat.start("[Telegram] repo ka status")
        chat.add("Repo clean hai.", final=True)
        assert (first.reply, second.reply) == ("Repo clean hai.", "Dhoop hai.")

    def test_a_short_question_is_not_confused_with_a_longer_one(self, turns):
        short, long = _ask(turns, "status"), _ask(turns, "status batao")
        chat = TurnFollower(turns)
        chat.start("[Perla Assistant: Act as Perla.] [Telegram] status batao")
        chat.add("Lamba wala.", final=True)
        assert (short.reply, long.reply) == ("", "Lamba wala.")

    def test_agy_wrapping_around_the_question_is_ignored(self, turns):
        question = _ask(turns, "status")
        chat = TurnFollower(turns)
        chat.start("<USER_REQUEST>\n[Telegram] status\n</USER_REQUEST>\n<META>\nstatus batao\n</META>")
        chat.add("Theek hai.", final=True)
        assert question.reply == "Theek hai."

    def test_a_telegram_turn_nobody_asked_here_answers_nothing(self, turns):
        question = _ask(turns, "mausam batao")
        chat = TurnFollower(turns)
        chat.start("[Telegram] koi purana sawaal")
        assert chat.add("Purana jawab.", final=True) is True, "still never spoken on the laptop"
        assert question.reply == ""

    def test_same_question_twice_gets_two_answers(self, turns):
        inbox = _Inbox()
        first = _ask(turns, "status", inbox)
        turns.stop_waiting(first)
        second = _ask(turns, "status")
        chat = TurnFollower(turns)
        for text in ("Ek.", "Do."):
            chat.start("[Telegram] status")
            chat.add(text, final=True)
        assert second.reply == "Ek."
        assert _wait(lambda: inbox.got == ["Do."])

    def test_late_answer_is_handed_over_exactly_once(self, turns):
        inbox = _Inbox()
        question = _ask(turns, "lamba kaam", inbox)
        assert turns.stop_waiting(question) == ""
        chat = TurnFollower(turns)
        chat.start("[Telegram] lamba kaam")
        chat.add("Ho gaya.", final=True)
        chat.add("Ho gaya.", final=True)
        chat.start("[Telegram] lamba kaam")
        chat.add("Phir se.", final=True)
        assert _wait(lambda: inbox.got)
        time.sleep(0.05)
        assert inbox.got == ["Ho gaya."]

    def test_answer_that_lands_with_the_time_limit_is_not_lost(self, turns):
        inbox = _Inbox()
        question = _ask(turns, "status", inbox)
        chat = TurnFollower(turns)
        chat.start("[Telegram] status")
        chat.add("Bas time pe.", final=True)
        assert turns.stop_waiting(question) == "Bas time pe."
        time.sleep(0.05)
        assert inbox.got == []

    def test_dropped_question_swallows_its_answer(self, turns):
        inbox = _Inbox()
        question = _ask(turns, "galti se bheja", inbox)
        turns.stop_waiting(question, keep=False)
        other = _ask(turns, "doosra")
        chat = TurnFollower(turns)
        chat.start("[Telegram] galti se bheja")
        chat.add("Jawab.", final=True)
        time.sleep(0.05)
        assert inbox.got == [] and other.reply == ""

    def test_questions_merged_into_one_turn_give_one_message_that_says_so(self, turns):
        inbox = _Inbox()
        old = _ask(turns, "pehla sawaal", inbox)
        turns.stop_waiting(old)
        new = _ask(turns, "doosra sawaal")
        chat = TurnFollower(turns)
        chat.start("[Telegram] pehla sawaal\n[Telegram] doosra sawaal")
        chat.add("Dono ka jawab.", final=True)
        assert new.reply.startswith("Dono ka jawab.") and "“pehla sawaal”" in new.reply
        time.sleep(0.05)
        assert inbox.got == []

    def test_turn_cut_off_midway_is_marked_as_incomplete(self, turns):
        question = _ask(turns, "tests chalao")
        chat = TurnFollower(turns)
        chat.start("[Telegram] tests chalao")
        chat.add("Tests chala rahi hoon.", final=False)
        assert question.reply == ""
        chat.start("ruko, kuch aur karo")
        assert question.reply.startswith("Tests chala rahi hoon.") and "poora jawab nahi hai" in question.reply

    def test_turn_that_ends_without_any_text_stops_the_wait(self, turns):
        question = _ask(turns, "tests chalao")
        chat = TurnFollower(turns)
        chat.start("[Telegram] tests chalao")
        chat.start("kuch aur")
        assert question.event.is_set() and question.reply == ""


class TestLiveTranscripts:
    """The same rules on real transcript records, for `claude` and `agy`."""

    def _dispatch(self, app: Any, text: str, **kwargs: Any) -> tuple[threading.Thread, list[tuple[bool, str]]]:
        box: list[tuple[bool, str]] = []
        thread = threading.Thread(
            target=lambda: box.append(app.dispatch_remote_agy_query(text, **kwargs)), daemon=True
        )
        thread.start()
        return thread, box

    def test_progress_line_is_not_sent_as_the_answer(self, live_app, monkeypatch):  # noqa: F811
        app, chat, spoken = live_app

        def _inject(prompt: str) -> None:
            chat.user(prompt)
            chat.interim("Ek minute, dekh rahi hoon.")
            threading.Timer(0.7, lambda: chat.reply("Teen tests fail hain.")).start()

        monkeypatch.setattr(app, "_inject_prompt", _inject)
        assert app.dispatch_remote_agy_query("tests ka haal", timeout=5.0) == (True, "Teen tests fail hain.")
        assert spoken == []

    def test_late_answer_goes_to_its_own_question(self, live_app, monkeypatch):  # noqa: F811
        app, chat, spoken = live_app
        monkeypatch.setattr(app, "_inject_prompt", lambda prompt: None)
        inbox = _Inbox()
        ok, reason = app.dispatch_remote_agy_query("lamba kaam", timeout=0.3, on_late=inbox)
        assert (ok, reason) == (False, hr.TIMED_OUT)

        thread, box = self._dispatch(app, "chhota sawaal", timeout=5.0)
        assert _wait(lambda: app._remote_reply_active)
        chat.user("[Telegram] lamba kaam")
        chat.reply("Lamba kaam ho gaya.")
        assert _wait(lambda: inbox.got == ["Lamba kaam ho gaya."])
        assert box == [], "the late answer must not be taken for the new question"
        chat.user("[Telegram] chhota sawaal")
        chat.reply("Chhota jawab.")
        thread.join(timeout=5.0)
        assert box == [(True, "Chhota jawab.")]
        time.sleep(0.4)
        assert len(inbox.got) == 1 and spoken == []

    def test_second_question_that_was_never_typed_says_busy(self, live_app, monkeypatch):  # noqa: F811
        app, _chat, _spoken = live_app
        typed: list[str] = []
        monkeypatch.setattr(app, "_inject_prompt", typed.append)
        with app._remote_agy_lock:
            assert app.dispatch_remote_agy_query("doosra", timeout=0.2) == (False, hr.BUSY)
        assert typed == []

    def test_error_text_from_the_cli_is_passed_on_not_hidden(self, live_app, monkeypatch):  # noqa: F811
        app, chat, _spoken = live_app

        def _inject(prompt: str) -> None:
            chat.user(prompt)
            chat.reply("Error: quota exceeded")

        monkeypatch.setattr(app, "_inject_prompt", _inject)
        assert app.dispatch_remote_agy_query("status", timeout=3.0) == (False, "Error: quota exceeded")

    @pytest.mark.parametrize("live_app", ["agy"], indirect=True)
    def test_reply_to_an_older_turn_of_a_resumed_agy_chat_is_not_the_answer(
        self, live_app, monkeypatch  # noqa: F811
    ):
        app, chat, _spoken = live_app
        chat.open("aur-purani")
        _agy_write(chat.fp, "USER_INPUT", "laptop pe likha sawaal", ago=3600)
        time.sleep(0.6)  # let the reader move to this chat
        monkeypatch.setattr(app, "_inject_prompt", lambda prompt: chat.reply("Laptop wale sawaal ka jawab."))
        assert app.dispatch_remote_agy_query("phone ka sawaal", timeout=0.8) == (False, hr.TIMED_OUT)

    @pytest.mark.parametrize("live_app", ["claude"], indirect=True)
    def test_claude_thinking_record_does_not_end_the_turn_early(self, live_app, monkeypatch):  # noqa: F811
        app, chat, _spoken = live_app

        def _inject(prompt: str) -> None:
            chat.user(prompt)
            chat.interim("Dekh rahi hoon.")
            thinking = {"role": "assistant", "id": "m9", "stop_reason": "end_turn"}
            thinking["content"] = [{"type": "thinking", "thinking": "..."}]  # type: ignore[assignment]
            with open(chat.fp, "a", encoding="utf-8") as f:
                f.write(json.dumps({"type": "assistant", "uuid": "t9", "message": thinking}) + "\n")
            threading.Timer(0.6, lambda: chat.reply("Asli jawab.")).start()

        monkeypatch.setattr(app, "_inject_prompt", _inject)
        assert app.dispatch_remote_agy_query("batao", timeout=5.0) == (True, "Asli jawab.")

    @pytest.mark.parametrize("live_app", ["claude"], indirect=True)
    def test_question_typed_while_claude_was_busy_is_answered_and_still_spoken(
        self, live_app, monkeypatch  # noqa: F811
    ):
        app, chat, spoken = live_app
        chat.user("laptop ka kaam")

        def _inject(prompt: str) -> None:
            queued = {"type": "queued_command", "commandMode": "prompt", "prompt": prompt}
            with open(chat.fp, "a", encoding="utf-8") as f:
                f.write(json.dumps({"type": "attachment", "attachment": queued}) + "\n")
            chat.reply("Dono ho gaye.")

        monkeypatch.setattr(app, "_inject_prompt", _inject)
        assert app.dispatch_remote_agy_query("phone ka sawaal", timeout=3.0) == (True, "Dono ho gaye.")
        assert _wait(lambda: spoken == ["Dono ho gaye."])


class _API:
    def __init__(self) -> None:
        self.sent: list[str] = []

    def send_message(self, _chat_id: Any, text: str, **_kw: Any) -> dict[str, Any]:
        self.sent.append(text)
        return {"ok": True}


class _Brain:
    def __init__(self, text: str = "Backup bola.", error: str = "", during: Optional[Callable[[], None]] = None):
        self.text, self.error, self.during = text, error, during

    def respond(self, _text: str, **_kw: Any) -> Any:
        if self.during:
            self.during()
        return SimpleNamespace(text=self.text, error=self.error)


@pytest.fixture
def make_bridge(tmp_path: Path):
    bridges: list[TelegramBridge] = []

    def _make(responder: Any, brain: Any = None, name: str = "claude", **kwargs: Any) -> TelegramBridge:
        bridge = TelegramBridge(
            bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            allowed_chat_id=str(OWNER),
            memory=PersonalMemoryManager(memory_dir=tmp_path / "mem"),
            notes_timers=NotesAndTimersManager(notes_path=tmp_path / "n.md", state_path=tmp_path / "t.json"),
            brain=brain,
            agy_responder=responder,
            chat_log_path=tmp_path / "chat.jsonl",
            api_client=_API(),  # type: ignore[arg-type]
            **kwargs,
        )
        bridge.main_chat_name = lambda: name
        bridges.append(bridge)
        return bridge

    yield _make
    for bridge in bridges:
        bridge.stop()
        bridge.notes_timers.shutdown()


def _msg(text: str) -> dict[str, Any]:
    chat = {"id": OWNER, "type": "private"}
    return {"update_id": 1, "message": {"message_id": 1, "from": {"id": OWNER}, "chat": chat, "text": text}}


class TestBackupLabel:
    def _answer(self, make_bridge: Any, result: tuple[bool, str], **kwargs: Any) -> str:
        bridge = make_bridge(lambda _p, _t=90.0: result, _Brain(), **kwargs)
        return bridge.handle_update(_msg("asyncio samjhao"))

    @pytest.mark.parametrize("name,shown", [("claude", "Claude"), ("agy", "agy")])
    def test_timeout(self, make_bridge, name, shown):
        reply = self._answer(make_bridge, (False, hr.TIMED_OUT), name=name)
        assert reply == (
            f"⚠️ Backup ka jawab ({shown} ka nahi): {shown} ne 90 second mein jawab nahi diya.\n\nBackup bola."
        )

    @pytest.mark.parametrize(
        "reason,expected",
        [
            ("agy PTY not active", "Claude abhi chal nahi raha."),
            ("agy transcript path not configured", "Claude mein abhi koi chat shuru nahi hui."),
            (hr.NO_ANSWER, "Claude ne bina jawab diye kaam khatam kar diya."),
            (hr.BUSY, "Claude pichhle kaam mein busy hai, isliye ye message us tak pahuncha hi nahi."),
            ("something odd", "Claude se jawab nahi mila."),
            ("", "Claude se jawab nahi mila."),
            ("Error: quota exceeded", "Claude ne ye error diya: “Error: quota exceeded”."),
        ],
    )
    def test_each_reason_is_said_plainly(self, make_bridge, reason, expected):
        assert self._answer(make_bridge, (False, reason)) == (
            f"⚠️ Backup ka jawab (Claude ka nahi): {expected}\n\nBackup bola."
        )

    def test_error_text_returned_as_a_success_is_labelled_too(self, make_bridge):
        reply = self._answer(make_bridge, (True, "429 Too Many Requests: quota exceeded"))
        assert reply.startswith("⚠️ Backup ka jawab (Claude ka nahi): Claude ne ye error diya:")

    def test_real_answer_has_no_label(self, make_bridge):
        assert self._answer(make_bridge, (True, "Asli jawab.")) == "Asli jawab."

    def test_no_label_when_the_user_turned_the_main_chat_off(self, make_bridge):
        assert self._answer(make_bridge, (True, "x"), route_to_agy=False) == "Backup bola."

    def test_failure_is_told_even_when_the_backup_fails_or_is_missing(self, make_bridge):
        broken = make_bridge(lambda _p, _t=90.0: (False, hr.TIMED_OUT), _Brain(text="", error="no key"))
        assert broken.handle_update(_msg("asyncio samjhao")) == (
            "⚠️ Claude ne 90 second mein jawab nahi diya. Backup model bhi jawab nahi de paya: no key"
        )
        def _crash() -> None:
            raise RuntimeError("backup crashed")

        crashed = make_bridge(lambda _p, _t=90.0: (False, hr.TIMED_OUT), _Brain(during=_crash))
        assert crashed.handle_update(_msg("asyncio samjhao")).endswith("nahi de paya: backup crashed")
        missing = make_bridge(lambda _p, _t=90.0: (False, "agy PTY not active"), None)
        assert missing.handle_update(_msg("asyncio samjhao")) == (
            "⚠️ Claude abhi chal nahi raha. Backup model bhi jawab nahi de paya."
        )

    def test_perla_running_without_a_main_chat_says_so(self, make_bridge):
        bridge = make_bridge(None, _Brain(), name="agy")
        bridge.main_chat_expected = True
        assert bridge.handle_update(_msg("asyncio samjhao")) == (
            "⚠️ Backup ka jawab (agy ka nahi): agy abhi chal nahi raha.\n\nBackup bola."
        )

    def test_document_answers_say_the_main_chat_never_saw_them(self, make_bridge, monkeypatch):
        bridge = make_bridge(lambda _p, _t=90.0: (True, "never"), _Brain())
        api = bridge.api
        api.get_file = lambda _fid: {"file_path": "docs/a.txt"}
        api.download_file = lambda _rp, dest, max_bytes=0: dest.write_bytes(b"hello report")
        update = _msg("")
        update["message"].pop("text")
        update["message"]["document"] = {"file_id": "f1", "file_name": "a.txt"}
        assert bridge.handle_update(update) == (
            "ℹ️ Backup ka jawab (Claude ka nahi): safety ke liye documents Claude ko nahi diye jaate.\n\nBackup bola."
        )


class TestLateAnswer:
    def _bridge(self, make_bridge: Any, brain: Any) -> tuple[TelegramBridge, list[Callable[[str], None]]]:
        late: list[Callable[[str], None]] = []

        def _responder(_prompt: str, _timeout: float = 90.0, on_late: Any = None) -> tuple[bool, str]:
            late.append(on_late)
            return (False, hr.TIMED_OUT)

        return make_bridge(_responder, brain), late

    def test_backup_first_then_the_real_answer_once(self, make_bridge):
        bridge, late = self._bridge(make_bridge, _Brain())
        reply = bridge.handle_update(_msg("poora audit karo"))
        assert reply == (
            "⚠️ Backup ka jawab (Claude ka nahi): Claude ne 90 second mein jawab nahi diya, "
            "woh abhi bhi kaam kar raha hai. Uska jawab aaya toh alag se bhej dungi.\n\nBackup bola."
        )
        late[0]("Audit poora.")
        late[0]("Audit poora.")
        assert bridge.api.sent == [
            reply,
            "📩 Late jawab (Claude ka), is sawaal ka: “poora audit karo”\n\nAudit poora.",
        ]

    def test_real_answer_that_beats_the_backup_replaces_it(self, make_bridge):
        late: list[Any] = []
        bridge, late_box = self._bridge(make_bridge, _Brain(during=lambda: late[0]("Asli aa gaya.")))
        late = late_box
        assert bridge.handle_update(_msg("poora audit karo")) == "Asli aa gaya."
        assert bridge.api.sent == ["Asli aa gaya."]

    def test_long_question_is_shortened_in_the_label(self, make_bridge):
        bridge, late = self._bridge(make_bridge, _Brain())
        bridge.handle_update(_msg("audit " * 80))
        late[0]("Ho gaya.")
        head = bridge.api.sent[-1].split("\n\n")[0]
        assert head.endswith("…”") and len(head) < 200

    def test_cancelled_question_sends_nothing_later(self, make_bridge):
        cancel = threading.Event()
        bridge, late = self._bridge(make_bridge, _Brain(during=cancel.set))
        assert bridge._answer_prompt_with_llm("kaam", cancel_event=cancel) == ("Job cancelled.", "cancelled")
        late[0]("Ho gaya.")
        assert bridge.api.sent == []

    def test_unsent_late_answer_is_retried_only_if_it_never_left_the_laptop(self, make_bridge, monkeypatch):
        import socket
        import urllib.error

        monkeypatch.setattr(hr, "RETRY_DELAYS", (0.0, 0.0))
        for cause, tries in ((urllib.error.URLError(socket.gaierror(8, "no dns")), 3), (TimeoutError("read"), 1)):
            bridge, late = self._bridge(make_bridge, _Brain())
            bridge.handle_update(_msg("poora audit karo"))
            calls: list[str] = []

            def _down(_chat: Any, text: str, _cause: Exception = cause, _calls: list[str] = calls, **_k: Any) -> Any:
                _calls.append(text)
                raise RuntimeError("send failed") from _cause

            bridge.api.send_message = _down
            late[0]("Ho gaya.")
            assert len(calls) == tries


def test_terminal_button_asks_the_main_chat_only_once(make_bridge):
    from perla.proactive.event_triggers import register_terminal_callbacks

    asked: list[str] = []

    def _responder(prompt: str, _timeout: float = 90.0) -> tuple[bool, str]:
        asked.append(prompt)
        return (False, hr.TIMED_OUT)

    bridge = make_bridge(_responder, _Brain())
    register_terminal_callbacks(bridge, brain=None, agy_responder=_responder)
    result = bridge._callback_handlers["send_terminal_to_agy"]({"cmd": "pytest", "exit_code": 1})
    assert len(asked) == 1
    assert result["text"].startswith("⚠️ Backup ka jawab (Claude ka nahi):")
