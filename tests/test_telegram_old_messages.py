"""Old Telegram messages wait until the user asks for them, instead of running when the Mac wakes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from perla.bridge import TelegramBridge
from perla.bridge import held_messages as hm
from perla.config import load_config
from perla.memory import PersonalMemoryManager
from perla.utils.notes_timers import NotesAndTimersManager

OWNER = 555001
NOW = 1_800_000_000


class _Clock:
    """Telegram's time, the laptop's wall clock, and a clock that keeps counting while the Mac sleeps."""

    def __init__(self) -> None:
        self.server: float | None = float(NOW)
        self.wall = float(NOW)
        self.awake_or_not = 1000.0

    def pass_time(self, seconds: float) -> None:
        self.wall += seconds
        self.awake_or_not += seconds
        if self.server is not None:
            self.server += seconds


class _API:
    def __init__(self, clock: _Clock) -> None:
        self.clock = clock
        self.batches: list[list[dict[str, Any]]] = []
        self.sent: list[str] = []
        self.offline = False
        self.answered: list[str] = []
        self.server_clock = hm.ServerClock(wall=lambda: clock.wall, steady=lambda: clock.awake_or_not)

    def get_updates(self, *, offset: int = 0, timeout: int = 25) -> list[dict[str, Any]]:
        if self.clock.server is not None:
            self.server_clock.note(hm.http_date(self.clock.server))
        return self.batches.pop(0) if self.batches else []

    def send_message(self, _chat: Any, text: str, **_kw: Any) -> dict[str, Any]:
        if self.offline:
            raise RuntimeError("offline")
        self.sent.append(text)
        return {"ok": True}

    def answer_callback_query(self, _cid: str, text: str = "", **_kw: Any) -> bool:
        self.answered.append(text)
        return True


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


@pytest.fixture
def make(tmp_path: Path, clock: _Clock):
    bridges: list[Any] = []

    def _make(**kwargs: Any) -> Any:
        asked: list[str] = []

        def _responder(prompt: str, _timeout: float = 90.0) -> tuple[bool, str]:
            asked.append(prompt)
            return (True, f"Jawab: {prompt}")

        kwargs.setdefault("allowed_chat_id", str(OWNER))
        bridge: Any = TelegramBridge(
            bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            memory=PersonalMemoryManager(memory_dir=tmp_path / "mem"),
            notes_timers=NotesAndTimersManager(notes_path=tmp_path / "n.md", state_path=tmp_path / "t.json"),
            agy_responder=_responder,
            chat_log_path=tmp_path / "chat.jsonl",
            api_client=_API(clock),  # type: ignore[arg-type]
            **kwargs,
        )
        bridge.asked = asked
        bridge.travel_mode.run = lambda _argv: (0, "")  # never the real `pmset`
        bridges.append(bridge)
        return bridge

    yield _make
    for bridge in bridges:
        bridge.stop()
        bridge.notes_timers.shutdown()


def _msg(text: str, *, ago: float = 0.0, mid: int = 1, **over: Any) -> dict[str, Any]:
    message = {
        "message_id": mid,
        "date": int(NOW - ago),
        "from": {"id": OWNER, "is_bot": False},
        "chat": {"id": OWNER, "type": "private"},
        "text": text,
    }
    message.update(over)
    return {"update_id": 100 + mid, "message": message}


def _poll(bridge: Any, *updates: dict[str, Any]) -> list[str]:
    before = len(bridge.api.sent)
    bridge.api.batches = [list(updates)]
    bridge.poll_once()
    return bridge.api.sent[before:]


class TestOldMessages:
    def test_fresh_message_runs(self, make):
        bridge = make()
        assert _poll(bridge, _msg("tests chalao", ago=590)) == ["Jawab: tests chalao"]

    def test_old_message_is_held_and_named(self, make):
        bridge = make()
        sent = _poll(bridge, _msg("deploy karo", ago=2 * 3600 + 300, mid=41))
        assert bridge.asked == []
        assert sent == [
            "⏸ Ye message purana tha, isliye maine chalaya nahi:\n"
            "• 41: “deploy karo” (2h 5m pehle)\n\n"
            "Chalana hai toh 'purana chalao 41' bhejo. Nahi toh kuch mat karo."
        ]

    def test_held_message_runs_once_when_asked(self, make):
        bridge = make()
        _poll(bridge, _msg("deploy karo", ago=7200, mid=41))
        assert _poll(bridge, _msg("purana chalao 41", mid=42)) == ["Jawab: deploy karo"]
        assert "41 ab ruka hua nahi hai" in _poll(bridge, _msg("purana chalao 41", mid=43))[0]
        assert bridge.asked == ["deploy karo"]

    def test_number_can_be_left_out_only_when_one_message_waits(self, make):
        bridge = make()
        _poll(bridge, _msg("pehla kaam", ago=7200, mid=41), _msg("doosra kaam", ago=7100, mid=42))
        listed = _poll(bridge, _msg("purana chalao", mid=43))[0]
        assert "41: “pehla kaam”" in listed and "42: “doosra kaam”" in listed and bridge.asked == []
        _poll(bridge, _msg("purana chalao 42", mid=44))
        assert _poll(bridge, _msg("Purana chalao.", mid=45)) == ["Jawab: pehla kaam"]
        assert "Koi purana message ruka hua nahi hai" in _poll(bridge, _msg("purana chalao", mid=46))[0]

    def test_many_old_messages_give_one_summary(self, make):
        bridge = make()
        old = [_msg(f"kaam {i}", ago=9000 - i, mid=i) for i in range(1, 31)]
        sent = _poll(bridge, *old)
        assert len(sent) == 1 and bridge.asked == []
        assert sent[0].startswith("⏸ 30 purane messages maine chalaye nahi:")
        assert "“kaam 30”" in sent[0] and "• aur 20 messages" in sent[0] and "“kaam 5”" not in sent[0]
        assert "Jawab: kaam 5" in _poll(bridge, _msg("purana chalao 5", mid=90))

    def test_more_old_messages_than_one_fetch_still_give_one_summary(self, make):
        bridge = make()
        old = [_msg(f"kaam {i}", ago=9000, mid=i) for i in range(1, 151)]
        assert _poll(bridge, *old[:100]) == []
        sent = _poll(bridge, *old[100:])
        assert len(sent) == 1 and sent[0].startswith("⏸ 150 purane messages")

    def test_fresh_message_in_the_same_batch_still_runs(self, make):
        bridge = make()
        sent = _poll(bridge, _msg("purana kaam", ago=7200, mid=1), _msg("naya kaam", mid=2))
        assert bridge.asked == ["naya kaam"] and len(sent) == 2

    @pytest.mark.parametrize("text", ["/help", "jobs", "/travel", "/sessions"])
    def test_harmless_status_commands_still_run(self, make, text):
        sent = _poll(make(), _msg(text, ago=7200))
        assert len(sent) == 1 and "⏸" not in sent[0]

    @pytest.mark.parametrize("text", ["/travel on", "cancel job 1", "/screen", "confirm", "todo add karo doodh"])
    def test_anything_that_changes_or_shows_something_waits(self, make, text):
        assert _poll(make(), _msg(text, ago=7200))[0].startswith("⏸")

    def test_voice_photo_and_file_messages_wait_too(self, make):
        for extra, name in (
            ({"voice": {"file_id": "v"}}, "Voice note"),
            ({"photo": [{"file_id": "p"}], "caption": "ye dekho"}, "Photo: ye dekho"),
            ({"document": {"file_id": "d", "file_name": "bill.pdf"}}, "File: bill.pdf"),
        ):
            update = _msg("", ago=7200, **extra)
            update["message"].pop("text")
            assert f"“{name}”" in _poll(make(), update)[0]

    def test_secrets_are_not_repeated_in_the_summary(self, make):
        key = "gsk_" + "a1B2" * 10
        assert key not in _poll(make(), _msg(f"key set karo {key}", ago=7200))[0]

    def test_summary_is_sent_again_only_until_it_goes_through(self, make):
        bridge = make()
        bridge.api.offline = True
        assert _poll(bridge, _msg("deploy karo", ago=7200)) == []
        bridge.api.offline = False
        assert len(_poll(bridge)) == 1
        assert _poll(bridge) == []

    def test_restart_forgets_held_messages_but_never_runs_the_wrong_one(self, make):
        _poll(make(), _msg("deploy karo", ago=7200, mid=41))
        restarted = make()
        _poll(restarted, _msg("sab band karo", ago=7200, mid=57))
        reply = _poll(restarted, _msg("purana chalao 41", mid=58))
        assert reply == [
            "Message 41 ab ruka hua nahi hai (ya toh chal chuka, ya Perla restart hui). "
            "Chalana hai toh use dobara bhejo."
        ]
        assert restarted.asked == []

    def test_held_command_still_passes_the_safety_check(self, make):
        bridge = make()
        _poll(bridge, _msg("sudo rm -rf /tmp/x", ago=7200, mid=41))
        assert "Remote SafetyGate blocked" in _poll(bridge, _msg("purana chalao 41", mid=42))[0]
        assert bridge.asked == []

    def test_limit_is_configurable(self, make):
        assert _poll(make(max_message_age_minutes=60), _msg("kaam", ago=1800)) == ["Jawab: kaam"]
        assert _poll(make(max_message_age_minutes=5), _msg("kaam", ago=400))[0].startswith("⏸")


class TestClocks:
    @pytest.mark.parametrize("drift", [-6 * 3600, 6 * 3600])
    def test_wrong_laptop_clock_changes_nothing(self, make, clock, drift):
        clock.wall += drift
        assert _poll(make(), _msg("naya", ago=5)) == ["Jawab: naya"]
        assert _poll(make(), _msg("purana", ago=7200))[0].startswith("⏸")

    def test_without_telegrams_time_the_laptop_clock_is_used(self, make, clock):
        clock.server = None
        assert _poll(make(), _msg("naya", ago=5)) == ["Jawab: naya"]
        assert _poll(make(), _msg("purana", ago=7200))[0].startswith("⏸")

    def test_message_fetched_before_the_mac_slept_is_old_after_it_wakes(self, make, clock):
        bridge = make()

        def _sleep_while_answering(_prompt: str, _timeout: float = 90.0) -> tuple[bool, str]:
            clock.pass_time(3 * 3600)
            return (True, "ok")

        bridge.agy_responder = _sleep_while_answering
        sent = _poll(bridge, _msg("pehla", mid=1), _msg("doosra", mid=2))
        assert sent[0] == "ok" and "“doosra”" in sent[1]

    def test_unreadable_date_waits(self, make):
        assert _poll(make(), _msg("kaam", date="kal"))[0].startswith("⏸")


class TestOldButtons:
    def _press(self, bridge: Any, data: str) -> dict[str, Any]:
        message = {"message_id": 9, "date": NOW, "chat": {"id": OWNER, "type": "private"}, "text": "card"}
        return {
            "update_id": 500,
            "callback_query": {"id": "c", "from": {"id": OWNER}, "message": message, "data": data},
        }

    def test_button_pressed_while_the_mac_slept_does_nothing(self, make, clock):
        bridge = make()
        done: list[Any] = []
        bridge.register_callback_handler("do_it", lambda payload, _cb=None: done.append(payload) or "ok")
        data = bridge.approval_broker.register_action("do_it", {})
        _poll(bridge)
        clock.pass_time(3600)
        assert "dobara dabao" in _poll(bridge, self._press(bridge, data))[0] and done == []
        _poll(bridge, self._press(bridge, data))
        assert done == [{}]


def test_config_default_and_limits():
    cfg = load_config(None).bridge.telegram
    assert cfg.max_message_age_minutes == 10
    for raw, expected in ((None, 10), ("x", 10), (0, 1), (99999, 1440), (30, 30)):
        assert type(cfg)(max_message_age_minutes=raw).max_message_age_minutes == expected


def test_real_client_reads_telegrams_clock(monkeypatch):
    import io
    import urllib.request

    from perla.bridge.telegram import TelegramHTTPClient

    class _Resp(io.BytesIO):
        headers = {"Date": hm.http_date(NOW)}

    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_k: _Resp(b'{"ok": true, "result": []}'))
    client = TelegramHTTPClient("123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890")
    client.get_updates()
    assert abs(client.server_clock.now() - NOW) < 5
