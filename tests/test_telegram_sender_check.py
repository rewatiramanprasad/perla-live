"""Only the owner, writing in their own private chat with the bot, is ever obeyed."""

from __future__ import annotations

import pytest

from tests.test_telegram_old_messages import OWNER, _msg, _poll, clock, make  # noqa: F401  (fixtures)


class TestOnlyTheOwner:
    def test_owner_in_a_private_chat_is_obeyed(self, make):  # noqa: F811
        assert make().handle_update(_msg("hello")) == "Jawab: hello"

    @pytest.mark.parametrize(
        "over",
        [
            {"from": {"id": 999}},
            {"from": {"id": None}},
            {"from": "owner"},
            {"chat": {"id": 999, "type": "private"}},
            {"chat": {"id": OWNER, "type": "group"}},
            {"sender_chat": {"id": -100123, "type": "channel"}},
        ],
    )
    def test_anyone_else_is_ignored(self, make, over):  # noqa: F811
        bridge = make()
        assert bridge.handle_update(_msg("hello", **over)) is None
        assert bridge.asked == [] and bridge.api.sent == []

    @pytest.mark.parametrize("sender", [{"from": {"id": 999}}, {"from": {"id": -100777}}, {"from": None}])
    def test_a_group_set_as_the_allowed_chat_lets_nobody_in(self, make, sender):  # noqa: F811
        bridge = make(allowed_chat_id="-100777")
        update = _msg("hello", chat={"id": -100777, "type": "supergroup"}, **sender)
        assert bridge.handle_update(update) is None and bridge.asked == []

    def test_group_setup_is_reported_when_the_bridge_starts(self, make, monkeypatch):  # noqa: F811
        from perla.bridge import telegram as telegram_mod

        events: list[str] = []
        monkeypatch.setattr(telegram_mod, "log_event", lambda name, **_kw: events.append(name))
        bridge = make(allowed_chat_id="-100777")
        monkeypatch.setattr(bridge, "_poll_loop", lambda: None)
        bridge.start()
        assert "telegram_allowed_chat_is_not_private" in events

    def test_strangers_old_messages_are_not_mentioned(self, make):  # noqa: F811
        assert _poll(make(), _msg("hello", ago=7200, **{"from": {"id": 999}})) == []
