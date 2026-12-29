"""Every answered voice-drill card must end up in the review log, or Perla must ask for a rating."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

from perla.brain import FastVoiceResult
from perla.config import load_config
from perla.live_pty import PerlaLivePTY, is_self_echo
from perla.mentor.engine import MentorManager
from tests.test_mentor_audit_regressions import _make_brain, _ScriptedStreamingClient

TAG = '[MENTOR_EVAL: {"rating": 3, "missing": []}]'


def _reviews(db: Path) -> list[tuple[int, int]]:
    with closing(sqlite3.connect(str(db))) as conn:
        return conn.execute("SELECT card_id, rating FROM review_logs ORDER BY id").fetchall()


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "mentor.db"


@pytest.fixture
def mentor(db: Path) -> MentorManager:
    mgr = MentorManager(db_path=db)
    mgr.start_drill(limit=2)
    return mgr


@pytest.fixture
def app(tmp_path: Path, mentor: MentorManager):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "ui": {"enabled": False},
                "conversation": {
                    "vad_enabled": False,
                    "auto_persona": False,
                    "continuous_mode": False,
                },
                "memory": {"enabled": False, "auto_inject": False},
                "mentor": {"enabled": False},
                "orchestrator": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )
    live = PerlaLivePTY(load_config(str(cfg_path)), tmp_path, backend="agy", config_path=cfg_path)
    for name in ("playback", "hud", "capture"):
        setattr(live, name, MagicMock())
    live.playback.is_playing = False
    live._inject_prompt = lambda _p: None  # type: ignore[method-assign]
    live.mentor = mentor
    live.modes.set_mode("drill")
    yield live
    live._cancel_hud_reset_timer()
    live.dictation.close()


class _FastBrain:
    def __init__(self, clauses: list[str], *, ok: bool = True, on_stream: Any = None) -> None:
        self.clauses, self.ok, self.on_stream = clauses, ok, on_stream
        self.prompts: list[str] = []

    def stream_turn(self, prompt_text, *, voice_mode="normal", on_clause=None, cancel_event=None):
        self.prompts.append(prompt_text)
        for clause in self.clauses:
            on_clause(clause)
        if self.on_stream is not None:
            self.on_stream()
        return FastVoiceResult(text=" ".join(self.clauses), ok=self.ok, total_ms=5.0)

    def close(self) -> None:
        pass


def _answer(app: PerlaLivePTY, brain: _FastBrain, text: str = "Mera jawab yeh hai") -> str:
    app._fast_voice_brain = brain
    assert app._run_fast_voice_turn(text, text, background=False)
    spoken = []
    while not app._speak_queue.empty():
        item = app._speak_queue.get_nowait()
        spoken.append(item[1] if isinstance(item, tuple) else str(item))
    return " ".join(spoken)


class TestSelfRating:
    def test_missing_rating_asks_and_spoken_rating_saves(self, mentor: MentorManager, db: Path):
        card = mentor.current_drill_card()
        cleaned, followup, completed = mentor.finish_drill_turn("Sahi jawab!")
        assert (cleaned, completed) == ("Sahi jawab!", False)
        assert "again, hard, good ya easy" in followup
        assert _reviews(db) == []

        matched, reply, mode = mentor.handle_mentor_reflex("Good.")
        assert matched and mode is None and "Card 2 of 2" in reply
        assert _reviews(db) == [(card["id"], 3)]
        # The reply was already spoken, so it must not be replayed on the next turn
        assert mentor.consume_pending_drill_turn() == ("", False)

    @pytest.mark.parametrize(
        ("said", "rating"),
        [("again", 1), ("hard tha", 2), ("mushkil", 2), ("rating 3", 3), ("Easy!", 4), ("aasan tha", 4)],
    )
    def test_rating_phrases(self, mentor: MentorManager, db: Path, said: str, rating: int):
        mentor.finish_drill_turn("ok")
        assert mentor.handle_mentor_reflex(said)[0]
        assert [r for _c, r in _reviews(db)] == [rating]

    def test_rating_words_are_ignored_unless_asked(self, mentor: MentorManager, db: Path):
        assert mentor.handle_mentor_reflex("good")[0] is False
        mentor.finish_drill_turn("ok")
        assert mentor.handle_mentor_reflex("good question, but why use a lock")[0] is False
        mentor.skip_drill_card()
        assert mentor.handle_mentor_reflex("good")[0] is False
        assert _reviews(db) == []

    def test_last_card_rating_completes_drill(self, mentor: MentorManager, db: Path):
        mentor.finish_drill_turn(TAG)
        mentor.finish_drill_turn("no tag")
        _matched, reply, mode = mentor.handle_mentor_reflex("easy")
        assert mode == "normal" and "complete" in reply
        assert [r for _c, r in _reviews(db)] == [3, 4]
        assert mentor.is_drill_active is False

    def test_card_already_graded_by_tool_is_not_asked_or_graded_again(self, mentor, db: Path):
        mentor.evaluate_drill_turn(2)
        _cleaned, followup, _done = mentor.finish_drill_turn(TAG)
        assert "Card 2 of 2" in followup
        assert [r for _c, r in _reviews(db)] == [2]


class TestFastVoicePath:
    def test_tagged_reply_is_saved_and_never_spoken(self, app, db: Path):
        # The tag is split across clauses, as the clause splitter can do
        spoken = _answer(app, _FastBrain(["Sahi hai!", '[MENTOR_EVAL: {"rating": 3,', '"missing": []}]']))
        assert [r for _c, r in _reviews(db)] == [3]
        assert "Card 2 of 2" in spoken
        assert "MENTOR_EVAL" not in spoken and "missing" not in spoken
        assert "MENTOR_EVAL" not in app._last_written_reply

    def test_untagged_reply_asks_then_voice_command_saves(self, app, db: Path):
        spoken = _answer(app, _FastBrain(["Sahi hai!"]))
        assert "again, hard, good ya easy" in spoken
        assert app._handle_quick_command("easy") is True
        assert [r for _c, r in _reviews(db)] == [4]

    def test_stream_error_after_speaking_still_asks(self, app, db: Path):
        assert "again, hard, good ya easy" in _answer(app, _FastBrain(["Sahi"], ok=False))

    def test_database_failure_is_not_silent(self, app, mentor, db: Path, monkeypatch):
        with monkeypatch.context() as patch:
            patch.setattr(mentor.store, "record_review", MagicMock(side_effect=sqlite3.OperationalError))
            spoken = _answer(app, _FastBrain([f"Sahi {TAG}"]))
        assert "again, hard, good ya easy" in spoken
        assert app._handle_quick_command("good") is True
        assert [r for _c, r in _reviews(db)] == [3]

    def test_reply_for_a_skipped_card_does_not_grade_the_next_one(self, app, mentor, db: Path):
        _answer(app, _FastBrain([f"Sahi {TAG}"], on_stream=mentor.skip_drill_card))
        assert _reviews(db) == []

    def test_last_card_returns_to_normal_mode(self, app, mentor):
        mentor.skip_drill_card()
        _answer(app, _FastBrain([f"Sahi {TAG}"]))
        assert app.modes.name == "normal"

    def test_normal_mode_turn_is_untouched(self, app, db: Path):
        app.modes.set_mode("normal")
        assert _answer(app, _FastBrain(["Mausam accha hai."])).strip() == "Mausam accha hai."
        assert _reviews(db) == []

    def test_agent_receives_question_and_grading_rules(self, app, mentor):
        card = mentor.current_drill_card()
        brain = _FastBrain([f"Sahi {TAG}"])
        app._fast_voice_brain = brain
        app._dispatch_user_query("Mera jawab: pehle core invariant aata hai")
        app._fast_voice_thread.join(timeout=5)
        assert " ".join(card["prompt"].split()) in brain.prompts[0]
        assert "MENTOR_EVAL" in brain.prompts[0]
        assert "\n" not in brain.prompts[0]


def test_pty_reply_without_rating_asks(app):
    said: list[str] = []
    app._enqueue_speech = lambda txt, **_kw: said.append(str(txt))
    app._select_spoken_text = lambda txt, **_kw: txt
    app._process_pty_assistant_reply("Theek hai.")
    assert "again, hard, good ya easy" in said[-1]


def test_standalone_reply_without_rating_asks(tmp_path: Path, mentor: MentorManager):
    client = _ScriptedStreamingClient([(["Sahi jawab!"], []), (["Namaste!"], [])])
    brain = _make_brain(tmp_path, client, mentor)
    assert "again, hard, good ya easy" in brain.respond("my answer", mode="drill").drill_followup
    assert brain.respond("hello", mode="normal").drill_followup == ""


@pytest.mark.parametrize("word", ["again", "hard", "good", "easy"])
def test_spoken_rating_is_not_dropped_as_echo(word: str):
    assert is_self_echo(word, "Rating bolo: again, hard, good ya easy, tabhi save hoga.", 0.5) is False
