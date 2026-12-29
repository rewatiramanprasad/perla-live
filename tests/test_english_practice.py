"""English practice without the live app: phrases, feedback parsing, session flow, storage and audio."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
import time
import wave
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from perla.config import EnglishPracticeConfig, load_config
from perla.english import phrases
from perla.english.feedback import (
    build_brief,
    is_fixed,
    parse_feedback,
    practice_turn_in_prompt,
)
from perla.english.questions import QUESTIONS, pick_questions
from perla.english.recogniser import NEUTRAL_PROMPT, PracticeRecogniser, speech_pieces
from perla.english.recordings import CHECK_FOLDER, PracticeRecordings, write_wav
from perla.english.recordings import main as recordings_main
from perla.english.session import MIN_ANSWER_WORDS, Phase, PracticeSession
from perla.english.store import PracticeStore
from perla.mentor.engine import MentorManager
from perla.mentor.prompts import parse_and_strip_mentor_eval
from perla.stt.apple_speech import AppleSpeechSTTEngine
from perla.stt.whisper_mlx import WhisperMLXEngine
from perla.utils.modes import parse_mode_command

ANSWER = "In my last project I work on a payment service and yesterday I go to office for fix the bug."
POINT = {
    "heard": "yesterday I go to office",
    "target": "yesterday I went to the office",
    "type": "tense",
    "why": "Kal ki baat hai, isliye went.",
}


def _reply(*points: dict, content: str = "Result bhi batao, jaise kitna time bacha.") -> str:
    return f"{content} [ENGLISH_EVAL: {json.dumps({'language': list(points)})}]"


class TestPhrases:
    @pytest.mark.parametrize(
        "text",
        [
            "English practice",
            "English practice.",
            "english practice shuru karo",
            "Start English practice",
            "start english practise please",
            "Hey Perla, English practice karni hai",
            "mujhe english practice karni hai",
            "Let's practice English",
            "let's start English speaking practice",
            "spoken english practice start karo",
            "chalo english practice karte hain",
            "English interview practice",
        ],
    )
    def test_start(self, text: str) -> None:
        assert phrases.is_start(text)
        assert not phrases.is_stop(text)
        assert parse_mode_command(text) == (None, False)

    @pytest.mark.parametrize(
        "text",
        [
            "interview mode on",
            "study mode on",
            "drill mode",
            "practice",
            "english practice band karo",
            "kal english practice yaad dilana",
            "english practice ke baare mein batao",
            "remind me about English practice at 9",
            "English mode on",
            "delete practice recordings",
            "ye function English mein samjhao",
            "How can I practice English every day?",
        ],
    )
    def test_not_start(self, text: str) -> None:
        assert not phrases.is_start(text)

    @pytest.mark.parametrize(
        "text",
        [
            "stop practice",
            "Stop practice.",
            "stop English practice",
            "Hey Perla, stop practice",
            "english practice band karo",
            "practice band kar do",
            "practice bund karo",
            "end practice",
            "exit practice mode",
            "practice khatam karo",
            "practice off",
            # as real recognisers wrote "practice band karo"
            "English practice. Bant.",
            "English Practice BUND .",
            "Practice band Koro.",
        ],
    )
    def test_stop(self, text: str) -> None:
        assert phrases.is_stop(text)

    @pytest.mark.parametrize(
        "text", ["the service did stop", "stop the server", "best practice", "music band karo"]
    )
    def test_not_stop(self, text: str) -> None:
        assert not phrases.is_stop(text)

    def test_bare_stop_and_sleep_words_only_count_inside_practice(self) -> None:
        for text in ("Stop.", "bas karo", "go to sleep", "band karo", "chup ho jao"):
            assert not phrases.is_stop(text)
            assert phrases.is_stop(text, in_practice=True)

    def test_stop_at_the_end_of_an_answer(self) -> None:
        assert phrases.is_stop("I worked on the billing team and, stop practice.", in_practice=True)
        assert not phrases.is_stop("After that release I did not stop practice", in_practice=True)

    @pytest.mark.parametrize(
        "ending",
        [
            "That's my answer.",
            "that is my answer",
            "And that's all from my side.",
            "Bas itna hi.",
            "bas itna hi hai",
            "Bus it na hi",
            "Bus it not high.",
            "Bas it nahi.",
            "My answer is complete.",
            "mera answer khatam",
        ],
    )
    def test_done_phrase_is_cut_from_the_answer(self, ending: str) -> None:
        assert phrases.split_done(f"I fixed the login bug, {ending}") == ("I fixed the login bug", True)

    @pytest.mark.parametrize(
        "text",
        [
            "That's all the data we had",
            "I told them that's it",
            "my answer is that we should cache it",
            "we were done",
            "so bas",
            "the price went up but it not high",
        ],
    )
    def test_ordinary_words_do_not_end_an_answer(self, text: str) -> None:
        assert phrases.split_done(text) == (text, False)

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("haan", True),
            ("Haan, sahi suna.", True),
            ("sahi suna", True),
            ("yes", True),
            ("ji", True),
            ("Haan maine yahi bola tha", True),
            ("nahi", False),
            ("No.", False),
            ("nahi, sahi nahi suna", False),
            ("galat suna", False),
            ("maine ye nahi bola", False),
            ("haan lekin maine went bola tha, galat suna", False),
            ("the weather", None),
            ("", None),
        ],
    )
    def test_yes_no(self, text: str, expected: bool | None) -> None:
        assert phrases.parse_yes_no(text) is expected

    @pytest.mark.parametrize(
        "text",
        [
            "practice recordings delete karo",
            "delete all practice recordings",
            "Delete my practice recordings.",
            "meri practice recordings hata do",
            "practice audio delete kar do",
            "english practice ki saari recordings delete kar do",
        ],
    )
    def test_delete_recordings(self, text: str) -> None:
        assert phrases.is_delete_recordings(text)

    def test_other_deletes_are_left_alone(self) -> None:
        for text in ("delete recordings", "delete this file", "meeting recording delete karo"):
            assert not phrases.is_delete_recordings(text)

    def test_wake_phrase_is_cut_off(self) -> None:
        assert phrases.strip_wake("Hey Perla, in my last job") == ("in my last job", True)
        assert phrases.strip_wake("In my last job") == ("In my last job", False)
        assert phrases.strip_wake("Hey Perla") == ("", True)

    def test_repeat_question(self) -> None:
        for text in ("repeat the question", "question dobara bolo", "phir se bolo", "What was the question?", "Question. Do-bara.", "Firsi bolo."):
            assert phrases.is_repeat(text)
        assert not phrases.is_repeat("I had to repeat the question to the client")


class TestFeedback:
    def test_brief_is_one_line_and_carries_what_the_ai_needs(self) -> None:
        brief = build_brief(
            turn_id="7-2-ab12",
            question="Tell me about a bug\nyou fixed.",
            attempt=2,
            answer="I fix it\nyesterday",
            targets=["I went to the office"],
            misheard=["I go two office"],
        )
        assert "\n" not in brief
        assert practice_turn_in_prompt(brief) == "7-2-ab12"
        assert "Attempt 2 of 3" in brief
        assert "Tell me about a bug you fixed." in brief
        assert "I went to the office" in brief and "I go two office" in brief
        assert "[ENGLISH_EVAL:" in brief
        assert brief.endswith("Learner's answer: I fix it yesterday")

    def test_new_question_is_marked_in_the_brief(self) -> None:
        brief = build_brief(turn_id="1", question="Q?", attempt=4, answer="a")
        assert "of 3" not in brief and "new question" in brief.lower()

    def test_other_prompts_are_not_practice_turns(self) -> None:
        assert practice_turn_in_prompt("English practice ka code dekho") is None
        assert practice_turn_in_prompt("") is None

    def test_reply_is_split_into_content_and_points(self) -> None:
        fb = parse_feedback(_reply(POINT), ANSWER)
        assert fb.content == "Result bhi batao, jaise kitna time bacha."
        assert fb.language_ok
        assert [(p.heard, p.target, p.kind) for p in fb.points] == [
            ("yesterday I go to office", "yesterday I went to the office", "tense")
        ]

    def test_at_most_two_points(self) -> None:
        other = {"heard": "I work on", "target": "I worked on", "type": "tense", "why": ""}
        third = {"heard": "for fix the bug", "target": "to fix the bug", "type": "preposition", "why": ""}
        assert len(parse_feedback(_reply(POINT, other, third), ANSWER).points) == 2

    @pytest.mark.parametrize(
        "bad",
        [
            {**POINT, "heard": "I goes to the market"},  # never said
            {**POINT, "target": "Yesterday, I go to office."},  # only punctuation and capitals
            {**POINT, "type": "pronunciation"},
            {**POINT, "type": "filler"},
            {"heard": "", "target": "x"},
            {"heard": 5, "target": None},
            "text",
        ],
    )
    def test_unusable_points_are_dropped(self, bad: object) -> None:
        fb = parse_feedback(_reply(bad), ANSWER)  # type: ignore[arg-type]
        assert fb.language_ok and fb.points == []

    def test_misheard_point_is_not_raised_again(self) -> None:
        assert parse_feedback(_reply(POINT), ANSWER, misheard=[POINT["heard"]]).points == []

    @pytest.mark.parametrize(
        "raw",
        [
            "Result bhi batao.",
            "Result bhi batao. [ENGLISH_EVAL: {\"language\": [",
            "Result bhi batao. [ENGLISH_EVAL: nonsense]",
            "Result bhi batao. [ENGLISH_EVAL: {\"rating\": 3}]",
            "Result bhi batao. [ENGLISH_EVAL: {\"language\": \"none\"}]",
        ],
    )
    def test_missing_or_broken_trailer_keeps_the_content(self, raw: str) -> None:
        fb = parse_feedback(raw, ANSWER)
        assert fb.content == "Result bhi batao."
        assert not fb.language_ok and fb.points == []

    @pytest.mark.parametrize(
        "claim",
        [
            "Aapne koi galti nahi ki!",
            "There were no mistakes.",
            "Your English is perfect.",
            "Grammar 8/10 hai.",
            "Aapka CEFR level B2 hai.",
            "IELTS band 7 milega.",
            "Accent accha hai.",
            "Pronunciation theek karo.",
            "Fillers kam karo.",
            "Koi grammar error nahi mila.",
            "Isme zero errors the.",
            "English score 7 hai.",
            "Perfect!",
        ],
    )
    def test_banned_claims_are_never_spoken(self, claim: str) -> None:
        fb = parse_feedback(_reply(content=f"{claim} Result bhi batao."), ANSWER)
        assert fb.content == "Result bhi batao."

    @pytest.mark.parametrize(
        "advice",
        [
            "Koi mistake hui thi to usse kya seekha, wo batao.",
            "Batao ki system bina error ke kitne din chala.",
            "Credit score wala feature kisne banaya, wo batao.",
            "Batao ki 8 out of 12 users ko kya fayda hua.",
        ],
    )
    def test_ordinary_advice_is_not_mistaken_for_a_claim(self, advice: str) -> None:
        assert parse_feedback(_reply(content=advice), ANSWER).content == advice

    def test_grammar_names_survive_in_the_reason(self) -> None:
        point = {**POINT, "why": "Yahan present perfect nahi, simple past aata hai."}
        assert parse_feedback(_reply(point), ANSWER).points[0].why == point["why"]

    def test_content_is_short_and_does_not_give_the_correction_away(self) -> None:
        content = (
            "Bolo 'yesterday I went to the office'. Result bhi batao. Team ka role batao. "
            "Aur example do. Aur bhi kuch."
        )
        assert parse_feedback(_reply(POINT, content=content), ANSWER).content == (
            "Result bhi batao. Team ka role batao."
        )

    def test_drill_trailer_parsing_is_unchanged(self) -> None:
        text = 'Sahi! [MENTOR_EVAL: {"rating": true, "missing": ["a ] b"]}] Aage.'
        assert parse_and_strip_mentor_eval(text) == ("Sahi! Aage.", {"missing": ["a ] b"]})
        assert parse_and_strip_mentor_eval("Hi [ENGLISH_EVAL: {}]") == ("Hi [ENGLISH_EVAL: {}]", None)

    @pytest.mark.parametrize(
        ("said", "fixed"),
        [
            ("Yesterday I went to the office.", True),
            ("I went to the office", True),
            ("yesterday I go to the office", False),
            ("yesterday I went to office", False),
            ("went the", False),
            ("", False),
        ],
    )
    def test_fix_check(self, said: str, fixed: bool) -> None:
        assert is_fixed(said, POINT["heard"], POINT["target"]) is fixed

    def test_digits_and_number_words_are_the_same(self) -> None:
        assert is_fixed("I have 5 years of experience", "I have five year of experience", "I have five years of experience")
        point = {"heard": "five year of experience", "target": "5 years of experience", "type": "plural", "why": ""}
        assert parse_feedback(_reply(point), "I have 5 year of experience in this field").points

    def test_fix_check_for_word_order(self) -> None:
        assert is_fixed("What is the reason?", "What the reason is", "What is the reason")
        assert not is_fixed("What the reason is", "What the reason is", "What is the reason")


class TestQuestions:
    def test_bank_is_generic_and_large_enough(self) -> None:
        assert len(QUESTIONS) >= 6
        for questions in QUESTIONS.values():
            assert len(questions) >= 2
            assert all(q.endswith(("?", ".")) for q in questions)

    def test_second_question_has_the_same_type(self) -> None:
        kind, first, second = pick_questions([])
        assert first != second
        assert {first, second} <= set(QUESTIONS[kind])

    def test_types_rotate_and_old_questions_come_back_last(self) -> None:
        history: list[str] = []
        kinds = []
        for _ in QUESTIONS:
            kind, first, second = pick_questions(history)
            assert first not in history
            kinds.append(kind)
            history = [second, first, *history]
        assert sorted(kinds) == sorted(QUESTIONS)
        assert pick_questions(history)[0] == kinds[0]


@pytest.fixture
def store(tmp_path: Path) -> PracticeStore:
    return PracticeStore(tmp_path / "mentor.db")


def _rows(store: PracticeStore, sql: str) -> list[tuple]:
    with closing(sqlite3.connect(str(store.db_path))) as conn:
        return conn.execute(sql).fetchall()


def _feedback(session: PracticeSession, raw: str | None) -> str:
    return session.hear_feedback(session.turn_id, raw)


class TestSession:
    @pytest.fixture
    def session(self, store: PracticeStore) -> PracticeSession:
        return PracticeSession(store, backend="agy", recogniser="whisper")

    def test_opening_asks_one_question_and_says_how_to_finish(self, session: PracticeSession) -> None:
        opening = session.opening()
        assert session.question in opening
        assert "that's my answer" in opening and "stop practice" in opening
        assert session.phase is Phase.ANSWER
        assert session.silence_limit == 60

    def test_heard_confirm_fix_and_only_then_the_correct_sentence(self, session, store) -> None:
        session.hear_answer(ANSWER)
        assert session.phase is Phase.EVALUATING
        said = _feedback(session, _reply(POINT))
        assert "Result bhi batao" in said
        assert 'Maine ye suna: "yesterday I go to office". Sahi suna?' in said
        assert "went" not in said
        assert _rows(store, "SELECT * FROM english_errors") == []

        said = session.hear_reply("haan")
        assert session.phase is Phase.FIX
        assert "went" not in said
        assert _rows(store, "SELECT heard, target, self_fixed FROM english_errors") == [
            (POINT["heard"], POINT["target"], None)
        ]

        said = session.hear_reply("yesterday I went to the office")
        assert "ab maine sahi suna" in said and POINT["target"] in said and POINT["why"] in said
        assert session.phase is Phase.ANSWER and session.attempt == 2
        assert _rows(store, "SELECT self_fixed FROM english_errors") == [(1,)]

    def test_wrong_fix_still_gives_the_correct_sentence(self, session, store) -> None:
        session.hear_answer(ANSWER)
        _feedback(session, _reply(POINT))
        session.hear_reply("yes")
        said = session.hear_reply("yesterday I going office")
        assert "Sahi sentence" in said and POINT["target"] in said
        assert _rows(store, "SELECT self_fixed FROM english_errors") == [(0,)]

    def test_misheard_point_is_dropped_and_never_stored(self, session, store) -> None:
        session.hear_answer(ANSWER)
        _feedback(session, _reply(POINT))
        said = session.hear_reply("nahi, galat suna")
        assert POINT["target"] not in said
        assert session.phase is Phase.ANSWER and session.attempt == 2
        assert _rows(store, "SELECT * FROM english_errors") == []
        session.hear_answer(ANSWER)
        assert POINT["heard"] in session.brief.split("Learner's answer:")[0]
        _feedback(session, _reply(POINT))
        assert session.phase is Phase.ANSWER

    def test_unclear_reply_is_asked_once_more_then_dropped(self, session, store) -> None:
        session.hear_answer(ANSWER)
        _feedback(session, _reply(POINT))
        assert "Haan ya nahi" in session.hear_reply("the weather")
        assert session.phase is Phase.CONFIRM
        session.hear_silence()
        assert session.phase is Phase.ANSWER
        assert _rows(store, "SELECT * FROM english_errors") == []

    def test_nothing_caught_is_not_called_mistake_free(self, session) -> None:
        session.hear_answer(ANSWER)
        said = _feedback(session, _reply())
        assert "maine koi galti nahi pakdi" in said
        assert session.attempt == 2

    @pytest.mark.parametrize("raw", [None, "", "Result bhi batao."])
    def test_lost_feedback_is_said_aloud_and_the_session_moves_on(self, session, raw) -> None:
        session.hear_answer(ANSWER)
        said = _feedback(session, raw)
        assert "nahi aaya" in said
        assert "koi galti nahi pakdi" not in said
        assert session.phase is Phase.ANSWER and session.attempt == 2

    def test_late_reply_to_an_old_turn_is_ignored(self, session) -> None:
        session.hear_answer(ANSWER)
        old = session.turn_id
        _feedback(session, None)
        session.hear_answer(ANSWER)
        assert session.turn_id != old
        assert session.hear_feedback(old, _reply(POINT)) == ""
        assert session.phase is Phase.EVALUATING

    def test_three_attempts_then_one_new_question_then_a_short_close(self, session, store) -> None:
        first = session.question
        for attempt in (1, 2, 3):
            assert (session.attempt, session.question) == (attempt, first)
            session.hear_answer(ANSWER)
            said = _feedback(session, _reply())
        assert session.question != first and session.question in said
        assert session.silence_limit < 60
        session.hear_answer(ANSWER)
        assert "new question" in session.brief.lower()
        _feedback(session, _reply(POINT))
        session.hear_reply("haan")
        said = session.hear_reply("yesterday I went to the office")
        assert session.phase is Phase.DONE
        assert said.count(POINT["target"]) == 2
        assert _rows(store, "SELECT attempt, is_new_question FROM english_attempts ORDER BY id") == [
            (1, 0),
            (2, 0),
            (3, 0),
            (4, 1),
        ]
        assert _rows(store, "SELECT end_reason FROM english_sessions") == [("completed",)]

    def test_a_pause_after_a_few_words_does_not_lose_them(self, session) -> None:
        assert session.hear_answer("So in my last project") == ""
        assert session.phase is Phase.ANSWER
        session.hear_answer("I worked on a payment service for shops.")
        assert "So in my last project I worked on a payment service" in session.brief

    def test_very_short_answer_is_not_an_attempt(self, session, store) -> None:
        assert MIN_ANSWER_WORDS > 3
        assert "chhota" in session.hear_answer("I fixed it. That's my answer.")
        assert session.phase is Phase.ANSWER and session.attempt == 1
        assert _rows(store, "SELECT * FROM english_attempts") == []

    def test_silence_nudges_once_then_ends(self, session, store) -> None:
        assert session.hear_silence()
        assert session.phase is Phase.ANSWER
        assert "band" in session.hear_silence()
        assert session.phase is Phase.DONE
        assert _rows(store, "SELECT end_reason FROM english_sessions") == [("no_answer",)]

    def test_silence_while_fixing_gives_the_correct_sentence(self, session) -> None:
        session.hear_answer(ANSWER)
        _feedback(session, _reply(POINT))
        session.hear_reply("haan")
        assert POINT["target"] in session.hear_silence()

    def test_spoken_text_never_claims_scores_or_perfection(self, session) -> None:
        said = [session.opening()]
        for _ in range(4):
            said.append(session.hear_answer(ANSWER))
            said.append(_feedback(session, _reply()))
        text = " ".join(said).lower()
        assert not re.search(r"score|/10|accent|pronunciation|perfect|no mistake|galti nahi ki", text)


class TestStore:
    def test_existing_mentor_database_is_extended_without_losing_data(self, tmp_path: Path) -> None:
        db = tmp_path / "mentor.db"
        mentor = MentorManager(db_path=db)
        mentor.start_drill(limit=1)
        mentor.finish_drill_turn('ok [MENTOR_EVAL: {"rating": 3}]')
        with closing(sqlite3.connect(str(db))) as conn:
            before = {
                t: conn.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall()
                for t in ("cards", "review_logs", "concepts", "weak_points")
            }
        assert before["review_logs"]
        for _ in range(2):  # opening it twice must be harmless
            session = PracticeSession(PracticeStore(db))
            session.hear_answer(ANSWER)
        with closing(sqlite3.connect(str(db))) as conn:
            for table, rows in before.items():
                assert conn.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall() == rows
            assert conn.execute("SELECT COUNT(*) FROM english_attempts").fetchone() == (2,)
        assert MentorManager(db_path=db).start_drill(limit=1)["started"]

    def test_files_are_private_and_secrets_are_redacted(self, store: PracticeStore) -> None:
        session = PracticeSession(store)
        session.hear_answer(f"{ANSWER} My key is sk-abcdefghijklmnopqrstuvwxyz123456")
        assert "sk-abcdefghij" not in _rows(store, "SELECT transcript FROM english_attempts")[0][0]
        if os.name == "posix":
            assert stat.S_IMODE(store.db_path.stat().st_mode) == 0o600

    def test_broken_database_does_not_stop_practice_but_is_reported(self, tmp_path: Path) -> None:
        db = tmp_path / "mentor.db"
        db.write_text("this is not a database, just text that is long enough to be read as a header")
        session = PracticeSession(PracticeStore(db))
        session.hear_answer(ANSWER)
        _feedback(session, _reply(POINT))
        session.hear_reply("haan")
        session.hear_reply("yesterday I went to the office")
        assert session.attempt == 2
        assert "save nahi" in session.close("stopped")


def _tone(seconds: float, level: float = 0.3, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (np.sin(2 * np.pi * 220 * t) * level * 32767).astype(np.int16)


def _quiet(seconds: float, sr: int = 16000) -> np.ndarray:
    return np.random.default_rng(1).integers(-20, 20, int(seconds * sr)).astype(np.int16)


class TestRecordings:
    @pytest.fixture
    def recordings(self, tmp_path: Path) -> PracticeRecordings:
        return PracticeRecordings(tmp_path / "practice", keep_days=30, max_total_mb=1)

    def test_wav_is_private_and_unchanged(self, recordings: PracticeRecordings) -> None:
        audio = np.concatenate([_tone(0.5), _quiet(2), _tone(0.5)])
        path = recordings.save(audio, 16000, "s1-a1")
        with wave.open(str(path), "rb") as wf:
            assert (wf.getframerate(), wf.getnchannels(), wf.getsampwidth()) == (16000, 1, 2)
            assert np.array_equal(np.frombuffer(wf.readframes(wf.getnframes()), np.int16), audio)
        if os.name == "posix":
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
            assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700

    def test_same_name_never_overwrites(self, recordings: PracticeRecordings) -> None:
        paths = {recordings.save(_tone(0.1), 16000, "s1-a1") for _ in range(3)}
        assert len(paths) == 3

    def test_old_files_and_files_over_the_size_limit_are_removed(self, recordings) -> None:
        old = recordings.save(_tone(0.1), 16000, "old")
        os.utime(old, (time.time() - 31 * 86400,) * 2)
        big = [recordings.save(_tone(12), 16000, f"big{i}") for i in range(3)]  # ~0.37 MB each
        for i, path in enumerate(big):
            os.utime(path, (time.time() - 100 + i,) * 2)
        recordings.prune()
        assert not old.exists() and not big[0].exists()
        assert big[1].exists() and big[2].exists()

    def test_delete_all_removes_only_practice_wavs(self, recordings: PracticeRecordings) -> None:
        recordings.save(_tone(0.1), 16000, "a")
        recordings.save(_tone(0.1), 16000, "b")
        write_wav(recordings.folder / CHECK_FOLDER / "01.wav", _tone(0.1), 16000)
        other = recordings.folder / "notes.txt"
        other.write_text("keep")
        assert recordings.delete_all() == 3
        assert other.exists() and recordings.delete_all() == 0

    @pytest.mark.skipif(os.name != "posix", reason="symlinks need extra rights on Windows")
    def test_symlinked_folder_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "real").mkdir()
        (tmp_path / "link").symlink_to(tmp_path / "real")
        recordings = PracticeRecordings(tmp_path / "link")
        with pytest.raises(OSError):
            recordings.save(_tone(0.1), 16000, "a")
        (tmp_path / "real" / "x.wav").write_bytes(b"x")
        assert recordings.delete_all() == 0

    def test_command_line_delete(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        folder = tmp_path / "practice"
        PracticeRecordings(folder).save(_tone(0.1), 16000, "a")
        cfg = tmp_path / "config.yaml"
        cfg.write_text(f"english_practice:\n  recordings_dir: '{folder}'\n", encoding="utf-8")
        assert recordings_main(["--config", str(cfg)]) == 0
        assert "1" in capsys.readouterr().out and len(list(folder.glob("*.wav"))) == 1
        assert recordings_main(["--config", str(cfg), "--delete-all"]) == 0
        assert list(folder.glob("*.wav")) == []


class _FakeMLXWhisper:
    def __init__(self, text: str = "I go to office") -> None:
        self.calls: list[dict] = []
        self.text = text

    def transcribe(self, audio: np.ndarray, **kwargs: object) -> dict:
        self.calls.append({"seconds": len(audio) / 16000, **kwargs})
        return {"text": self.text, "segments": []}


@pytest.fixture
def whisper(monkeypatch: pytest.MonkeyPatch) -> tuple[WhisperMLXEngine, _FakeMLXWhisper]:
    engine = WhisperMLXEngine(language=None, initial_prompt="Hey Perla, code check kar do", task="translate")
    fake = _FakeMLXWhisper()
    engine._mlx_whisper = fake
    engine._loaded = True
    monkeypatch.setattr(engine, "_apply_mlx_cache_limit", lambda: None)
    return engine, fake


class TestRecogniser:
    def test_english_and_neutral_prompt_for_this_call_only(self, whisper, monkeypatch) -> None:
        engine, fake = whisper
        monkeypatch.setenv("PERLA_STT_LANGUAGE", "hi")
        stt = AppleSpeechSTTEngine(fallback=engine)
        recogniser = PracticeRecogniser.from_engine(stt)
        assert recogniser.name == "whisper"
        assert recogniser.transcribe(_tone(1), 16000).text == "I go to office"
        call = fake.calls[-1]
        assert (call["language"], call["task"]) == ("en", "transcribe")
        assert call["initial_prompt"] == NEUTRAL_PROMPT and "Perla" not in NEUTRAL_PROMPT

        engine.transcribe(_tone(1))
        assert fake.calls[-1]["initial_prompt"] == "Hey Perla, code check kar do"
        assert fake.calls[-1]["task"] == "translate"
        assert (engine.language, engine.task) == (None, "translate")

    def test_yes_no_step_knows_hindi_words(self, whisper) -> None:
        engine, fake = whisper
        PracticeRecogniser.from_engine(engine).transcribe(_tone(1), 16000, reply=True)
        assert "Haan" in fake.calls[-1]["initial_prompt"]

    def test_last_words_are_heard_with_the_control_phrases_in_mind(self, whisper) -> None:
        engine, fake = whisper
        fake.text = "Bas itna hi."
        recogniser = PracticeRecogniser.from_engine(engine)
        answer = np.concatenate([_tone(4), _quiet(1), _tone(3), _quiet(0.8), _tone(1), _quiet(7)])
        text, start = recogniser.last_words(answer, 16000)
        assert text == "Bas itna hi."
        assert 8.4 <= start / 16000 <= 8.8
        assert "Bas itna hi" in fake.calls[-1]["initial_prompt"] and fake.calls[-1]["seconds"] < 2

        assert recogniser.last_words(np.concatenate([_quiet(0.4), _tone(1), _quiet(2)]), 16000)[1] == 0
        fake.calls.clear()
        assert recogniser.last_words(np.concatenate([_tone(1), _quiet(1), _tone(9)]), 16000) == ("", 0)
        assert recogniser.last_words(np.zeros(0, dtype=np.int16), 16000) == ("", 0)
        assert fake.calls == []

    def test_long_answer_is_split_and_long_pauses_are_shortened(self, whisper) -> None:
        engine, fake = whisper
        audio = np.concatenate([_tone(20), _quiet(6), _tone(20), _quiet(6), _tone(40)])
        PracticeRecogniser.from_engine(engine).transcribe(audio, 16000)
        seconds = [c["seconds"] for c in fake.calls]
        assert len(seconds) >= 3 and max(seconds) <= 30
        assert 80 <= sum(seconds) <= 84

    def test_short_pauses_are_left_alone(self) -> None:
        audio = np.concatenate([_tone(2), _quiet(0.8), _tone(2)])
        (piece,) = speech_pieces(audio, 16000)
        assert np.array_equal(piece, audio)

    def test_lost_piece_is_reported(self, whisper) -> None:
        engine, fake = whisper
        fake.text = "Thanks for watching!"
        result = PracticeRecogniser.from_engine(engine).transcribe(_tone(3), 16000)
        assert result.text == "" and not result.complete

    def test_apple_engine_can_be_chosen(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stt = AppleSpeechSTTEngine(fallback=WhisperMLXEngine())
        stt._available = True
        monkeypatch.setattr(stt, "_transcribe_apple_oneshot", lambda audio, sample_rate: "apple text")
        recogniser = PracticeRecogniser.from_engine(stt, "apple")
        assert (recogniser.name, recogniser.transcribe(_tone(1), 16000).text) == ("apple", "apple text")
        stt._available = False
        assert PracticeRecogniser.from_engine(stt, "apple").name == "whisper"


class TestConfig:
    def test_defaults_match_the_repo_config(self) -> None:
        repo = Path(__file__).resolve().parents[1] / "config.yaml"
        assert load_config(str(repo)).english_practice == EnglishPracticeConfig()
        assert load_config(None).english_practice.save_audio is True

    def test_bad_values_fall_back_to_safe_ones(self) -> None:
        cfg = EnglishPracticeConfig(
            recogniser="cloud", planning_seconds=None, max_answer_seconds="x", keep_days=-5, recordings_dir=""
        )
        assert cfg.recogniser == "whisper"
        assert (cfg.planning_seconds, cfg.max_answer_seconds) == (60.0, 120.0)
        assert cfg.keep_days >= 0 and cfg.recordings_dir
