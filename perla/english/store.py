"""Practice history in the mentor SQLite file. Its tables are added next to the mentor's own."""

from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Optional

from perla.mentor.store import (
    DEFAULT_MENTOR_DB_PATH,
    _chmod_safe,
    _to_iso,
    _utc_now,
    redact_mentor_text,
)

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS english_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    end_reason TEXT,
    question_type TEXT NOT NULL,
    backend TEXT NOT NULL DEFAULT '',
    recogniser TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS english_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES english_sessions(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    question TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    is_new_question INTEGER NOT NULL DEFAULT 0,
    transcript TEXT NOT NULL,
    content_point TEXT NOT NULL DEFAULT '',
    audio_path TEXT
);
CREATE TABLE IF NOT EXISTS english_errors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    attempt_id INTEGER NOT NULL REFERENCES english_attempts(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    heard TEXT NOT NULL,
    target TEXT NOT NULL,
    error_type TEXT NOT NULL,
    why TEXT NOT NULL DEFAULT '',
    self_fixed INTEGER
);
"""


class PracticeStore:
    """Saves sessions, attempts and confirmed errors.

    A database problem never stops a session: it is logged and `failed` is set, so the learner can be told.
    """

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path = Path(db_path or DEFAULT_MENTOR_DB_PATH).expanduser()
        self.failed = False
        self._ready = False

    def _connect(self) -> sqlite3.Connection:
        if not self._ready:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA foreign_keys=ON")
            if not self._ready:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.executescript(_SCHEMA)
                for suffix in ("", "-wal", "-shm"):
                    path = Path(f"{self.db_path}{suffix}")
                    if path.exists():
                        _chmod_safe(path, 0o600)
                self._ready = True
        except BaseException:
            conn.close()
            raise
        return conn

    def _run(self, sql: str, params: tuple[Any, ...] = (), *, fetch: bool = False) -> Any:
        """Return the rows (`fetch`) or the new row id; None after a database error."""
        try:
            with closing(self._connect()) as conn, conn:
                cur = conn.execute(sql, params)
                return cur.fetchall() if fetch else cur.lastrowid
        except (sqlite3.Error, OSError) as exc:
            logger.warning("English practice could not be saved: %s", exc)
            self.failed = True
            return None

    def recent_questions(self, limit: int = 200) -> list[str]:
        """Questions already asked, newest first."""
        rows = self._run(
            "SELECT question FROM english_attempts GROUP BY question ORDER BY MAX(id) DESC LIMIT ?",
            (limit,),
            fetch=True,
        )
        return [r[0] for r in rows or []]

    def start_session(self, question_type: str, backend: str, recogniser: str) -> Optional[int]:
        return self._run(
            "INSERT INTO english_sessions (started_at, question_type, backend, recogniser) VALUES (?, ?, ?, ?)",
            (_to_iso(_utc_now()), question_type, backend, recogniser),
        )

    def end_session(self, session_id: Optional[int], reason: str) -> None:
        if session_id is not None:
            self._run(
                "UPDATE english_sessions SET ended_at = ?, end_reason = ? WHERE id = ? AND ended_at IS NULL",
                (_to_iso(_utc_now()), reason, session_id),
            )

    def add_attempt(
        self, session_id: Optional[int], *, question: str, attempt: int, is_new_question: bool, transcript: str
    ) -> Optional[int]:
        if session_id is None:
            return None
        return self._run(
            "INSERT INTO english_attempts (session_id, created_at, question, attempt, is_new_question, transcript) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                session_id,
                _to_iso(_utc_now()),
                question,
                attempt,
                int(is_new_question),
                redact_mentor_text(transcript),
            ),
        )

    def set_content_point(self, attempt_id: Optional[int], content: str) -> None:
        if attempt_id is not None:
            self._run(
                "UPDATE english_attempts SET content_point = ? WHERE id = ?",
                (redact_mentor_text(content), attempt_id),
            )

    def set_audio_path(self, attempt_id: Optional[int], path: Path) -> None:
        if attempt_id is not None:
            self._run("UPDATE english_attempts SET audio_path = ? WHERE id = ?", (str(path), attempt_id))

    def forget_audio(self) -> None:
        """Drop links to recordings that were deleted."""
        self._run("UPDATE english_attempts SET audio_path = NULL WHERE audio_path IS NOT NULL")

    def add_error(
        self, attempt_id: Optional[int], *, heard: str, target: str, error_type: str, why: str
    ) -> Optional[int]:
        if attempt_id is None:
            return None
        return self._run(
            "INSERT INTO english_errors (attempt_id, created_at, heard, target, error_type, why) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                attempt_id,
                _to_iso(_utc_now()),
                redact_mentor_text(heard),
                redact_mentor_text(target),
                error_type,
                redact_mentor_text(why),
            ),
        )

    def set_self_fixed(self, error_id: Optional[int], fixed: bool) -> None:
        if error_id is not None:
            self._run("UPDATE english_errors SET self_fixed = ? WHERE id = ?", (int(fixed), error_id))
