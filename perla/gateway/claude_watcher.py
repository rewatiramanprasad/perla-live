"""Claude Code native session JSONL transcript watcher (~/.claude/projects/**/*.jsonl)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

DEFAULT_CLAUDE_PROJECTS_DIR = Path.home() / ".claude" / "projects"
DEFAULT_CLAUDE_SESSIONS_DIR = Path.home() / ".claude" / "sessions"

_SYSTEM_WRAPPER_RE = re.compile(
    r"<(?:system-reminder|command-message|command-name|command-args|local-command-stdout)[^>]*>.*?"
    r"</(?:system-reminder|command-message|command-name|command-args|local-command-stdout)>",
    re.DOTALL | re.IGNORECASE,
)


def snapshot_claude_session_files(projects_dir: Optional[str | Path] = None) -> frozenset[Path]:
    """Capture existing Claude JSONL files (e.g. before PTY launch) to avoid startup races."""
    root = (
        Path(projects_dir).expanduser()
        if projects_dir is not None
        else DEFAULT_CLAUDE_PROJECTS_DIR
    )
    if not root.is_dir():
        return frozenset()
    try:
        return frozenset(fp for fp in root.rglob("*.jsonl") if fp.is_file())
    except OSError:
        return frozenset()


def claude_session_id_for_pid(
    pid: Optional[int],
    *,
    sessions_dir: Optional[str | Path] = None,
    not_before: float = 0.0,
) -> Optional[str]:
    """Return the chat a running Claude process is on now, or None if it can't be told.

    Claude Code keeps `~/.claude/sessions/<pid>.json` up to date across `/resume` and `/clear`.
    A file last written before `not_before` belongs to an older process that had the same pid.
    """
    if not pid:
        return None
    root = Path(sessions_dir).expanduser() if sessions_dir is not None else DEFAULT_CLAUDE_SESSIONS_DIR
    fp = root / f"{int(pid)}.json"
    try:
        if fp.stat().st_mtime < not_before:
            return None
        data = json.loads(fp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    session_id = data.get("sessionId") if isinstance(data, dict) else None
    return (session_id.strip() or None) if isinstance(session_id, str) else None


def _record_epoch(entry: dict[str, Any]) -> Optional[float]:
    try:
        return datetime.fromisoformat(str(entry.get("timestamp")).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def extract_claude_assistant_text(entry: dict[str, Any]) -> tuple[str, str]:
    """
    Extract `(dedupe_id, assistant_text)` from a single Claude Code JSONL record.

    Returns `("", "")` for non-assistant records, sidechains, thinking blocks, or tool_use-only records.
    """
    if not isinstance(entry, dict):
        return "", ""
    if entry.get("isSidechain") is True:
        return "", ""

    rec_type = str(entry.get("type") or "").lower()
    message = entry.get("message")
    msg_role = ""
    content: Any = None
    msg_id = ""

    if isinstance(message, dict):
        msg_role = str(message.get("role") or "").lower()
        content = message.get("content")
        msg_id = str(message.get("id") or "")
    else:
        msg_role = str(entry.get("role") or "").lower()
        content = entry.get("content")

    is_assistant = rec_type == "assistant" or msg_role == "assistant"
    # Other record types can hold copies of old replies (e.g. `api-request-blob`)
    if not is_assistant or rec_type not in ("", "assistant", "message"):
        return "", ""

    texts: list[str] = []
    if isinstance(content, str):
        clean = content.strip()
        if clean:
            texts.append(clean)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                clean = block.strip()
                if clean:
                    texts.append(clean)
            elif isinstance(block, dict):
                btype = str(block.get("type") or "").lower()
                if btype == "text":
                    txt = str(block.get("text") or "").strip()
                    if txt:
                        texts.append(txt)

    if not texts:
        return "", ""

    combined = "\n".join(texts).strip()
    if not combined:
        return "", ""

    uuid_val = str(entry.get("uuid") or entry.get("id") or "")
    text_digest = hashlib.sha1(combined.encode("utf-8")).hexdigest()[:16]
    # Combine message/uuid identity with content hash so multi-block messages
    # (thinking first, text second) aren't dropped while duplicate replays are blocked.
    if msg_id:
        dedupe_id = f"msg:{msg_id}:{text_digest}"
    elif uuid_val:
        dedupe_id = f"uuid:{uuid_val}:{text_digest}"
    else:
        dedupe_id = f"hash:{text_digest}"
    return dedupe_id, combined


def extract_claude_user_prompt(entry: dict[str, Any]) -> str:
    """Return the raw human prompt text of a Claude Code `user` record (`""` for tool results/meta/sidechains)."""
    if not isinstance(entry, dict) or str(entry.get("type") or "").lower() != "user":
        return ""
    if (
        entry.get("isSidechain") is True
        or entry.get("isMeta") is True
        or entry.get("toolUseResult") is not None
    ):
        return ""
    message = entry.get("message")
    content = message.get("content") if isinstance(message, dict) else entry.get("content")
    raw_text = ""
    if isinstance(content, str):
        raw_text = content.strip()
    elif isinstance(content, list):
        # Tool-result turns can carry an accompanying `<system-reminder>` text block; ignore them
        has_tool_result = any(
            isinstance(block, dict) and str(block.get("type") or "").lower() == "tool_result"
            for block in content
        )
        texts = [
            str(block.get("text") or "").strip()
            for block in content
            if isinstance(block, dict) and str(block.get("type") or "").lower() == "text"
        ]
        cleaned_texts = [_SYSTEM_WRAPPER_RE.sub("", t).strip() for t in texts]
        non_empty = [t for t in cleaned_texts if t]
        if has_tool_result and not non_empty:
            return ""
        raw_text = "\n".join(non_empty).strip()
    if not raw_text:
        return ""
    return _SYSTEM_WRAPPER_RE.sub("", raw_text).strip()


def extract_claude_queued_prompt(entry: dict[str, Any]) -> str:
    """Return a prompt sent while Claude was busy, which is recorded as an attachment, not a `user` turn."""
    if not isinstance(entry, dict) or entry.get("type") != "attachment" or entry.get("isSidechain") is True:
        return ""
    attachment = entry.get("attachment")
    if not isinstance(attachment, dict) or attachment.get("type") != "queued_command":
        return ""
    prompt = attachment.get("prompt")
    if attachment.get("commandMode") != "prompt" or not isinstance(prompt, str):
        return ""
    return prompt.strip()


def is_claude_turn_end(entry: dict[str, Any]) -> bool:
    """True for records that close a Claude Code turn (final assistant text or `turn_duration` marker)."""
    if not isinstance(entry, dict):
        return False
    rec_type = str(entry.get("type") or "").lower()
    if rec_type == "system":
        return str(entry.get("subtype") or "") == "turn_duration"
    message = entry.get("message")
    if rec_type == "assistant" and isinstance(message, dict):
        return message.get("stop_reason") in ("end_turn", "stop_sequence")
    return False


class ClaudeTranscriptWatcher:
    """
    Tails `~/.claude/projects/**/*.jsonl` from EOF and emits new assistant replies cleanly
    without replaying pre-existing history or duplicating repeated lines.
    """

    def __init__(
        self,
        projects_dir: Optional[str | Path] = None,
        *,
        max_seen_ids: int = 1000,
        session_id: Optional[str] = None,
        new_sessions_only: bool = False,
        preexisting_files: Optional[Iterable[Path]] = None,
        live_session_id: Optional[Callable[[], Optional[str]]] = None,
        ignore_before: float = 0.0,
    ) -> None:
        self.projects_dir = (
            Path(projects_dir).expanduser()
            if projects_dir is not None
            else DEFAULT_CLAUDE_PROJECTS_DIR
        )
        self._offsets: dict[Path, int] = {}
        self._seen_order: deque[str] = deque()
        self._seen_set: set[str] = set()
        self._max_seen = max(50, int(max_seen_ids))
        # Scope: a pinned `--resume <id>` session file, or (new_sessions_only) the first
        # top-level session file created after startup. Neither set = every session file.
        self.session_id = (session_id or "").strip() or None
        self.new_sessions_only = bool(new_sessions_only)
        self._locked_file: Optional[Path] = None
        # `live_session_id` reports the chat Perla's own Claude process is on. Once known it wins
        # over the rules above. Records older than `_ignore_before` were not written for Perla.
        self._live_session_id = live_session_id
        self._live_id: Optional[str] = None
        self._ignore_before = float(ignore_before)
        self._last_checked_at = 0.0
        if preexisting_files is not None:
            self._preexisting: frozenset[Path] = frozenset(preexisting_files)
            # Only seek pre-existing sessions to EOF; brand-new sessions created after
            # PTY spawn (while STT/TTS was still loading) are tailed from byte 0.
            for fp in self._preexisting:
                if fp.is_file():
                    try:
                        self._offsets[fp] = fp.stat().st_size
                    except OSError:
                        pass
        else:
            self.seed_existing()
            self._preexisting = frozenset(self._offsets)

    def seed_existing(self) -> None:
        """Record EOF offsets for all existing JSONL files so old conversation history is skipped."""
        if not self.projects_dir.is_dir():
            return
        try:
            for fp in self.projects_dir.rglob("*.jsonl"):
                if fp.is_file():
                    try:
                        self._offsets[fp] = fp.stat().st_size
                    except OSError:
                        pass
        except OSError:
            pass

    def _accepts(self, fp: Path) -> bool:
        """Return True if `fp` belongs to the session(s) this watcher is scoped to."""
        if self._live_id is not None:
            return fp.parent.parent == self.projects_dir and fp.stem == self._live_id
        if self.session_id is None and not self.new_sessions_only:
            return True
        # Only top-level `<project>/<session>.jsonl` files; skip subagent transcripts
        if fp.parent.parent != self.projects_dir:
            return False
        if self.session_id is not None:
            return fp.stem == self.session_id
        if self._locked_file is not None:
            return fp == self._locked_file
        if fp in self._preexisting:
            return False
        self._locked_file = fp
        return True

    def _refresh_live_session(self) -> None:
        """Move to the chat Claude is on now; keep the current one if that can't be read."""
        if self._live_session_id is None:
            return
        checked_at = time.time()
        current = self._live_session_id()
        if current and current != self._live_id:
            if self._live_id is not None:
                # Until the last check this chat was not Perla's, so skip what it said before then
                self._ignore_before = max(self._ignore_before, self._last_checked_at)
            self._live_id = current
        self._last_checked_at = checked_at

    def _is_too_old(self, entry: dict[str, Any]) -> bool:
        if self._live_id is None:
            return False
        written_at = _record_epoch(entry)
        return written_at is not None and written_at < self._ignore_before

    def _remember_seen(self, key: str) -> bool:
        """Return True if `key` is new (and record it), False if already seen."""
        if key in self._seen_set:
            return False
        self._seen_set.add(key)
        self._seen_order.append(key)
        while len(self._seen_order) > self._max_seen:
            evicted = self._seen_order.popleft()
            self._seen_set.discard(evicted)
        return True

    def poll(self) -> list[str]:
        """Check all project JSONL files for newly appended assistant text responses."""
        return [text for _fp, _entry, text in self.poll_records() if text]

    def poll_records(self) -> list[tuple[Path, dict[str, Any], str]]:
        """
        Return every newly appended `(session_file, record, assistant_text)` triple.

        `assistant_text` is `""` for non-assistant records and already-seen duplicates, so callers
        can track user turns / `turn_duration` markers per session while still getting deduped replies.
        """
        if not self.projects_dir.is_dir():
            return []
        self._refresh_live_session()

        results: list[tuple[Path, dict[str, Any], str]] = []
        try:
            raw_candidates = [fp for fp in self.projects_dir.rglob("*.jsonl") if fp.is_file()]
        except OSError:
            return []

        def _mtime_desc(fp: Path) -> tuple[int, str]:
            try:
                return (-fp.stat().st_mtime_ns, str(fp))
            except OSError:
                return (0, str(fp))

        raw_candidates.sort(key=_mtime_desc)
        candidates = [fp for fp in raw_candidates if self._accepts(fp)]
        # Prune deleted session files so _offsets never grows unboundedly over long uptime.
        # Other chats keep their offset, so resuming one never re-reads its whole history.
        existing = set(raw_candidates)
        for stale in [p for p in self._offsets if p not in existing]:
            self._offsets.pop(stale, None)

        for fp in candidates:
            try:
                size = fp.stat().st_size
            except OSError:
                continue

            # Brand-new session files created after startup start from byte 0
            pos = self._offsets.get(fp, 0)
            if size < pos:
                pos = 0
            if size <= pos:
                self._offsets[fp] = size
                continue

            try:
                with open(fp, "rb") as f:
                    f.seek(pos)
                    while True:
                        raw_line = f.readline()
                        if not raw_line:
                            break
                        if not raw_line.endswith(b"\n"):
                            # Partial write in progress — leave offset before this line for next poll
                            break
                        pos = f.tell()
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(entry, dict) or self._is_too_old(entry):
                            continue
                        dedupe_id, text = extract_claude_assistant_text(entry)
                        if not (text and dedupe_id and self._remember_seen(dedupe_id)):
                            text = ""
                        results.append((fp, entry, text))
                    self._offsets[fp] = pos
            except OSError as exc:
                logger.debug("Claude JSONL read error (%s): %s", fp, exc)

        return results
