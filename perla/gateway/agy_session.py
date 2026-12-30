"""Find which chat a running `agy` process is on (`~/.gemini/antigravity-cli/brain/<id>/`)."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_BRAIN_CHAT_RE = re.compile(r"/antigravity-cli/brain/([^/\n]+)")


def agy_brain_dir() -> Path:
    return Path.home() / ".gemini/antigravity-cli/brain"


def agy_transcript_path(conversation_id: str) -> Path:
    return agy_brain_dir() / conversation_id / ".system_generated/logs/transcript.jsonl"


def _open_paths(pid: int) -> str:
    """Return the paths a process has open, one per line (empty if it can't be inspected)."""
    proc_fds = Path(f"/proc/{pid}/fd")
    try:
        if proc_fds.is_dir():
            return "\n".join(os.readlink(fd) for fd in proc_fds.iterdir() if fd.is_symlink())
        lsof = shutil.which("lsof") or "/usr/sbin/lsof"
        cmd = [lsof, "-nP", "-a", "-p", str(pid), "-d", "0-9999", "-Fn"]
        return subprocess.run(
            cmd, capture_output=True, text=True, errors="replace", timeout=2.0, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Could not inspect agy process %s: %s", pid, exc)
        return ""


def _last_used(conversation_id: str) -> float:
    try:
        return agy_transcript_path(conversation_id).stat().st_mtime
    except OSError:
        return 0.0


def agy_conversation_id_for_pid(pid: Optional[int], *, current: Optional[str] = None) -> Optional[str]:
    """Return the chat a running `agy` process is on now, or None if it can't be told.

    `agy` keeps its chat's folder open and lets go of it when the user resumes another one.
    If several are open, `current` wins, so a helper agent's chat never takes over.
    """
    if not pid:
        return None
    chats = set(_BRAIN_CHAT_RE.findall(_open_paths(int(pid))))
    if not chats:
        return None
    return current if current in chats else max(chats, key=_last_used)


def _created_epoch(entry: Any) -> Optional[float]:
    try:
        return datetime.fromisoformat(entry["created_at"].replace("Z", "+00:00")).timestamp()
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def agy_offset_since(transcript: Path, since: float) -> int:
    """Return the byte offset of the first record created at or after `since`, else the end."""
    offset = 0
    cutoff = int(since)  # `created_at` has whole seconds only
    try:
        with open(transcript, "rb") as f:
            for raw_line in f:
                if not raw_line.endswith(b"\n"):
                    break
                try:
                    created = _created_epoch(json.loads(raw_line))
                except ValueError:
                    created = None
                if created is not None and created >= cutoff:
                    break
                offset += len(raw_line)
    except OSError:
        return offset
    return offset


def agy_last_prompt(transcript: Path, end: int) -> str:
    """Return the last thing the user asked before byte `end`, or "" if there is nothing."""
    prompt = ""
    try:
        with open(transcript, "rb") as f:
            for raw_line in f.read(max(0, end)).splitlines():
                if b"USER_INPUT" not in raw_line:
                    continue
                try:
                    entry = json.loads(raw_line)
                except ValueError:
                    continue
                if isinstance(entry, dict) and entry.get("type") == "USER_INPUT":
                    prompt = str(entry.get("content") or "")
    except OSError:
        return prompt
    return prompt
