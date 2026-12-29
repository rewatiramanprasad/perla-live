"""Practice answers as local WAV files that only the owner can read. They are never uploaded.

`python -m perla.english.recordings` shows how many there are; `--delete-all` removes them.
"""

from __future__ import annotations

import argparse
import os
import re
import stat
import time
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

import numpy as np

DEFAULT_RECORDINGS_DIR = "~/.perla/english_practice"
CHECK_FOLDER = "stt_check"


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write mono int16 audio to a new file that only the owner can read."""
    folder = path.parent
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    if folder.is_symlink():
        raise OSError(f"Recordings folder is a symlink: {folder}")
    if os.name == "posix":
        os.chmod(folder, 0o700)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags, 0o600), "wb") as fh, wave.open(fh, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(np.asarray(audio, dtype=np.int16).tobytes())


class PracticeRecordings:
    def __init__(self, folder: str | Path, *, keep_days: float = 30, max_total_mb: float = 200) -> None:
        self.folder = Path(folder or DEFAULT_RECORDINGS_DIR).expanduser()
        self.keep_days = keep_days
        self.max_total_mb = max_total_mb

    def files(self) -> list[Path]:
        """Recordings, oldest first. A symlinked folder is never followed."""
        found: list[Path] = []
        for folder in (self.folder, self.folder / CHECK_FOLDER):
            if folder.is_symlink() or not folder.is_dir():
                break
            found += [p for p in folder.glob("*.wav") if stat.S_ISREG(p.lstat().st_mode)]
        return sorted(found, key=lambda p: p.stat().st_mtime)

    def save(self, audio: np.ndarray, sample_rate: int, name: str) -> Path:
        """Write mono int16 audio unchanged and return its path."""
        stem = f"{time.strftime('%Y%m%d-%H%M%S')}-{re.sub(r'[^A-Za-z0-9-]+', '-', name)}"
        for n in range(1000):
            path = self.folder / (f"{stem}-{n}.wav" if n else f"{stem}.wav")
            try:
                write_wav(path, audio, sample_rate)
                return path
            except FileExistsError:
                continue
        raise OSError(f"No free file name for {stem}")

    def prune(self) -> int:
        """Remove files older than `keep_days`, then the oldest ones until the folder fits its limit."""
        oldest_allowed = time.time() - self.keep_days * 86400
        limit = self.max_total_mb * 1024 * 1024
        files = self.files()
        total = sum(p.stat().st_size for p in files)
        removed = 0
        for path in files:
            info = path.stat()
            if info.st_mtime >= oldest_allowed and total <= limit:
                break
            path.unlink(missing_ok=True)
            total -= info.st_size
            removed += 1
        return removed

    def delete_all(self) -> int:
        files = self.files()
        for path in files:
            path.unlink(missing_ok=True)
        return len(files)


def main(argv: Optional[Sequence[str]] = None) -> int:
    from perla.config import load_config, resolve_default_config_path
    from perla.english.store import PracticeStore

    parser = argparse.ArgumentParser(prog="python -m perla.english.recordings", description=__doc__)
    parser.add_argument("--config", help="Path to config.yaml")
    parser.add_argument("--delete-all", action="store_true", help="Delete every practice recording")
    args = parser.parse_args(argv)
    config = load_config(args.config or str(resolve_default_config_path()))
    recordings = PracticeRecordings(config.english_practice.recordings_dir)
    if args.delete_all:
        count = recordings.delete_all()
        db_path = Path(config.mentor.db_path).expanduser()
        if db_path.is_file():
            PracticeStore(db_path).forget_audio()
        print(f"Deleted {count} practice recordings from {recordings.folder}")
    else:
        print(f"{len(recordings.files())} practice recordings in {recordings.folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
