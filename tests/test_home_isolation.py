"""Tests must never touch the developer's real home directory."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests import conftest


def test_home_is_a_sandbox_and_child_processes_inherit_it():
    assert Path.home().resolve() != conftest.REAL_HOME.resolve()
    child = subprocess.run(
        [sys.executable, "-c", "from pathlib import Path; print(Path.home())"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert Path(child.stdout.strip()) == Path.home()


def test_import_time_defaults_point_into_sandbox():
    from perla.audio.voiceprint import DEFAULT_VOICEPRINTS_DIR
    from perla.mentor.store import DEFAULT_MENTOR_DB_PATH

    for path in (DEFAULT_MENTOR_DB_PATH, DEFAULT_VOICEPRINTS_DIR):
        assert conftest.SANDBOX_HOME in path.parents
    assert Path(os.path.expanduser("~/.perla")).parent == conftest.SANDBOX_HOME


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_git_commands_in_tests_never_reach_the_repository_being_committed(tmp_path: Path):
    """In a linked worktree git tells its hooks GIT_DIR, and `git init` in a temp folder would then use it."""
    decoy, inner = tmp_path / "decoy", tmp_path / "inner"
    inner.mkdir()
    subprocess.run(["git", "init", "-q", str(decoy)], check=True)
    before = (decoy / ".git" / "config").read_text(encoding="utf-8")
    script = (
        "import subprocess, tests.conftest\n"
        "for args in (['init', '-q'], ['config', 'user.name', 'Leaked']):\n"
        f"    subprocess.run(['git', *args], cwd={str(inner)!r}, check=True)\n"
    )
    env = {**os.environ, "GIT_DIR": str(decoy / ".git"), "GIT_INDEX_FILE": str(decoy / ".git" / "index")}
    repo_root = Path(conftest.__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-c", script], cwd=repo_root, env=env, check=True, timeout=60)
    assert (decoy / ".git" / "config").read_text(encoding="utf-8") == before
    assert (inner / ".git" / "config").is_file()
