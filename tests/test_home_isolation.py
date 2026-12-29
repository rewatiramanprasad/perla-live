"""Tests must never touch the developer's real home directory."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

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
