"""Only one Perla process speaks at a time, and nobody is ever silenced by a lock."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import perla.live_pty as live_pty
import perla.ui.guided_tour as guided_tour
from perla.audio.speaker_lock import SpeakerLock
from perla.ui.guided_tour import GuidedTeachingRunner
from tests.test_reply_voice import ONE, THREE, TWO, _Rig, rig  # noqa: F401 - fixture

HOLDER = """
    import sys, time
    from pathlib import Path
    from perla.audio.speaker_lock import SpeakerLock
    lock = SpeakerLock(Path(sys.argv[1]))
    assert lock.acquire("test")
    print("speaking", flush=True)
    time.sleep(60)
"""


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "speaker.lock"


@pytest.fixture
def other_process(path: Path):
    """A second, real process that is speaking right now."""
    proc = subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(HOLDER), str(path)], stdout=subprocess.PIPE, text=True
    )
    assert proc.stdout is not None and proc.stdout.readline().strip() == "speaking"
    yield proc
    proc.kill()
    proc.wait(timeout=5)
    proc.stdout.close()


class TestSpeakerLock:
    def test_second_process_has_to_wait(self, path: Path, other_process: Any) -> None:
        started = time.monotonic()
        assert SpeakerLock(path, max_wait=0.4).acquire("me") is False
        assert 0.35 <= time.monotonic() - started < 2.0

    def test_lock_is_free_as_soon_as_its_holder_is_killed(self, path: Path, other_process: Any) -> None:
        mine = SpeakerLock(path, max_wait=10.0)
        threading.Timer(0.2, other_process.kill).start()
        started = time.monotonic()
        assert mine.acquire("me") is True
        assert time.monotonic() - started < 5.0
        mine.release("me")

    def test_stuck_holder_costs_the_full_wait_only_once(self, path: Path, other_process: Any) -> None:
        mine = SpeakerLock(path, max_wait=1.0)
        assert mine.acquire("me") is False
        started = time.monotonic()
        assert mine.acquire("me") is False
        assert time.monotonic() - started < 0.9

    def test_stopping_perla_ends_the_wait_at_once(self, path: Path, other_process: Any) -> None:
        stop = threading.Event()
        threading.Timer(0.1, stop.set).start()
        started = time.monotonic()
        assert SpeakerLock(path, max_wait=30.0).acquire("me", stop.is_set) is False
        assert time.monotonic() - started < 2.0

    def test_a_program_started_while_speaking_does_not_keep_the_lock(self, path: Path) -> None:
        first = SpeakerLock(path)
        assert first.acquire("me")
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], close_fds=False)
        try:
            first.release("me")
            assert SpeakerLock(path, max_wait=0.3).acquire("other") is True
        finally:
            child.kill()
            child.wait(timeout=5)

    def test_two_speakers_in_one_process_share_it(self, path: Path) -> None:
        lock, other = SpeakerLock(path), SpeakerLock(path, max_wait=0.1)
        assert lock.acquire("reply") and lock.acquire("lesson")
        lock.release("reply")
        assert other.acquire("x") is False
        lock.release("lesson")
        lock.release("lesson")
        assert other.acquire("x") is True

    def test_holder_knows_that_somebody_waits(self, path: Path) -> None:
        holder, waiter = SpeakerLock(path), SpeakerLock(path, max_wait=10.0)
        assert holder.acquire("a")
        assert holder.wanted() is False
        thread = threading.Thread(target=waiter.acquire, args=("b",))
        thread.start()
        deadline = time.monotonic() + 5.0
        while not holder.wanted() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert holder.wanted() is True
        holder.release("a")
        thread.join(timeout=5.0)
        assert waiter.wanted() is False
        waiter.release("b")

    def test_unusable_folder_never_stops_speech(self, tmp_path: Path) -> None:
        (tmp_path / "file").write_text("not a folder")
        lock = SpeakerLock(tmp_path / "file" / "speaker.lock", max_wait=5.0)
        started = time.monotonic()
        with lock.held("me") as got_it:
            assert got_it is False
        assert lock.wanted() is False
        assert time.monotonic() - started < 1.0


class TestPerlaAndTheLesson:
    @pytest.fixture
    def lock(self, path: Path, monkeypatch: pytest.MonkeyPatch) -> SpeakerLock:
        """The lock this process uses; `other_process` holds the same one."""
        lock = SpeakerLock(path, max_wait=0.6)
        monkeypatch.setattr(live_pty, "SPEAKER", lock)
        monkeypatch.setattr(guided_tour, "SPEAKER", lock)
        return lock

    @pytest.mark.parametrize("route", ["message", "stream"])
    def test_reply_waits_for_the_other_process(
        self, rig: _Rig, lock: SpeakerLock, other_process: Any, route: str  # noqa: F811
    ) -> None:
        lock._max_wait = 20.0
        killed: list[int] = []

        def _end() -> None:
            killed.append(len(rig.words))
            other_process.kill()

        threading.Timer(0.6, _end).start()
        getattr(rig, route)(ONE, TWO)
        assert killed == [0], "Perla spoke over the other process"
        assert rig.words == f"{ONE} {TWO}".split()

    @pytest.mark.parametrize("route", ["message", "stream"])
    def test_reply_is_spoken_even_if_the_other_process_never_stops(
        self, rig: _Rig, lock: SpeakerLock, other_process: Any, route: str  # noqa: F811
    ) -> None:
        getattr(rig, route)(ONE, TWO)
        assert rig.words == f"{ONE} {TWO}".split()

    @pytest.mark.parametrize("route", ["message", "stream"])
    def test_lock_is_free_after_a_reply_even_when_it_was_interrupted(
        self, rig: _Rig, lock: SpeakerLock, path: Path, route: str  # noqa: F811
    ) -> None:
        rig.ears.on_word = lambda word: rig.app.trigger_barge_in() if word == "loop" else None
        getattr(rig, route)(ONE, TWO)
        assert rig.words == ["Pehle", "hum", "loop"]
        assert SpeakerLock(path, max_wait=0.0).acquire("other") is True

    def test_reply_hands_over_to_a_waiting_lesson_after_the_sentence(
        self, rig: _Rig, lock: SpeakerLock, path: Path  # noqa: F811
    ) -> None:
        lesson = SpeakerLock(path, max_wait=20.0)
        rig.app._is_external_guided_tour_active = lambda *_a, **_kw: bool(rig.words)  # type: ignore[method-assign]
        said_before_lesson: list[int] = []

        def _lesson() -> None:
            lesson.acquire("lesson")
            said_before_lesson.append(len(rig.words))
            lesson.release("lesson")

        thread = threading.Thread(target=_lesson)

        def _on_word(word: str) -> None:
            if word == "Pehle":
                thread.start()
                while not lock.wanted():
                    time.sleep(0.01)

        rig.ears.on_word = _on_word
        rig.message(ONE, TWO, THREE)
        thread.join(timeout=10.0)
        assert rig.words == ONE.split()
        assert said_before_lesson == [len(ONE.split())]
        assert any(args[0] == "action" and TWO in args[-1] and THREE in args[-1] for args in rig.shown)

    def test_lesson_step_waits_for_perla(self, lock: SpeakerLock, other_process: Any) -> None:
        lock._max_wait = 20.0
        spoke_at: list[float] = []

        class _Say:
            def speak(self, _text: str, *, cancel_event: Any = None) -> bool:
                spoke_at.append(time.monotonic())
                return True

        class _Pointer:
            def __getattr__(self, _name: str) -> Any:
                return lambda *_a, **_kw: True

        runner = GuidedTeachingRunner(pointer=_Pointer(), tts_engine=_Say(), playback=None)
        ended: list[float] = []

        def _end() -> None:
            ended.append(time.monotonic())
            other_process.kill()

        threading.Timer(0.5, _end).start()
        assert runner._dispatch_tts_playback("Yahan dekho.", step_cancel=threading.Event()) is True
        assert spoke_at and ended and spoke_at[0] >= ended[0]
        assert lock._handle is None, "the lesson must give the lock back"
