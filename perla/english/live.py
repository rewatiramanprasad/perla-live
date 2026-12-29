"""Runs an English practice session inside the live app.

The voice thread calls `listen_once` while practice is on, so practice owns the microphone and no wake word,
echo filter or normal command can swallow a short reply. One worker thread at a time asks the AI.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from perla.english import phrases
from perla.english.feedback import EVAL_TAG, tokens
from perla.english.recogniser import PracticeRecogniser, Transcript
from perla.english.recordings import PracticeRecordings
from perla.english.session import MIN_ANSWER_WORDS, Phase, PracticeSession
from perla.english.store import PracticeStore
from perla.utils.modes import parse_mode_command

if TYPE_CHECKING:
    from perla.live_pty import PerlaLivePTY

logger = logging.getLogger("perla_live")

MODE = "english"
REPLY_TIMEOUT_SECONDS = 90.0
_END_PHRASE_SILENCE = 1.0
_CONFIRM_SILENCE = 0.8
_FIX_SILENCE = 2.0
_SHORT_REPLY_MAX_SECONDS = 25.0
_HOW_TO_STOP = "Rokne ke liye 'stop practice' bolo"


class EnglishPractice:
    def __init__(self, app: PerlaLivePTY) -> None:
        self._app = app
        self._lock = threading.RLock()
        self.session: Optional[PracticeSession] = None
        self._store: Optional[PracticeStore] = None
        self._recogniser: Optional[PracticeRecogniser] = None
        self._previous_mode = "normal"
        self._clips: list[np.ndarray] = []
        self._quiet_since: Optional[float] = None
        self._reply_due = 0.0
        self._ai_cancel = threading.Event()
        # Ends the current recording because the session moved on without it
        self._moved_on = threading.Event()
        self._chat_reply_waiting = False

    @property
    def active(self) -> bool:
        return self.session is not None

    # -- commands -----------------------------------------------------------------------------------

    def handle_text(self, text: str) -> bool:
        """Handle a practice command heard or typed outside a session's own listening."""
        if phrases.is_start(text):
            self.start()
        elif phrases.is_delete_recordings(text):
            self._delete_recordings()
        elif phrases.is_stop(text) and self.active:
            self.stop("stopped")
        elif phrases.is_stop(text) and phrases.mentions_english(text):
            self._say("Abhi English practice nahi chal rahi.")
        else:
            return False
        return True

    def start(self) -> None:
        app = self._app
        cfg = app.config.english_practice
        if self.active:
            self._say(self.session.repeat() if self.session else "")
            return
        if not cfg.enabled:
            self._say("English practice config mein band hai.")
            return
        if app.is_standalone:
            self._say("English practice abhi sirf Claude ya AGY ke saath chalti hai.")
            return
        with self._lock:
            self._previous_mode = "normal" if app.modes.name in ("drill", MODE) else app.modes.name
            try:
                self._recogniser = PracticeRecogniser.from_engine(app.stt, cfg.recogniser)
                self._store = PracticeStore(self._db_path())
                self.session = PracticeSession(
                    self._store,
                    backend=app.backend,
                    recogniser=self._recogniser.name,
                    planning_seconds=cfg.planning_seconds,
                )
                self._clips = []
                self._chat_reply_waiting = False
                app.set_voice_mode(MODE, announce=False)
                self._say(self.session.opening())
            except Exception:
                logger.exception("English practice could not start")
                self._end("error")
        self._prune_recordings()

    def stop(self, reason: str, *, speak: bool = True) -> None:
        """End practice and go back to the mode it was started from. Safe to call at any time."""
        with self._lock:
            if self.active:
                self._app._drain_speak_queue()
                self._end(reason, speak=speak)

    def on_mode_request(self, mode_name: str) -> bool:
        """Called before every mode switch. True when practice handles it and nothing else is left to do."""
        wanted = (mode_name or "").strip().lower()
        if wanted == MODE and not self.active:
            self.start()
            return True
        if wanted != MODE and self.active:
            self._previous_mode = ""  # the caller is about to set the mode
            self.stop("mode_changed", speak=False)
        return False

    def _end(self, reason: str, *, speak: bool = True) -> None:
        app, session = self._app, self.session
        self.session = None
        self._ai_cancel.set()
        self._moved_on.set()
        self._clips = []
        said = "Practice mein dikkat aa gayi, isliye band kar di."
        try:
            if session is not None:
                said = session.close(reason) or said
        finally:
            if app.modes.name == MODE and self._previous_mode:
                try:
                    app.set_voice_mode(self._previous_mode, announce=False)
                except Exception:
                    logger.exception("Could not restore %s mode after practice", self._previous_mode)
                    app.modes.set_mode("normal")
        if self._chat_reply_waiting:
            said += " Is beech main chat mein naya jawab aaya hai."
        if speak:
            self._say(said)

    def _db_path(self) -> Any:
        mentor = self._app.mentor
        return mentor.store.db_path if mentor is not None else self._app.config.mentor.db_path

    def _recordings(self) -> PracticeRecordings:
        cfg = self._app.config.english_practice
        return PracticeRecordings(cfg.recordings_dir, keep_days=cfg.keep_days, max_total_mb=cfg.max_total_mb)

    def _prune_recordings(self) -> None:
        try:
            self._recordings().prune()
        except OSError as exc:
            logger.warning("Old practice recordings could not be removed: %s", exc)

    def _delete_recordings(self) -> None:
        try:
            count = self._recordings().delete_all()
            (self._store or PracticeStore(self._db_path())).forget_audio()
        except OSError as exc:
            logger.warning("Practice recordings could not be deleted: %s", exc)
            self._say("Practice recordings delete nahi ho payi.")
            return
        self._say(f"{count} practice recording delete kar di.")

    def _say(self, text: str) -> None:
        self._quiet_since = None  # silence is counted from when Perla has finished speaking
        if text and not self._app._muted_event.is_set():
            self._app._enqueue_speech(text, record_latency=False)

    # -- listening (voice thread) -------------------------------------------------------------------

    def listen_once(self) -> bool:
        """Do one step of a running session. False when practice is off."""
        if not self.active:
            return False
        try:
            self._listen()
        except Exception:
            logger.exception("English practice stopped after an error")
            self.stop("error")
        return True

    def _listen(self) -> None:
        app = self._app
        app._follow_up_event.clear()
        if app._is_speaking.is_set() or not app._speak_queue.empty():
            self._quiet_since = None
            time.sleep(0.02)
            return
        if self._quiet_since is None:
            # Speech that just left the queue is marked as speaking a moment later, so look once more
            self._quiet_since = time.monotonic()
            time.sleep(0.05)
            return
        with self._lock:
            session = self.session
            if session is None:
                return
            if app.modes.name != MODE:
                self.stop("mode_changed", speak=False)
                return
            phase = session.phase
            self._moved_on.clear()
            now = time.monotonic()
            if phase is Phase.EVALUATING:
                wait = self._reply_due - now
                if wait <= 0:
                    self._ai_cancel.set()
                    self._after(session.hear_feedback(session.turn_id, None))
                    return
            else:
                wait = session.silence_limit - (now - (self._quiet_since or now))
                if wait <= 0:
                    self._after(session.hear_silence())
                    return
        interrupted_perla = bool(app._barge_in_audio)
        audio, released = self._record(session, phase, max(wait, 0.2))
        if audio is not None and not app._muted_event.is_set():
            self._heard(phase, audio, released=released, interrupted_perla=interrupted_perla)

    def _record(self, session: PracticeSession, phase: Phase, wait: float) -> tuple[Optional[np.ndarray], bool]:
        """Record one utterance. Also returns True when a push-to-talk release ended it."""
        app = self._app
        cfg = app.config.english_practice
        answering = phase is Phase.ANSWER
        if answering:
            end_silence, longest = cfg.end_silence_seconds, cfg.max_answer_seconds
            hud = ("listening", f"English Practice · {session.label}", session.question)
        elif phase is Phase.EVALUATING:
            end_silence, longest = _CONFIRM_SILENCE, _SHORT_REPLY_MAX_SECONDS
            hud = ("processing", "English Practice · Feedback...", _HOW_TO_STOP)
        else:
            end_silence = _FIX_SILENCE if phase is Phase.FIX else _CONFIRM_SILENCE
            longest = _SHORT_REPLY_MAX_SECONDS
            subtitle = "Sahi karke bolo" if phase is Phase.FIX else "Sahi suna? Haan ya nahi"
            hud = ("listening", "English Practice", subtitle)

        app._ptt_event.clear()
        app._barge_in_event.clear()
        with app._ptt_hold_lock:
            holding = app._ptt_hold_active.is_set() or app._ptt_hold_finish_event.is_set()
        first_words, app._barge_in_audio = app._barge_in_audio, None
        if not app.capture.is_running:
            app._restart_capture_safely(reason="practice")
        if app._speaker_muted_event.is_set() and phase is not Phase.EVALUATING:
            hud = (*hud[:2], app._last_spoken_text or hud[2])  # it was not heard, so keep it readable
        app._hud(*hud)

        started = released = False

        def _finished(partial: str, silence: float) -> bool:
            nonlocal started, released
            if not started:
                # Keys pressed before the first word do not end the answer
                started = True
                app._ptt_event.clear()
            released = app._ptt_hold_finish_event.is_set() or (
                app._ptt_event.is_set() and not app._ptt_hold_active.is_set()
            )
            if released or app._ptt_hold_active.is_set():
                return released
            if answering and silence >= _END_PHRASE_SILENCE and _is_closing(partial):
                return True
            return silence >= end_silence

        audio = app._record_utterance(
            wait_timeout=wait,
            silence_duration=end_silence,
            initial_chunks=first_words,
            stop_recording_event=self._moved_on,
            hud_title=hud[1],
            hold_to_talk=holding,
            max_hold_seconds=longest,
            max_seconds=longest,
            end_check=_finished,
        )
        if released:
            with app._ptt_hold_lock:
                app._ptt_event.clear()
                if not app._ptt_hold_active.is_set():
                    app._ptt_hold_finish_event.clear()
        return audio, released or holding

    def _heard(self, phase: Phase, audio: np.ndarray, *, released: bool, interrupted_perla: bool) -> None:
        app = self._app
        sample_rate = app.config.audio.sample_rate
        if self._recogniser is None:
            return
        if phase is Phase.ANSWER:
            app._hud("processing", "English Practice", "Sun liya...")
        heard, closed = self._transcribe(self._recogniser, phase, audio, sample_rate)
        text, called_perla = phrases.strip_wake(heard.text)
        with self._lock:
            session = self.session
            if session is None or self._command(text) or session.phase is not phase:
                return
            if called_perla and not _fits(phase, text):
                self._say(f"Abhi English practice chal rahi hai. {_HOW_TO_STOP}.")
            elif phase is Phase.ANSWER:
                self._answered(session, audio, text, complete=heard.complete, released=released, closed=closed)
            elif phase is not Phase.EVALUATING and text:
                said, own_words = tokens(text), tokens(app._last_spoken_text or "")
                echo = interrupted_perla and len(said) > 1 and all(w in own_words for w in said)
                if phase is Phase.CONFIRM or not echo:
                    self._after(session.hear_reply("" if echo else text))

    @staticmethod
    def _transcribe(
        recogniser: PracticeRecogniser, phase: Phase, audio: np.ndarray, sample_rate: int
    ) -> tuple[Transcript, bool]:
        """Text of an utterance, and whether it ended with "that's my answer" (which is cut off)."""
        if phase in (Phase.CONFIRM, Phase.EVALUATING):
            return recogniser.transcribe(audio, sample_rate, reply=True), False
        command, start = recogniser.last_words(audio, sample_rate)
        alone = start == 0
        if phrases.is_stop(command, in_practice=alone) or (alone and phrases.is_repeat(command)):
            return Transcript(command), False
        if phrases.split_done(command) != ("", True):
            return recogniser.transcribe(audio, sample_rate), False
        return (Transcript("") if alone else recogniser.transcribe(audio[:start], sample_rate)), True

    def _command(self, text: str) -> bool:
        """Handle an utterance that is about the session rather than part of it."""
        mode = parse_mode_command(text)[0] if len(phrases.words(text)) <= 6 else None
        if phrases.is_stop(text, in_practice=True):
            self.stop("stopped")
        elif phrases.is_delete_recordings(text):
            self._delete_recordings()
        elif phrases.is_repeat(text) or phrases.is_start(text):
            self._say(self.session.repeat() if self.session else "")
        elif mode is not None:
            self._app.set_voice_mode(mode)
        else:
            return False
        return True

    def _answered(
        self,
        session: PracticeSession,
        audio: np.ndarray,
        text: str,
        *,
        complete: bool,
        released: bool,
        closed: bool,
    ) -> None:
        cfg = self._app.config.english_practice
        spoken_seconds = len(audio) / self._app.config.audio.sample_rate
        if not text and not closed:
            if released or spoken_seconds > cfg.end_silence_seconds + 3:
                self._say("Mujhe saaf sunai nahi diya. Dobara bolo.")
            return
        self._clips.append(audio)
        finished = released or closed or spoken_seconds >= cfg.max_answer_seconds - 1
        said = session.hear_answer(text, finished=finished)
        if session.phase is Phase.EVALUATING:
            self._save_audio(session)
            if not complete:
                said = "Jawab ka ek hissa saaf sunai nahi diya, baaki par feedback deti hoon."
            self._ask_ai(session.turn_id, session.brief)
        self._after(said)

    def _save_audio(self, session: PracticeSession) -> None:
        app, clips = self._app, self._clips
        self._clips = []
        if not app.config.english_practice.save_audio or not clips or self._store is None:
            return
        try:
            path = self._recordings().save(np.concatenate(clips), app.config.audio.sample_rate, session.turn_id)
            self._store.set_audio_path(session.attempt_id, path)
        except OSError as exc:
            logger.warning("Practice audio could not be saved: %s", exc)
        self._prune_recordings()

    def _after(self, said: str) -> None:
        """Say what the session answered, and leave the mode when that was the end."""
        session = self.session
        if session is not None and session.phase is Phase.DONE:
            self._end("completed", speak=False)
        self._say(said)

    # -- feedback from the AI -----------------------------------------------------------------------

    def _ask_ai(self, turn_id: str, brief: str) -> None:
        self._ai_cancel = threading.Event()
        self._reply_due = time.monotonic() + REPLY_TIMEOUT_SECONDS
        worker = threading.Thread(
            target=self._ai_worker,
            args=(turn_id, brief, self._ai_cancel),
            name="perla-english-feedback",
            daemon=True,
        )
        self._app._register_worker_thread(worker).start()

    def _brain(self) -> Optional[Any]:
        """The same choice study turns make: pinned study chat, then the fast voice chat."""
        app = self._app
        study_chat = app._resolve_pinned_study_session_id()
        if study_chat and app._should_use_study_voice_brain():
            return app._get_or_create_study_voice_brain(study_chat)
        return app._get_or_create_fast_voice_brain() if app._should_use_fast_voice_brain() else None

    def _ai_worker(self, turn_id: str, brief: str, cancel: threading.Event) -> None:
        app = self._app
        try:
            brain = self._brain()
            if brain is not None:
                res = brain.stream_turn(brief, voice_mode=MODE, cancel_event=cancel, include_system_hint=False)
                if res.ok and (res.text or "").strip():
                    self.on_reply(turn_id, res.text)
                    return
        except Exception as exc:
            logger.warning("Practice feedback chat failed: %s", exc)
        if cancel.is_set():
            return
        try:
            if app._has_active_pty():
                logger.info("Practice feedback goes to the main chat")
                app._dispatch_to_pty(brief)
                return
        except Exception as exc:
            logger.warning("Practice feedback could not be sent to the main chat: %s", exc)
        self.on_reply(turn_id, None)

    def on_reply(self, turn_id: str, raw: Optional[str]) -> None:
        with self._lock:
            session = self.session
            if session is None or session.phase is not Phase.EVALUATING or session.turn_id != turn_id:
                return
            try:
                self._after(session.hear_feedback(turn_id, raw))
            except Exception:
                logger.exception("Practice feedback could not be used")
                self.stop("error")
            self._moved_on.set()

    def on_chat_reply(self, turn_id: Optional[str], content: str, *, is_final: bool) -> bool:
        """Take a reply from the main chat. False when it has nothing to do with practice.

        `turn_id` is set for replies to a practice turn. Those are never read out raw, even after practice
        has ended. Any other reply would talk over the learner, so it stays in the chat until the end.
        """
        if turn_id is None and not self.active:
            return False
        self._app._cancel_backchannel()
        self._app._clear_inflight_query()
        if turn_id is None:
            self._chat_reply_waiting = True
        elif is_final or EVAL_TAG in content.upper():
            self.on_reply(turn_id, content)
        return True


def _fits(phase: Phase, text: str) -> bool:
    """Whether words said after "Hey Perla" still answer what was asked, rather than being a new command."""
    if phase is Phase.ANSWER:
        return len(phrases.words(text)) >= MIN_ANSWER_WORDS
    if phase is Phase.CONFIRM:
        return phrases.parse_yes_no(text) is not None
    return phase is Phase.FIX and bool(text)


def _is_closing(partial: str) -> bool:
    return (
        phrases.split_done(partial)[1]
        or phrases.is_stop(partial, in_practice=True)
        or phrases.is_repeat(partial)
    )
