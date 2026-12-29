"""Which recogniser writes down what was really said, mistakes included?

A recogniser that quietly repairs "Where you work?" hides the mistake from English practice. This check has 40
short sentences, half of them with one planned mistake, and counts per error type how many each one kept.

    python -m perla.english.stt_check --list            show the sentences
    python -m perla.english.stt_check --record          read them aloud, then see the table
    python -m perla.english.stt_check --wav-dir DIR     use 01.wav to 40.wav from a folder

The microphone is only used with --record. Models that are not on this Mac are skipped, never downloaded.
"""

from __future__ import annotations

import argparse
import sys
import wave
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from perla.english.feedback import tokens
from perla.english.recogniser import PracticeRecogniser
from perla.english.recordings import CHECK_FOLDER, PracticeRecordings, write_wav

ERROR_TYPES = ("missing_do", "missing_article", "missing_plural", "wrong_tense")

# (with the mistake, correct)
_PAIRS: dict[str, tuple[tuple[str, str], ...]] = {
    "missing_do": (
        ("Where you work these days?", "Where do you work these days?"),
        ("What she want from the team?", "What does she want from the team?"),
        ("When you join the company?", "When did you join the company?"),
        ("How much it cost last year?", "How much did it cost last year?"),
        ("Why they need more time?", "Why do they need more time?"),
    ),
    "missing_article": (
        ("I am working as engineer.", "I am working as an engineer."),
        ("She sent me report yesterday.", "She sent me the report yesterday."),
        ("We need new plan for this.", "We need a new plan for this."),
        ("He is best person for this job.", "He is the best person for this job."),
        ("I had meeting in the morning.", "I had a meeting in the morning."),
    ),
    "missing_plural": (
        ("I fixed three bug last week.", "I fixed three bugs last week."),
        ("There are many reason for this.", "There are many reasons for this."),
        ("We tested it on two phone.", "We tested it on two phones."),
        ("She has five year of experience.", "She has five years of experience."),
        ("All my friend live in this city.", "All my friends live in this city."),
    ),
    "wrong_tense": (
        ("Yesterday I go to the office.", "Yesterday I went to the office."),
        ("Last year we build a new app.", "Last year we built a new app."),
        ("Last night she call me twice.", "Last night she called me twice."),
        ("Two days ago he send the email.", "Two days ago he sent the email."),
        ("Last month I finish the course.", "Last month I finished the course."),
    ),
}


@dataclass(frozen=True)
class CheckSentence:
    text: str
    other: str  # the same sentence with (or without) the mistake
    error_type: str
    has_error: bool


def _sentences() -> tuple[CheckSentence, ...]:
    """Mix types and keep the two versions of a sentence 20 apart, so nobody reads them as a pair."""
    pairs = [(kind, _PAIRS[kind][i]) for i in range(5) for kind in ERROR_TYPES]
    out = []
    for second_half in (False, True):
        for i, (kind, (wrong, right)) in enumerate(pairs):
            has_error = (i % 2 == 0) != second_half
            text, other = (wrong, right) if has_error else (right, wrong)
            out.append(CheckSentence(text, other, kind, has_error))
    return tuple(out)


SENTENCES = _sentences()
Recognise = Callable[[np.ndarray, int], str]


def _word_changes(a: Sequence[str], b: Sequence[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def judge(heard: str, spoken: str, other: str) -> str:
    """"kept" if the transcript is closer to what was spoken, "repaired" if closer to the other version."""
    said = tokens(heard)
    to_spoken, to_other = _word_changes(said, tokens(spoken)), _word_changes(said, tokens(other))
    if to_spoken == to_other or min(to_spoken, to_other) > len(tokens(spoken)) / 2:
        return "unclear"
    return "kept" if to_spoken < to_other else "repaired"


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read 16-bit WAV as mono."""
    with wave.open(str(path), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise ValueError(f"{path.name}: only 16-bit WAV files are supported")
        audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        if wf.getnchannels() > 1:
            audio = audio.reshape(-1, wf.getnchannels()).mean(axis=1).astype(np.int16)
        rate = wf.getframerate()
    if rate != 16000:
        length = int(len(audio) * 16000 / rate)
        audio = np.interp(np.linspace(0, len(audio) - 1, length), np.arange(len(audio)), audio).astype(np.int16)
    return audio, 16000


def _record_clip(sample_rate: int, wait: Callable[[], Any]) -> np.ndarray:
    import sounddevice as sd

    chunks: list[np.ndarray] = []

    def _keep(data: np.ndarray, *_: Any) -> None:
        chunks.append(data[:, 0].copy())

    with sd.InputStream(samplerate=sample_rate, channels=1, dtype="int16", callback=_keep):
        wait()
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)


def record_all(
    folder: Path,
    sample_rate: int = 16000,
    *,
    ask: Callable[[str], str] = input,
    record: Callable[[int, Callable[[], Any]], np.ndarray] = _record_clip,
) -> int:
    """Record every sentence that has no file yet. Returns how many were recorded."""
    done = 0
    for n, sentence in enumerate(SENTENCES, 1):
        path = folder / f"{n:02d}.wav"
        if path.exists():
            continue
        if ask(f'\n{n}/40  Read exactly this: "{sentence.text}"\n  Enter = start, q = stop here: ').strip().lower() == "q":
            break
        write_wav(path, record(sample_rate, lambda: ask("  Recording. Enter = finished: ")), sample_rate)
        done += 1
    return done


def available_recognisers(config: Any) -> dict[str, Recognise]:
    """Recognisers that already work on this Mac, set up exactly as in practice."""
    from perla.stt.apple_speech import AppleSpeechSTTEngine
    from perla.stt.whisper_mlx import WhisperMLXEngine

    if sys.platform != "darwin":
        return {}
    engines: dict[str, PracticeRecogniser] = {}
    for model in dict.fromkeys((config.stt.model, config.stt.wake_model)):
        local = WhisperMLXEngine._resolve_local_model(model) if model else ""
        if local and Path(local).exists():
            engines[Path(model).name] = PracticeRecogniser.from_engine(WhisperMLXEngine(model=local))
    apple = AppleSpeechSTTEngine(locale=config.stt.apple_locale)
    if apple.is_available:
        engines["apple"] = PracticeRecogniser.from_engine(apple, "apple")
    return {name: lambda audio, sr, r=r: r.transcribe(audio, sr).text for name, r in engines.items()}


def _check(folder: Path, recognisers: dict[str, Recognise], *, details: bool) -> int:
    clips = {}
    for n, sentence in enumerate(SENTENCES, 1):
        path = folder / f"{n:02d}.wav"
        if path.is_file():
            clips[n] = (sentence, *read_wav(path))
    if not clips:
        print(f"No files named 01.wav to 40.wav in {folder}")
        return 1
    if not recognisers:
        print("No recogniser is available on this machine.")
        return 1

    counts: dict[str, dict[str, Counter[str]]] = {}
    for name, recognise in recognisers.items():
        result: dict[str, Counter[str]] = {kind: Counter() for kind in (*ERROR_TYPES, "correct")}
        try:
            for n, (sentence, audio, rate) in clips.items():
                heard = recognise(audio, rate)
                verdict = judge(heard, sentence.text, sentence.other)
                result[sentence.error_type if sentence.has_error else "correct"][verdict] += 1
                if details:
                    print(f'{name}  {n:02d}  {verdict:<8}  said "{sentence.text}"  heard "{heard}"')
        except Exception as exc:
            print(f"{name} could not be checked: {exc}")
            continue
        counts[name] = result
    if not counts:
        return 1

    print(f"\n{len(clips)} of {len(SENTENCES)} sentences checked. Kept = written down as spoken.\n")
    print("Error type".ljust(18) + "".join(name.ljust(40) for name in counts))
    for kind in (*ERROR_TYPES, "correct"):
        cells = []
        for result in counts.values():
            c = result[kind]
            cells.append(f"{c['kept']}/{sum(c.values())} ({c['repaired']} repaired, {c['unclear']} unclear)".ljust(40))
        print(kind.ljust(18) + "".join(cells).rstrip())
    print("\nThe best recogniser for practice repairs the least. Set it in config.yaml: english_practice.recogniser")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    from perla.config import load_config, resolve_default_config_path

    parser = argparse.ArgumentParser(
        prog="python -m perla.english.stt_check",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", help="Path to config.yaml")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--list", action="store_true", help="Show the 40 sentences")
    source.add_argument("--record", action="store_true", help="Record the sentences with the microphone")
    source.add_argument("--wav-dir", type=Path, help="Folder with 01.wav to 40.wav")
    parser.add_argument("--details", action="store_true", help="Also print every transcript")
    args = parser.parse_args(argv)

    if args.list:
        for n, sentence in enumerate(SENTENCES, 1):
            print(f"{n:02d}  {sentence.text}{f'   [{sentence.error_type}]' if sentence.has_error else ''}")
        return 0
    if not args.record and args.wav_dir is None:
        parser.print_help()
        return 1

    config = load_config(args.config or str(resolve_default_config_path()))
    folder = args.wav_dir
    if args.record:
        folder = PracticeRecordings(config.english_practice.recordings_dir).folder / CHECK_FOLDER
        print(f"Recordings stay on this Mac, in {folder}")
        record_all(folder)
    return _check(folder.expanduser(), available_recognisers(config), details=args.details)


if __name__ == "__main__":
    raise SystemExit(main())
