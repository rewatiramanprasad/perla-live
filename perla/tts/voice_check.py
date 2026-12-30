"""Make a fixed set of Hinglish sentences with a voice and time them. It never plays a sound.

    python -m perla.tts.voice_check                       the voice from your settings
    python -m perla.tts.voice_check --engine qwen3 --out ~/Desktop/voice-check
    python -m perla.tts.voice_check --only 1,5,12

`--out` keeps the clips as numbered WAV files, to listen to and compare. Edge and Sarvam are online
voices: they get these sentences sent to them, the same way as Perla's replies.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Sequence

import numpy as np

from perla.tts.loop_guard import longest_speech_seconds

SENTENCES: tuple[str, ...] = (
    # Hindi
    "Aaj mausam bahut achha hai, chalo thoda bahar ghoomte hain.",
    "Mujhe kal se halka bukhar hai aur neend bhi nahi aa rahi.",
    "Mehnat karoge toh zaroor kaamyaab hoge.",
    "Subah jaldi uthna mushkil lagta hai, lekin aadat ban jaati hai.",
    "Thodi der aaram kar lo, phir kaam shuru karte hain.",
    "Kya tumne khaana kha liya, ya abhi baaki hai?",
    # Hindi and English in one sentence
    "Pehle hum loop ki condition dekhenge, phir uske andar ka code samjhenge.",
    "Yeh function slow hai, isliye result ko cache kar lete hain.",
    "Meeting shaam ko hai, tab tak slides ready kar lo.",
    "Interview ki taiyaari ke liye roz ek problem solve karo.",
    "Budget kam hai, isliye pehle zaroori cheezein kharidte hain.",
    "Server restart kar do, phir error dobara check karna.",
    # Technical terms
    "Python mein list aur tuple ka farak samjho.",
    "FastAPI ka endpoint JSON return karta hai.",
    "GitHub par branch push karke pull request bana do.",
    "API key ko code mein kabhi mat likhna.",
    "Docker container band ho gaya hai, logs dekh lo.",
    "SQL query mein join lagane se pehle index check karo.",
    # Words that exist in both languages
    "Main branch par main khud kaam kar raha hoon.",
    "Is code ka use kya hai?",
    "To phir hum isko kal karte hain.",
    "Me and my team are ready, the plan is good.",
    "Bus itna hi karna hai, baaki sab theek hai.",
    "Teen log aaye the, do chale gaye.",
    # Numbers, money and time
    "Is mahine 12,500 rupaye bache hain.",
    "Recharge ₹299 ka hai aur 28 din chalega.",
    "Train 17:45 par nikalti hai, 20 minute pehle pahunchna.",
    "Accuracy 87.5% se 91% ho gayi.",
    # Very short
    "Free.",
    "Haan.",
    "Theek hai.",
    "Ho gaya!",
    # Doubled words that belong there
    "Dheere dheere bolo, main sun rahi hoon.",
    "Chhote chhote steps lo, sab aasan ho jaayega.",
    # Questions and long sentences
    "Tumhe pehle kaunsa topic padhna hai, arrays ya strings?",
    "Agar aaj time kam hai toh sirf ek chapter revise kar lo, uske notes bana lo, aur kal subah unhe ek baar phir padh lena.",
    "The main goal is simple: write the test first, see it fail, and then fix the code.",
)
_FASTEST_LETTERS_PER_SECOND = 30.0


@dataclass(frozen=True)
class Clip:
    number: int
    letters: int
    first_ms: float = 0.0
    total_ms: float = 0.0
    seconds: float = 0.0
    note: str = "ok"


def make_clip(engine: Any, number: int, sentence: str) -> tuple[Clip, np.ndarray, int]:
    """Make one sentence and judge its length only; how it sounds is for ears."""
    started, first_ms, parts, rate = time.perf_counter(), 0.0, [], 24000
    try:
        stream = engine.synthesize_stream(sentence) if hasattr(engine, "synthesize_stream") else [engine.synthesize(sentence)]
        for samples, rate in stream:
            samples = np.asarray(samples, dtype=np.float32).reshape(-1)
            if samples.size and not parts:
                first_ms = (time.perf_counter() - started) * 1000.0
            parts.append(samples)
    except Exception as exc:
        return Clip(number, len(sentence), note=f"failed: {type(exc).__name__}"), np.zeros(0, dtype=np.float32), rate
    audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    seconds = audio.size / max(1, rate)
    note = "ok"
    if not np.any(audio):
        note = "no sound"
    elif seconds >= longest_speech_seconds(sentence) - 0.05:
        note = "too long, may repeat"
    elif seconds < len(sentence) / _FASTEST_LETTERS_PER_SECOND:
        note = "too short, words may be missing"
    total_ms = (time.perf_counter() - started) * 1000.0
    return Clip(number, len(sentence), first_ms, total_ms, seconds, note), audio, rate


def _save(path: Path, audio: np.ndarray, rate: int) -> None:
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())


def run(engine: Any, numbers: Sequence[int], folder: Optional[Path] = None) -> list[Clip]:
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    print(f"{'no':>3} {'letters':>7} {'first ms':>9} {'all ms':>8} {'audio s':>8}  note")
    clips = []
    for number in numbers:
        clip, audio, rate = make_clip(engine, number, SENTENCES[number - 1])
        clips.append(clip)
        print(
            f"{clip.number:>3} {clip.letters:>7} {clip.first_ms:>9.0f} {clip.total_ms:>8.0f} {clip.seconds:>8.1f}  {clip.note}",
            flush=True,
        )
        if folder is not None and audio.size:
            _save(folder / f"{number:02d}.wav", audio, rate)
    good = [clip for clip in clips if clip.note == "ok"]
    if good:
        print(f"\n{len(good)} of {len(clips)} ok, first sound after {np.median([clip.first_ms for clip in good]):.0f} ms (median)")
    else:
        print(f"\n0 of {len(clips)} ok")
    return clips


def load_engine(name: Optional[str]) -> Any:
    """The voice Perla itself would use, or another one by its name in the settings."""
    from perla.config import load_config
    from perla.live_pty import PerlaLivePTY

    config = load_config(None)
    if name:
        config.tts.engine = name
    # Only the settings are needed; nothing of Perla is started
    app = SimpleNamespace(config=config, base_dir=Path(__file__).resolve().parents[2])
    return PerlaLivePTY._init_tts(app, config)  # type: ignore[arg-type]


def _numbers(text: str) -> list[int]:
    numbers = [int(part) for part in re.findall(r"\d+", text)]
    if not numbers or not all(1 <= number <= len(SENTENCES) for number in numbers):
        raise argparse.ArgumentTypeError(f"use numbers from 1 to {len(SENTENCES)}, for example 1,5,12")
    return numbers


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m perla.tts.voice_check", description="Make and time fixed Hinglish sentences. Plays nothing."
    )
    parser.add_argument("--engine", help="edge, sarvam, chatterbox, qwen3, kokoro or sherpa (default: from your settings)")
    parser.add_argument("--out", type=Path, help="folder for the clips as WAV files")
    parser.add_argument("--only", type=_numbers, help="sentence numbers, for example 1,5,12")
    args = parser.parse_args(argv)
    engine = load_engine(args.engine)
    if engine is None:
        print("This voice makes no clips (macOS 'say' or an unknown name). Try --engine edge.", file=sys.stderr)
        return 2
    print(f"Voice: {type(engine).__name__}\n")
    try:
        if hasattr(engine, "load"):
            engine.load()
        clips = run(engine, args.only or range(1, len(SENTENCES) + 1), args.out.expanduser() if args.out else None)
    except Exception as exc:
        print(f"The voice could not be loaded: {type(exc).__name__}", file=sys.stderr)
        return 2
    finally:
        close = getattr(engine, "close", None)
        if callable(close):
            close()
    return 0 if all(clip.note == "ok" for clip in clips) else 1


if __name__ == "__main__":
    raise SystemExit(main())
