"""`python -m perla.english.stt_check` with synthetic audio and fake recognisers, never the microphone."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from perla.english import stt_check
from perla.english.feedback import tokens
from perla.english.stt_check import (
    ERROR_TYPES,
    SENTENCES,
    available_recognisers,
    judge,
    main,
    read_wav,
    record_all,
    write_wav,
)
from perla.stt.whisper_mlx import WhisperMLXEngine


@pytest.fixture
def config(tmp_path: Path) -> str:
    path = tmp_path / "config.yaml"
    path.write_text(f"english_practice:\n  recordings_dir: '{tmp_path / 'wavs'}'\n", encoding="utf-8")
    return str(path)


@pytest.fixture(autouse=True)
def no_microphone(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbidden(*_a: object, **_kw: object) -> None:
        raise AssertionError("the microphone must not be opened")

    monkeypatch.setattr("sounddevice.InputStream", _forbidden)
    monkeypatch.setattr("sounddevice.rec", _forbidden)


def _wavs(folder: Path, numbers: range = range(1, 41)) -> Path:
    folder.mkdir(exist_ok=True)
    for n in numbers:
        # The length carries the sentence number, so a fake recogniser knows what was "said"
        write_wav(folder / f"{n:02d}.wav", np.full(1600 + n, 3000, dtype=np.int16), 16000)
    return folder


def _said(audio: np.ndarray) -> int:
    return len(audio) - 1600


class TestSentences:
    def test_forty_sentences_half_with_one_planned_error(self) -> None:
        assert len(SENTENCES) == 40
        wrong = [s for s in SENTENCES if s.has_error]
        assert len(wrong) == 20
        assert {s.error_type for s in wrong} == set(ERROR_TYPES)
        assert set(ERROR_TYPES) == {"missing_do", "missing_article", "missing_plural", "wrong_tense"}
        for s in SENTENCES:
            assert tokens(s.text) != tokens(s.other)
        # Each wrong sentence has its correct twin, but not next to it
        texts = [s.text for s in SENTENCES]
        for i, s in enumerate(SENTENCES):
            assert abs(texts.index(s.other) - i) > 5

    @pytest.mark.parametrize(
        ("heard", "verdict"),
        [
            ("Where you work?", "kept"),
            ("where you work", "kept"),
            ("Where do you work?", "repaired"),
            ("The weather is nice today.", "unclear"),
            ("", "unclear"),
        ],
    )
    def test_judge(self, heard: str, verdict: str) -> None:
        assert judge(heard, "Where you work?", "Where do you work?") == verdict


class TestReport:
    def _run(self, capsys, monkeypatch, config: str, folder: Path, recognisers: dict, *extra: str) -> tuple[int, str]:
        monkeypatch.setattr(stt_check, "available_recognisers", lambda _cfg: recognisers)
        code = main(["--config", config, "--wav-dir", str(folder), *extra])
        return code, capsys.readouterr().out

    def test_table_shows_what_each_recogniser_kept(self, capsys, monkeypatch, config, tmp_path) -> None:
        def honest(audio: np.ndarray, _sr: int) -> str:
            return SENTENCES[_said(audio) - 1].text

        def corrector(audio: np.ndarray, _sr: int) -> str:
            s = SENTENCES[_said(audio) - 1]
            return s.other if s.has_error else s.text

        code, out = self._run(
            capsys, monkeypatch, config, _wavs(tmp_path / "in"), {"honest": honest, "corrector": corrector}
        )
        assert code == 0
        rows = {line.split()[0]: line for line in out.splitlines() if line.strip()}
        for kind in ERROR_TYPES:
            assert "5/5" in rows[kind] and "0/5" in rows[kind]
            assert "5 repaired" in rows[kind]
        assert rows["correct"].count("20/20") == 2

    def test_details_list_every_transcript(self, capsys, monkeypatch, config, tmp_path) -> None:
        _code, out = self._run(
            capsys, monkeypatch, config, _wavs(tmp_path / "in"), {"x": lambda _a, _sr: "zebra"}, "--details"
        )
        assert out.count("zebra") == 40

    def test_missing_files_are_reported_not_counted(self, capsys, monkeypatch, config, tmp_path) -> None:
        folder = _wavs(tmp_path / "in", range(1, 11))
        code, out = self._run(capsys, monkeypatch, config, folder, {"x": lambda _a, _sr: ""})
        assert code == 0 and "10 of 40" in out

    def test_a_failing_recogniser_does_not_hide_the_others(self, capsys, monkeypatch, config, tmp_path) -> None:
        def broken(_a: np.ndarray, _sr: int) -> str:
            raise RuntimeError("no model")

        recognisers = {"broken": broken, "honest": lambda a, _sr: SENTENCES[_said(a) - 1].text}
        code, out = self._run(capsys, monkeypatch, config, _wavs(tmp_path / "in"), recognisers)
        assert code == 0 and "5/5" in out and "no model" in out

    def test_nothing_to_check(self, capsys, monkeypatch, config, tmp_path) -> None:
        (tmp_path / "empty").mkdir()
        assert self._run(capsys, monkeypatch, config, tmp_path / "empty", {"x": lambda _a, _sr: ""})[0] == 1
        assert self._run(capsys, monkeypatch, config, _wavs(tmp_path / "in"), {})[0] == 1

    def test_list_only_prints_the_sentences(self, capsys, config) -> None:
        assert main(["--config", config, "--list"]) == 0
        out = capsys.readouterr().out
        assert all(s.text in out for s in SENTENCES)

    def test_no_option_prints_help_and_leaves_the_microphone_alone(self, capsys, config) -> None:
        assert main(["--config", config]) == 1
        assert "--record" in capsys.readouterr().out


class TestRecording:
    def test_record_uses_enter_to_start_and_stop(self, tmp_path: Path) -> None:
        keys: list[str] = []
        clips = iter(np.full(1600 + n, 3000, dtype=np.int16) for n in range(1, 41))

        def _enter(prompt: str) -> str:
            keys.append(prompt)
            return ""

        folder = tmp_path / "rec"
        assert record_all(folder, 16000, ask=_enter, record=lambda _sr, wait: (wait(), next(clips))[1]) == 40
        audio, rate = read_wav(folder / "07.wav")
        assert (rate, _said(audio)) == (16000, 7)
        assert len(keys) == 80
        assert (folder / "07.wav").stat().st_mode & 0o077 == 0

    def test_record_can_be_stopped_and_continued(self, tmp_path: Path) -> None:
        answers = iter(["", "", "", "", "q"])
        folder = tmp_path / "rec"

        def _record(_sr: int, wait) -> np.ndarray:
            wait()
            return np.ones(1600, dtype=np.int16)

        assert record_all(folder, 16000, ask=lambda _p: next(answers), record=_record) == 2
        assert sorted(p.name for p in folder.iterdir()) == ["01.wav", "02.wav"]
        answers = iter(["", "", "q"])
        assert record_all(folder, 16000, ask=lambda _p: next(answers), record=_record) == 1
        assert (folder / "03.wav").exists()


class TestRecognisers:
    def test_only_models_already_on_this_machine_are_used(self, tmp_path: Path, monkeypatch) -> None:
        from perla.config import load_config

        cfg = load_config(None)
        present = tmp_path / "model"
        present.mkdir()
        cfg.stt.model = str(present)
        cfg.stt.wake_model = "someone/not-downloaded"
        monkeypatch.setattr("huggingface_hub.snapshot_download", _only_local)
        monkeypatch.setattr("perla.stt.apple_speech.AppleSpeechSTTEngine.is_available", property(lambda _s: False))
        monkeypatch.setattr("sys.platform", "darwin")
        used: dict[str, object] = {}

        def _transcribe(self: WhisperMLXEngine, _audio: np.ndarray, **kw: object) -> str:
            used.update(kw, model=self.model)
            return "ok"

        monkeypatch.setattr(WhisperMLXEngine, "transcribe", _transcribe)
        recognisers = available_recognisers(cfg)
        assert list(recognisers) == ["model"]
        assert recognisers["model"](np.full(1600, 3000, dtype=np.int16), 16000) == "ok"
        assert used["language"] == "en" and "Perla" not in str(used["initial_prompt"])


def _only_local(*_a: object, local_files_only: bool = False, **_kw: object) -> str:
    assert local_files_only, "must never download"
    raise FileNotFoundError("not cached")
