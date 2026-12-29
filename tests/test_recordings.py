"""flow.recordings: opt-in, bounded, and never in the way of a dictation."""
import json
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from flow import recordings
from flow.config import FlowConfig

AUDIO = np.full(1600, 0.25, dtype=np.float32)


def _result(status="ok"):
    return SimpleNamespace(status=status, raw_text="Проба едно", cleaned_text="Проба", language="bg")


@pytest.fixture
def where(tmp_path, monkeypatch):
    target = tmp_path / "recordings"
    monkeypatch.setattr(recordings, "folder", lambda: str(target))
    return target


def test_off_by_default(where):
    assert recordings.collect(AUDIO, _result(), FlowConfig()) == ""
    assert not where.exists()


def test_saves_sound_and_text_and_stops_at_the_limit(where):
    config = FlowConfig(collect_recordings=2)
    shown = [recordings.collect(AUDIO, _result(), config) for _ in range(3)]
    assert shown == [" · 1/2", " · 2/2", ""]
    texts, sounds = sorted(where.glob("*.json")), sorted(where.glob("*.wav"))
    assert len(texts) == len(sounds) == 2
    assert json.loads(texts[0].read_text(encoding="utf-8"))["raw"] == "Проба едно"
    with wave.open(str(sounds[0])) as w:
        assert (w.getframerate(), w.getnframes()) == (16_000, 1600)
    assert where.stat().st_mode & 0o077 == 0, "nobody else may read the voice"


def test_only_real_dictations_are_kept(where):
    assert recordings.collect(AUDIO, _result("silence"), FlowConfig(collect_recordings=5)) == ""
    assert not where.exists()


def test_a_full_disk_does_not_break_the_dictation(where, monkeypatch):
    def boom(*_a):
        raise OSError("no space left")

    monkeypatch.setattr(recordings, "write_wav", boom)
    assert recordings.collect(AUDIO, _result(), FlowConfig(collect_recordings=5)) == ""
