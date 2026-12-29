"""Whisper repetition loops (flow.stt.collapse_loops)."""

from __future__ import annotations

import numpy as np
import pytest

from flow import stt
from flow.config import FlowConfig
from flow.dictionary import EMPTY

LOOP = "Това е нова на нескъсни"  # the phrase from the real incident


@pytest.mark.parametrize("text, expected", [
    (" ".join([LOOP] * 15), LOOP),
    (" ".join([LOOP] * 15) + " Това е", LOOP),            # cut off in mid-phrase
    ("Добре. " + ", ".join(["и така"] * 6) + ". Край.", "Добре. и така. Край."),
    ("да " * 30, "да"),
    ("Да, да, ДА. да да да", "да"),                       # case/punctuation differ
])
def test_loops_are_collapsed(text, expected):
    assert stt.collapse_loops(text) == expected


@pytest.mark.parametrize("text", [
    "",
    "Не, не, не, не искам.",
    "много много много много хубаво",
    "Айде де, айде де, айде де!",
    "кодът е 0 0 0 0 0 0 0 0",
    "12 34 12 34 12 34 12 34",
    "Едно  изречение с двоен интервал.",
])
def test_natural_speech_is_untouched(text):
    assert stt.collapse_loops(text) == text


def test_transcribe_applies_it(monkeypatch):
    class Engine:
        def transcribe(self, *_a):
            return " ".join([LOOP] * 15)

    monkeypatch.setattr(stt, "_get_engine", lambda *_a, **_k: Engine())
    r = stt.transcribe(np.zeros(16_000, np.float32), "bg", FlowConfig(), EMPTY)
    assert r["text"] == LOOP
