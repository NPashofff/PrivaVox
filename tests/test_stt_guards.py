"""What flow.stt throws away as noise, and the choice of engine under the lock."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from flow import stt
from flow.config import FlowConfig
from flow.dictionary import EMPTY, Dictionary


@pytest.mark.parametrize("text", [
    "Обади се на Tamara утре.",
    "The Samara office is closed.",
    "Субтитрите на филма закъсняват, оправи ги.",
    "Субтитрите липсват.",
    "Субтитри за новия филм трябват до петък.",
    "Subtitles by default should be off, please change that.",
])
def test_real_sentences_are_kept(text):
    assert not stt.is_hallucination(text)


@pytest.mark.parametrize("text", [
    "Субтитри от Иван Иванов",
    "Субтитри: Иван Иванов",
    "Субтитри",
    "Превод и субтитри: Иван Иванов",
    "Subtitles by John Smith",
    "Subtitles by the Amara.org community",
    "Субтитри, създадени от общността на Amara.org",
])
def test_subtitle_credits_are_dropped(text):
    assert stt.is_hallucination(text)


# --- the prompt instead of what was said -----------------------------------------

ECHO = "Това е диктовка на български език."
SAID = "Колеги, искам набързо да обобщя какво решихме на срещата днес."


@pytest.mark.parametrize("kind", ["mlx", "faster-whisper"])
@pytest.mark.parametrize("first, second, text, decodes", [
    (ECHO, SAID, SAID, 2),
    (f"{ECHO} Реших днес.", SAID, SAID, 2),
    ("В нея може да се споменат: Роси, Пламен", SAID, SAID, 2),
    (f"{ECHO} В нея може да се споменат: Роси", SAID, SAID, 2),
    (f"{ECHO} {SAID}", SAID, SAID, 2),                 # nothing but the echo to lose
    (" ".join([ECHO] * 11), SAID, SAID, 2),
    (f"{ECHO} В това е диктовка на български език. {ECHO} Това е диктовка на", SAID, SAID, 2),
    (f"{ECHO} {ECHO} {SAID}", "Само това.", SAID, 2),
    (f"{ECHO} {SAID}", "а не е много " * 50, SAID, 2),  # stuck in a loop
    (ECHO, ECHO, "", 2),                               # once, not again and again
    (ECHO, "Благодаря ви, че гледахте тази екран.", "", 2),  # noise
    (SAID, "", SAID, 1),
    ("Това е диктовка за утре.", "", "Това е диктовка за утре.", 1),
])
def test_an_echo_of_the_prompt_is_decoded_without_it(
        monkeypatch, kind, first, second, text, decodes):
    prompts = []

    class Engine:
        def transcribe(self, _audio, _language, prompt):
            prompts.append(prompt)
            return first if prompt else second

    monkeypatch.setattr(stt, "_engines", {})
    monkeypatch.setattr(stt, "_make_engine", lambda _kind, _repo: Engine())
    config = FlowConfig(stt_engine=kind, language_mode="bg")
    speech = np.full(16_000, 0.1, np.float32)
    assert stt.transcribe(speech, None, config, Dictionary(("Роси", "Пламен")))["text"] == text
    assert len(prompts) == decodes and prompts[1:] == [None] * (decodes - 1)


def test_an_echo_in_silence_is_not_decoded_again(made):
    config = FlowConfig(stt_engine="mlx", language_mode="bg")
    stt.transcribe(SOUND, None, config, EMPTY)
    made[0].says = ECHO
    assert stt.transcribe(SOUND, None, config, EMPTY)["text"] == ECHO
    assert len(made[0].asked) == 2


# --- switching the engine ------------------------------------------------------

@pytest.fixture
def made(monkeypatch):
    """(kind, languages asked for) of every engine that was created."""
    made = []

    class Engine:
        def __init__(self, kind):
            self.kind, self.asked, self.released = kind, [], False
            self.says = "Добре."
            self.busy = threading.Event()    # cleared: the decode takes until it is set
            self.busy.set()
            made.append(self)

        def transcribe(self, _audio, language, _prompt):
            assert not self.released
            self.asked.append(language)
            assert self.busy.wait(5)
            return self.says

        def detect_probs(self, _audio):
            assert self.kind != "govorbg", "GovorBG cannot detect the language"
            return {"bg": 1.0}

        def warm_up(self, _rate):
            assert stt._decode_lock._is_owned(), "loaded outside the lock"

        def release(self):
            self.released = True

    monkeypatch.setattr(stt, "_engines", {})
    monkeypatch.setattr(stt, "_make_engine", lambda kind, _repo: Engine(kind))
    monkeypatch.setattr(stt, "resolve_accurate_model", lambda _c: None)
    return made


def in_thread(work):
    out = SimpleNamespace(result=None, error=None)

    def body():
        try:
            out.result = work()
        except Exception as e:
            out.error = e

    out.thread = threading.Thread(target=body, daemon=True)
    out.thread.start()
    return out


SOUND = np.zeros(16_000, np.float32)


@pytest.mark.parametrize("old, new", [("mlx", "govorbg"), ("govorbg", "mlx")])
def test_a_dictation_that_waited_uses_the_new_engine(made, old, new):
    config = FlowConfig(stt_engine=old)
    stt.transcribe(SOUND, None, config, EMPTY)
    first = made[0]
    first.busy.clear()
    jobs = [in_thread(lambda: stt.transcribe(SOUND, None, config, EMPTY)) for _ in range(2)]
    jobs[0].thread.join(0.1)                     # one decodes, the other waits
    config.stt_engine = new                      # the menu
    jobs.append(in_thread(lambda: stt.switch_engine(config)))
    first.busy.set()
    for job in jobs:
        job.thread.join(5)
        assert job.error is None and not job.thread.is_alive()
    assert len(first.asked) == 2 and first.released
    assert [e.kind for e in made[1:]] == [new] * len(made[1:])
    assert [e.kind for e in stt._engines.values()] == [new]


def test_warm_up_waits_for_a_decode_in_progress(made):
    config = FlowConfig(stt_engine="mlx")
    with stt._decode_lock:
        warming = in_thread(lambda: stt.warm_up(config))
        warming.thread.join(0.1)
        assert warming.thread.is_alive() and made == []
    warming.thread.join(5)
    assert warming.error is None and [e.kind for e in made] == ["mlx"]
