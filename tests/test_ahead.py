"""Decoding a long dictation in parts (flow/ahead.py) — with a fake Whisper."""

import numpy as np
import pytest

from flow import ahead, stt
from flow.config import FlowConfig

RATE = 16_000


def speech(s):
    return (0.1 * np.sin(np.arange(int(s * RATE)) * 0.3)).astype("float32")


def quiet(s):
    return np.full(int(s * RATE), 0.001, dtype="float32")


def clip(*parts):
    return np.concatenate(parts)


@pytest.fixture
def whisper(monkeypatch):
    """Answers in order from `replies` (accurate) / `around` (fast); logs calls."""
    class Fake:
        replies, around, calls = [], [], []

        def __call__(self, audio, language=None, config=None, accurate=False, **_):
            self.calls.append((round(audio.size / RATE, 1), accurate, language))
            reply = (self.replies if accurate else self.around).pop(0)
            if isinstance(reply, Exception):
                raise reply
            return stt.SttResult(text=reply, language="bg", detected_language="bg",
                                 detect_time_s=0.0, decode_time_s=0.0)
    fake = Fake()
    fake.replies, fake.around, fake.calls = [], [], []
    monkeypatch.setattr(stt, "transcribe", fake)
    return fake


def run(audio):
    """Feed the recording as it grows, then finish it."""
    a = ahead.AheadTranscriber(FlowConfig(), lambda: audio)
    after = ahead._MIN_PART_S
    for end in range(RATE, audio.size + 1, RATE // 5):
        after = a.step(audio[:end], after)
    return a.finish(audio)["text"]


def test_pause_is_found_only_after_the_minimum_and_long_enough():
    find = lambda a: ahead.find_pause(a, RATE, 6.0, 0.005)
    assert find(clip(speech(3), quiet(1), speech(3))) is None        # too early
    assert find(clip(speech(7), quiet(0.3), speech(3))) is None      # too short
    cut = find(clip(speech(7), quiet(0.8), speech(3)))
    assert 7.0 < cut / RATE < 7.8


def test_pause_is_relative_to_the_speech_level():
    hiss = np.full(RATE, 0.008, dtype="float32")                      # above the floor
    assert ahead.find_pause(clip(speech(7), hiss), RATE, 6.0, 0.005) is not None


def test_short_dictation_is_decoded_once_and_whole(whisper):
    whisper.replies = ["Едно изречение."]
    assert run(clip(speech(4), quiet(0.6), speech(1))) == "Едно изречение."
    assert whisper.calls == [(5.6, True, None)]


def test_only_the_rest_is_left_for_the_end(whisper):
    whisper.replies = ["Първо изречение.", "Второ изречение."]
    whisper.around = ["първо изречение. Второ"]
    assert run(clip(speech(8), quiet(0.8), speech(4))) == "Първо изречение. Второ изречение."
    assert [c[1:] for c in whisper.calls] == [(True, None), (False, "bg"), (True, "bg")]
    assert whisper.calls[-1][0] < 5


def test_nothing_is_decoded_when_the_rest_is_silent(whisper):
    whisper.replies = ["Първо изречение."]
    assert run(clip(speech(8), quiet(1.2))) == "Първо изречение."
    assert len(whisper.calls) == 1


def test_a_quiet_last_word_is_not_dropped(whisper):
    whisper.replies = ["Първо изречение.", "Нали?"]
    whisper.around = ["изречение. Нали?"]
    audio = clip(speech(8), quiet(2.0), speech(0.4) * 0.2, quiet(0.3))
    assert run(audio) == "Първо изречение. Нали?"


def test_a_very_short_rest_is_decoded_with_the_last_part(whisper):
    whisper.replies = ["Първо изречение.", "Първо изречение, нали?"]
    assert run(clip(speech(8), quiet(0.6), speech(0.6))) == "Първо изречение, нали?"
    assert whisper.calls[-1][0] == 9.2


def test_an_unfinished_sentence_is_not_cut(whisper):
    whisper.replies = ["Мисля, че", "Мисля, че е добре."]
    assert run(clip(speech(8), quiet(0.6), speech(2))) == "Мисля, че е добре."
    assert whisper.calls[-1][0] == 10.6


def test_a_failing_part_falls_back_to_the_whole_recording(whisper):
    whisper.replies = ["Първо изречение.", RuntimeError("metal"), "Целият текст."]
    whisper.around = ["първо изречение. Второ"]
    assert run(clip(speech(8), quiet(0.8), speech(4))) == "Целият текст."
    assert whisper.calls[-1][0] == 12.8


@pytest.mark.parametrize("heard, expected", [
    ("договора за подпис. Благодаря ви.", "Изпращам договора. Благодаря ви."),
    ("договора за подпис, благодаря.", "Изпращам договора. благодаря."),
    ("договора за подпис.", "Изпращам договора."),              # it was noise
    ("Благодаря ви.", "Изпращам договора."),                    # proves nothing
    ("договора за подпис. Абонирайте се за канала.", "Изпращам договора."),
])
def test_a_sign_off_stays_when_it_is_heard_after_the_speech_too(whisper, heard, expected):
    whisper.replies = ["Изпращам договора.", "Благодаря ви.", heard]
    audio = clip(speech(8), quiet(3), speech(1), quiet(1.5))
    whisper.around = ["договора за подпис."]
    assert run(audio) == expected
    assert whisper.calls[-1] == (10.3, True, "bg")   # without the long pauses


@pytest.mark.parametrize("part, heard, added", [
    ("Чакам те. Благодаря ви.", "Чакам те. Благодаря ви.", ""),             # noise
    ("После му кажи благодаря.", "му кажи благодаря.", ""),
    ("Чакам те. Мерси. Благодаря.", "Мерси. Благодаря.", ""),
    ("See you Friday. Thank you.", "you Friday. Thank you.", ""),
    ("Say bye bye.", "Say bye bye.", ""),
    ("Чакам те. Благодаря ви.", "Чакам те. Благодаря.", ""),                # heard differently
    ("Чакам те. Благодаря ви.", "Чакам те. Благодаря ви. Мерси.", " Мерси."),  # spoken
    ("После му кажи благодаря.", "му кажи благодаря. Благодаря.", " Благодаря."),
    ("See you Friday. Thank you.", "you Friday. Thank you. Thank you.", " Thank you."),
])
def test_a_sign_off_of_the_part_itself_is_not_doubled(whisper, part, heard, added):
    whisper.replies = [part, "Абонирайте се!", heard]
    whisper.around = [part]
    assert run(clip(speech(8), quiet(3), speech(1), quiet(1.5))) == part + added


def test_a_sign_off_that_ends_the_same_sentence(whisper):
    whisper.replies = ["Искам да кажа.", "Мерси.", "искам да кажа мерси."]
    assert run(clip(speech(8), quiet(0.8), speech(1), quiet(0.5))) == "Искам да кажа мерси."


def test_subtitle_credits_in_the_rest_are_dropped_right_away(whisper):
    whisper.replies = ["Изпращам договора.", "Субтитри от Иван Иванов"]
    whisper.around = ["договора."]
    assert run(clip(speech(8), quiet(0.8), speech(2))) == "Изпращам договора."


def test_clicks_in_the_rest_are_not_decoded(whisper):
    whisper.replies = ["Първо изречение."]
    whisper.around = ["Първо изречение."]
    click = speech(0.03) * 3
    rest = [p for _ in range(8) for p in (quiet(0.27), click)]
    assert run(clip(speech(8), quiet(1.2), *rest)) == "Първо изречение."
    assert [accurate for _, accurate, _ in whisper.calls] == [True, False]


@pytest.mark.parametrize("around, expected", [
    ("при всяко отваряне и сървърът няма", "спестим при отваряне и сървърът няма."),
    ("всяко отваряне, и сървърът", "спестим при отваряне, и сървърът няма."),
    ("всяко отваряне. И сървърът", "спестим при отваряне. И сървърът няма."),
    ("нещо съвсем друго", "спестим при отваряне. И сървърът няма."),
    ("", "спестим при отваряне. И сървърът няма."),
])
def test_punctuation_between_parts(around, expected):
    assert ahead.join("спестим при отваряне.", "И сървърът няма.", around) == expected


def test_names_keep_their_capital():
    assert ahead.join("Говорих с.", "Георги вчера.", "говорих с Георги вчера") == \
        "Говорих с Георги вчера."


def test_thread_lifecycle(whisper):
    whisper.replies = ["Цял текст."]
    a = ahead.AheadTranscriber(FlowConfig(), lambda: speech(1))
    a.start()
    a.stop()
    assert a.finish(speech(2))["text"] == "Цял текст."
