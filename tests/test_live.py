"""Live text while dictating (flow/live.py) and its wiring in the mac shell."""

from __future__ import annotations

import json
import queue
import random
import threading
import time
from unittest.mock import Mock

import numpy as np
import pytest

from flow.config import FlowConfig
from flow.live import Agreement, FieldTyper, LiveSession, align, align_end
from flow.undelivered import Undelivered


# ---- align_end / Agreement ---------------------------------------------------

@pytest.mark.parametrize("done, words, rest", [
    ("", "едно две", "едно две"),
    ("едно две", "едно две три", "три"),
    ("Едно, две.", "едно две три", "три"),              # punctuation/case only
    ("аз мислев си че", "аз мислех си че може", "може"),  # respelled in the middle
    ("идеята да излика", "идеята да излиза текста", "текста"),  # respelled at the end
    ("на ново пак", "наново пак тръгва", "тръгва"),     # merged words
    ("едно две три", "едно две", ""),                   # newer pass is shorter
    # a common word much further on is not the one that was typed
    ("кажи че ще", "кажи чи щом бъде готов утре и че ще се видим", "бъде готов утре и че ще се видим"),
    ("той каза да", "той казал дъ дойдем в шест и тя каза да не бързаме",
     "дойдем в шест и тя каза да не бързаме"),
    # …but several in a row are: the passes so far left out what is before them
    ("ало едно две три четири пет шест", "ало а б в г д е ж з едно две три четири пет шест седем", "седем"),
])
def test_align_end(done, words, rest):
    w = words.split()
    assert " ".join(w[align_end(done.split(), w):]) == rest


@pytest.mark.parametrize("missing", [0, 3, 9, 40])
def test_align_tells_how_much_is_missing(missing):
    words = [f"{c}{i}" for i, c in enumerate("абвгдежзик" * 10)]
    done = words[:30] + words[30 + missing:90]
    done[5], done[80 - missing] = "друго", "наум"  # heard differently, not missing
    assert align(done, words) == (90, missing)


def test_agreement_needs_two_passes_and_holds_back_the_edge():
    a = Agreement(passes=2, holdback=2)
    assert a.feed("едно две три четири".split()) == []
    assert a.feed("едно две три четири пет".split()) == ["едно", "две", "три"]
    assert a.feed("едно две три друго".split()) == []
    assert a.committed == ["едно", "две", "три"]


def test_agreement_never_retracts_or_repeats():
    a = Agreement(passes=2, holdback=0)
    for h in ("аз мислев", "аз мислев", "аз мислех си", "аз мислех си", "аз мислех си че"):
        a.feed(h.split())
    assert a.committed == ["аз", "мислев", "си"]


# ---- FieldTyper ---------------------------------------------------------------

class FakeField:
    """A text field with the caret at the end."""

    def __init__(self, text=""):
        self.text, self.pid, self.click_age, self.follows = text, 1, 1e9, "real"
        self.key_age = self.esc_age = 1e9
        self.deleted = 0
        self.can_post = True

    def front_pid(self):
        return self.pid

    def type(self, text):
        if self.can_post:
            self.text += text
        return self.can_post

    paste = type

    def backspace(self, count):
        self.deleted += count
        self.text = self.text[:-count]

    def seconds_since_input(self, esc=True):
        return min(self.click_age, self.key_age, self.esc_age if esc else 1e9)

    def caret_follows(self, text):
        return self.text.endswith(text) if self.follows == "real" else self.follows


def test_replace_touches_only_what_differs():
    f = FakeField("Здравей.")
    t = FieldTyper(f)
    assert t.append(" Революдя си") and t.append(" компилира")
    assert t.replace_with(" Революцията се компилира.")
    assert f.text == "Здравей. Революцията се компилира."
    assert f.deleted == len("дя си компилира")


def _other_app(f):
    f.pid = 2


def _clicked(f):
    f.click_age = 0.0


def _text_gone(f):
    f.text = "нещо друго"


def _wrote_more(f):
    f.text += " Поздрави"


def _pressed_a_key(f):
    f.follows, f.key_age = None, 0.0  # an app that doesn't expose its text


def _pressed_esc(f):
    f.follows, f.esc_age = None, 0.0


def _pressed_a_key_while_the_app_was_asked(f):
    def slow(_text):
        f.key_age = 0.0
        return True
    f.caret_follows = slow


@pytest.mark.parametrize("disturb", [
    _other_app, _clicked, _text_gone, _wrote_more, _pressed_a_key, _pressed_esc,
    _pressed_a_key_while_the_app_was_asked])
def test_nothing_is_deleted_when_in_doubt(disturb):
    f = FakeField("мое: ")
    t = FieldTyper(f)
    t.append("суров текст")
    time.sleep(0.01)
    disturb(f)
    before = f.text
    assert not t.replace_with("Чист текст.")
    assert f.text == before and f.deleted == 0


LONG = " ".join(f"дума{i}" for i in range(200))


@pytest.mark.parametrize("disturb", [_other_app, _clicked, _pressed_a_key])
def test_deleting_stops_when_the_user_goes_on(disturb):
    """Deleting a long dictation takes seconds."""
    f = FakeField("мое: ")
    t = FieldTyper(f)
    t.append(LONG)
    time.sleep(0.01)
    delete, seen = f.backspace, []

    def backspace(count):
        delete(count)
        seen.append(count)
        if len(seen) == 3:
            disturb(f)

    f.backspace = backspace
    assert not t.replace_with("Чист текст.")
    assert len(seen) == 3 and f.deleted <= 60
    assert f.text == "мое: " + t.typed  # and it knows what is left


def test_nothing_is_inserted_when_the_user_leaves_after_the_deletion():
    f = FakeField()
    t = FieldTyper(f)
    t.append("суров")
    delete = f.backspace
    f.backspace = lambda count: (delete(count), _other_app(f))
    assert not t.replace_with("Чист текст.")
    assert f.text == t.typed == ""


def test_unreadable_field_is_still_replaced():
    f = FakeField()
    f.follows = None  # Electron/terminal without an AX value
    t = FieldTyper(f)
    t.append("абв")
    assert t.replace_with("абг") and f.text == "абг"


def test_no_fragment_lands_in_the_field_after_enter():
    """The cleaned text only adds to the typed one, but the chat has already
    sent that: the missing end must not appear in the empty field."""
    f = FakeField()
    t = FieldTyper(f)
    t.append("идвам утре")
    f.text, f.key_age = "", 0.0
    assert not t.replace_with("идвам утре сутринта.")
    assert not t.append_last(" сутринта")
    assert f.text == ""


def test_typing_stops_for_good_when_the_app_changes():
    f = FakeField()
    t = FieldTyper(f)
    t.append("едно")
    f.pid = 2
    assert not t.append(" две")
    f.pid = 1
    assert not t.append(" три")
    assert f.text == t.typed == "едно"


# ---- LiveSession --------------------------------------------------------------

def _run_session(mode, hyps, field=None, can_type=lambda: True, lead=""):
    """Drive the real thread through `hyps`, one transcript per pass."""
    cfg = FlowConfig(live_mode=mode)
    passes = iter(range(1, 1000))
    done = threading.Event()
    left = list(hyps)

    def snapshot():  # one more second of "speech" every time
        return np.full(16_000 * next(passes), 0.1, dtype=np.float32)

    def transcribe(_audio):
        if len(left) == 1:
            done.set()
        return left.pop(0) if left else hyps[-1]

    shown = []
    s = LiveSession(cfg, snapshot, transcribe, lambda c, t: shown.append((c, t)),
                    FieldTyper(field) if field else None, can_type, lambda: lead)
    s.start()
    assert done.wait(10)
    time.sleep(0.05)
    s.stop()
    s.join()
    return s, shown


HYPS = ["Искам да", "Искам да добавим нова", "Искам да добавим нова функция днес"]


def test_hud_mode_previews_and_never_types():
    s, shown = _run_session("hud", HYPS)
    assert shown[0] == ("", "Искам да")
    assert shown[-1] == ("Искам да добавим нова", "функция днес")
    assert s.typed == ""


def test_field_mode_types_confirmed_then_replaces():
    f = FakeField("Преди.")
    s, shown = _run_session("field", HYPS, f, lead=" ")
    assert f.text == "Преди. Искам да добавим нова"
    assert shown == []
    assert s.finish("Искам да добавим нова функция днес", "Искам нова функция днес.")
    assert f.text == "Преди." + s.typed == "Преди. Искам нова функция днес."


def test_raw_mode_only_appends_the_tail():
    f = FakeField()
    s, _ = _run_session("field-raw", HYPS, f)
    raw = "Искам да добавим нова функция днес."
    assert s.finish(raw, raw)
    assert f.text == raw and f.deleted == 0


def test_raw_tail_after_a_typed_full_stop_is_capitalized():
    f = FakeField()
    hyps = ["в четвъртък. Ако си", "в четвъртък. Ако си"]
    s, _ = _run_session("field-raw", hyps, f)
    assert f.text == "в четвъртък."
    assert s.finish("в четвъртък, ако си свободен.", "")
    assert f.text == "в четвъртък. Ако си свободен."


def test_undo_restores_the_field():
    f = FakeField("Преди.")
    s, _ = _run_session("field", HYPS, f, lead=" ")
    assert s.undo() and f.text == "Преди."


def test_undo_works_right_after_the_esc_that_asked_for_it():
    f = FakeField("Преди.")
    s, _ = _run_session("field", HYPS, f, lead=" ")
    f.esc_age = 0.0
    assert s.undo() and f.text == "Преди."


def test_raw_tail_is_not_added_after_a_key_press():
    f = FakeField()
    s, _ = _run_session("field-raw", HYPS, f)
    typed, f.key_age = f.text, 0.0
    raw = "Искам да добавим нова функция днес."
    assert not s.finish(raw, raw)
    assert f.text == typed


def test_untypable_target_falls_back_to_preview():
    f = FakeField()
    s, shown = _run_session("field", HYPS, f, can_type=lambda: None)
    assert f.text == s.typed == "" and shown


def test_words_wait_until_typing_is_allowed():
    f = FakeField()
    _, shown = _run_session("field", HYPS, f, can_type=lambda: False)
    assert f.text == "" and shown == []


def test_silence_is_never_transcribed():
    transcribe = Mock()
    s = LiveSession(FlowConfig(), lambda: np.zeros(48_000, np.float32), transcribe, Mock())
    s.start()
    time.sleep(0.6)
    s.stop()
    s.join()
    transcribe.assert_not_called()


# ---- a long recording ------------------------------------------------------------

RATE = 16_000


def _speech(seconds, word_s=0.5):
    """A "word" every half a second: 0.3 s of sound whose level is its number,
    then a gap. _hear() reads them back."""
    audio = np.zeros(int(seconds * RATE), np.float32)
    for i in range(int(seconds / word_s)):
        at = int(i * word_s * RATE)
        audio[at:at + int(0.3 * RATE)] = 0.1 + i / 1000
    return audio


def _hear(audio):
    loud = np.concatenate(([0.0], audio, [0.0])) > 0.05
    starts = np.flatnonzero(~loud[:-1] & loud[1:])
    return " ".join(f"w{round((float(audio[s]) - 0.1) * 1000)}" for s in starts)


def _long_session(audio, mode="hud", field=None, hear=_hear, step_s=2.0):
    """Feed `audio` to the real thread, `step_s` more at every look."""
    at, passes, shown, done = [0], [], [], threading.Event()

    def snapshot():
        at[0] = min(at[0] + int(step_s * RATE), audio.size)
        return audio[:at[0]]

    def transcribe(piece):
        passes.append(piece.size / RATE)
        return hear(piece)

    def show(confirmed, tentative):
        shown.append((confirmed + " " + tentative).split())
        if at[0] >= audio.size:
            done.set()

    s = LiveSession(FlowConfig(live_mode=mode), snapshot, transcribe, show,
                    FieldTyper(field) if field else None)
    s.start()
    if field is None:
        assert done.wait(20)
    else:
        until = time.monotonic() + 20
        while at[0] < audio.size and time.monotonic() < until:
            time.sleep(0.005)
        time.sleep(0.05)
    s.stop()
    s.join()
    return s, passes, shown


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr("flow.live._POLL_S", 0.001)


def test_passes_stay_short_and_no_shown_word_is_lost(fast):
    audio = _speech(180)
    s, passes, shown = _long_session(audio)
    assert max(passes) <= 27.0  # 25 s and one more step
    everything = _hear(audio).split()
    for words in shown:
        assert words == everything[:len(words)]
    assert [len(w) for w in shown] == sorted(len(w) for w in shown)
    assert shown[-1] == everything
    confirmed = s._agreement.committed
    assert len(confirmed) > 350 and confirmed == everything[:len(confirmed)]


def test_a_long_recording_is_typed_once_and_in_order(fast):
    audio, f = _speech(120), FakeField()
    s, passes, _ = _long_session(audio, "field-raw", f)
    everything = _hear(audio)
    assert max(passes) <= 27.0 and len(f.text.split()) > 200
    assert everything.startswith(f.text)
    assert s.finish(everything, everything) and f.text == everything and f.deleted == 0


def test_words_respelled_at_the_cut_are_not_typed_twice(fast):
    """Without its context Whisper writes the first word differently."""
    def hear(piece):
        words = _hear(piece).split()
        return " ".join([words[0].upper() + ",", *words[1:]])

    f = FakeField()
    _long_session(_speech(120), "field-raw", f, hear)
    numbers = [int("".join(c for c in w if c.isdigit())) for w in f.text.split()]
    assert numbers == list(range(len(numbers))) and len(numbers) > 200


@pytest.mark.parametrize("seed", range(4))
def test_noise_that_changes_the_spelling_costs_no_words(fast, seed):
    """Every pass spells some words differently, and most words are common ones
    that come again and again."""
    spoken, noise = random.Random(seed), random.Random(seed + 100)
    names = [spoken.choice("на да и ли се ще как по от че го с".split()) for _ in range(400)]

    def hear(piece):
        return " ".join(names[int(w[1:])] if noise.random() > 0.1 else f"х{noise.random()}"
                        for w in _hear(piece).split())

    audio, f = _speech(170), FakeField()
    s, _, _ = _long_session(audio, "field-raw", f, hear)
    assert len(f.text.split()) > 250
    everything = hear(audio)
    assert s.finish(everything, everything)
    assert abs(len(f.text.split()) - 340) <= 4


@pytest.mark.parametrize("mode", ["hud", "field-raw"])
@pytest.mark.parametrize("side", ["before", "after"])
def test_a_word_dropped_at_the_cut_stays(fast, mode, side):
    last = [0]

    def hear(piece):
        words, shorter = _hear(piece).split(), piece.size < last[0]
        last[0] = piece.size if side == "before" or not shorter else last[0]
        if side == "before" and shorter:   # the piece in front of the cut
            words = words[:-1]
        elif side == "after" and words[0] != "w0":
            words = words[1:]
        return " ".join(words)

    audio, f = _speech(70), FakeField() if mode == "field-raw" else None
    _, passes, shown = _long_session(audio, mode, f, hear)
    everything = _hear(audio).split()
    words = f.text.split() if f else shown[-1]
    assert max(passes) <= 27.0 and len(words) > 110 and words == everything[:len(words)]


def test_a_long_silence_is_not_decoded(fast):
    audio = np.concatenate([_speech(20), np.zeros(100 * RATE, np.float32), _speech(10)])
    _, passes, shown = _long_session(audio)
    assert max(passes) <= 27.0
    assert len(shown[-1]) == 60


def test_a_stretch_left_out_in_front_of_the_cut_stays(fast):
    sizes = [0]

    def names(piece):
        return [w[::-1] for w in _hear(piece).split()]  # so that they begin differently

    def hear(piece):
        sizes.append(piece.size)
        words = names(piece)
        if piece.size < sizes[-2]:  # the piece in front of a cut
            del words[4:12]
        return " ".join(words)

    audio = _speech(60)
    _, _, shown = _long_session(audio, hear=hear)
    assert shown[-1] == names(audio)


@pytest.mark.parametrize("times", [1, 1000])
def test_there_is_no_cut_behind_speech_that_is_not_made_out(fast, times):
    """The piece in front of a cut brings no words, though the whole does."""
    sizes, unheard = [0], []

    def hear(piece):
        sizes.append(piece.size)
        if piece.size < sizes[-2] and len(unheard) < times:
            unheard.append(len(sizes) - 1)
            return ""
        return _hear(piece)

    audio = _speech(60)
    _, passes, shown = _long_session(audio, hear=hear)
    at = unheard[0]
    assert sizes[at + 1] > sizes[at - 1]  # the next pass still begins where it did
    assert max(passes) <= 52.0            # but not for ever
    if times == 1:
        assert shown[-1] == _hear(audio).split()


@pytest.mark.parametrize("mode, times", [
    ("hud", 1), ("hud", 3), ("field-raw", 1), ("field-raw", 3), ("field-raw", 1000)])
def test_a_cut_behind_which_nothing_is_made_out_is_undone(fast, mode, times):
    """Whisper may answer with nothing when a piece begins in a bad place."""
    bad = []

    def hear(piece):
        first = _hear(piece).split()[0]
        if first != "w0" and first not in bad and len(bad) < times and piece.size > 9 * RATE:
            bad.append(first)
        return "" if first in bad else _hear(piece)

    audio, f = _speech(80), FakeField() if mode == "field-raw" else None
    everything = _hear(audio)
    s, passes, shown = _long_session(audio, mode, f, hear, step_s=1.0)
    assert bad and max(passes) <= 52.0
    if times == 1000:
        return  # there is no good place
    assert max(passes) <= 32.0
    if f is None:
        assert " ".join(shown[-1]) == everything
    else:
        assert len(f.text.split()) > 130 and everything.startswith(f.text)
        assert s.finish(everything, everything) and f.text == everything


def test_raw_mode_does_not_pass_over_a_long_gap():
    """What was never typed cannot be added before the words behind it."""
    said = [f"{c}{i}" for i, c in enumerate("абвгдежзик" * 6)]
    f = FakeField()
    heard = " ".join(said[:10] + said[30:50])
    s, _ = _run_session("field-raw", [heard, heard], f)
    typed = f.text
    assert not s.finish(" ".join(said), "") and s.gap
    assert f.text == typed
    s, _ = _run_session("field-raw", [heard, heard], f := FakeField())
    raw = " ".join(said[:10] + said[24:])  # a few words are no reason
    assert s.finish(raw, "") and not s.gap and f.text.endswith(said[-1])


# ---- recorder / pipeline ------------------------------------------------------

def test_recorder_snapshot_does_not_consume():
    from flow.audio import Recorder

    r = Recorder()
    assert r.snapshot().size == 0
    r._callback(np.ones((160, 1), np.float32), 160, None, None)
    r._callback(np.ones((160, 1), np.float32), 160, None, None)
    assert r.snapshot().size == 320 == r.snapshot().size == r.stop().size


def test_pipeline_without_cleanup(monkeypatch):
    from flow import __main__ as main

    monkeypatch.setattr(main.stt, "transcribe", lambda *a, **k: {
        "text": "суров текст", "language": "bg", "detected_language": "bg",
        "detect_time_s": 0.0, "decode_time_s": 0.1})
    clean = Mock()
    monkeypatch.setattr(main.cleanup, "clean_transcript", clean)
    r = main.run_pipeline(np.full(16_000, 0.1, np.float32), clean=False)
    assert r.has_text and r.cleaned_text == "суров текст"
    clean.assert_not_called()


# ---- mac shell ----------------------------------------------------------------

flow_app = pytest.importorskip("flow.app", reason="mac shell deps not installed")


def test_settings_round_trip_and_validation(tmp_path):
    path = tmp_path / "settings.json"
    flow_app.save_settings(FlowConfig(live_mode="field-raw"), str(path))
    fresh = FlowConfig()
    flow_app.load_settings(fresh, str(path))
    assert fresh.live_mode == "field-raw"
    path.write_text(json.dumps({"live_mode": "bogus"}), encoding="utf-8")
    fresh = FlowConfig()
    flow_app.load_settings(fresh, str(path))
    assert fresh.live_mode == "hud"


def test_menu_offers_every_mode():
    from flow.live import LIVE_MODES

    assert tuple(k for k, _ in flow_app._live_modes()) == LIVE_MODES


def _app(monkeypatch, status="ok", cleaned="Чисто."):
    import flow.__main__ as main

    app = flow_app.FlowApp.__new__(flow_app.FlowApp)
    app.config = FlowConfig()
    app._hud = Mock()
    app._last_inserted, app._last_target, app._last_time = "Преди.", None, 0.0
    app._state = "processing"
    app._rec_lock = threading.Lock()
    app._recording_active = False
    app._deferred, app._kept_until, app._llm_down = [], 0.0, None
    app._heard, app._job_count, app._abandoned = {}, 0, False
    app._clipboard_refused = False
    app._jobs = queue.Queue()
    app._unfinished = 0
    app._unfinished_lock = threading.Lock()
    monkeypatch.setattr(flow_app, "_play", Mock())
    pipeline = Mock(return_value=main.PipelineResult(
        status=status, language="bg", detected_language="bg", raw_text="сурово",
        cleaned_text=cleaned, timings={"total_s": 1.0}))
    monkeypatch.setattr(main, "run_pipeline", pipeline)
    from flow import insert

    monkeypatch.setattr(insert, "paste_text", Mock(return_value="pasted"))
    monkeypatch.setattr(insert, "set_clipboard", Mock())
    app._undelivered = Undelivered(insert.set_clipboard, lambda: False)
    monkeypatch.setattr(insert, "lead_in", lambda last, _target, _time: " " if last else "")
    return app, pipeline, insert


def _session(typed, mode="field", finish=True):
    s = Mock(mode=mode, typed=typed, gap=False)
    s.finish.return_value = finish
    return s


AUDIO = np.full(16_000, 0.1, np.float32)


def test_worker_replaces_live_text_instead_of_pasting(monkeypatch):
    app, pipeline, insert = _app(monkeypatch)
    s = _session(" суров")
    app._handle_job(AUDIO, ("text", "f"), s)
    s.finish.assert_called_once_with("сурово", "Чисто.")
    insert.paste_text.assert_not_called()
    assert pipeline.call_args.kwargs["clean"] is True


def test_worker_pastes_when_nothing_was_typed_live(monkeypatch):
    app, pipeline, insert = _app(monkeypatch)
    app._handle_job(AUDIO, ("text", "f"), _session("", mode="field-raw"))
    assert insert.paste_text.call_args.args[0] == " Чисто."
    assert pipeline.call_args.kwargs["clean"] is False


def test_worker_keeps_full_text_when_field_is_lost(monkeypatch):
    app, _, insert = _app(monkeypatch)
    app._handle_job(AUDIO, ("text", "f"), _session("суров", finish=False))
    insert.set_clipboard.assert_called_once_with("Чисто.")
    assert "клипборда" in app._hud.show.call_args.args[0]


@pytest.mark.parametrize("audio, status", [(None, "ok"), (AUDIO, "hallucination")])
def test_cancel_and_noise_take_the_live_text_back(monkeypatch, audio, status):
    app, _, insert = _app(monkeypatch, status=status)
    s = _session("суров")
    app._handle_job(audio, ("text", "f"), s)
    s.undo.assert_called_once()
    insert.paste_text.assert_not_called()


def test_worker_counts_jobs_down_even_on_errors(monkeypatch):
    app, _, _ = _app(monkeypatch)
    app._handle_job = Mock(side_effect=[RuntimeError("x"), None])
    app._enqueue((AUDIO, ("text", "f"), None))
    app._enqueue((AUDIO, ("text", "f"), None))
    assert app._unfinished == 2
    app._jobs.put(None)
    app._worker()
    assert app._unfinished == 0 and app._handle_job.call_count == 2


def test_worker_uses_the_parts_decoded_ahead(monkeypatch):
    app, pipeline, _ = _app(monkeypatch)
    ahead = Mock()
    ahead.finish.return_value = {"text": "части"}
    app._handle_job(AUDIO, ("text", "f"), None, ahead)
    assert pipeline.call_args.kwargs["transcribe"](AUDIO) == {"text": "части"}
    ahead.finish.assert_called_once_with(AUDIO)


@pytest.mark.parametrize("mode, accurate", [("field", True), ("field-raw", False)])
def test_worker_recognizes_with_the_model_of_the_mode(monkeypatch, mode, accurate):
    from flow import stt

    app, pipeline, _ = _app(monkeypatch)
    heard = Mock(return_value={"text": "чуто"})
    monkeypatch.setattr(stt, "transcribe", heard)
    app._handle_job(AUDIO, ("text", "f"), _session("", mode=mode))
    pipeline.call_args.kwargs["transcribe"](AUDIO)
    assert heard.call_args.kwargs == {"config": app.config, "accurate": accurate}
