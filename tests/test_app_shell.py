"""The Mac shell around the pipeline (flow/app.py): boot, recording, results,
quit and settings — headless, with everything outside the process faked."""
import json
import os
import socket
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="mac only")
flow_app = pytest.importorskip("flow.app", reason="mac shell deps not installed")
Quartz = pytest.importorskip("Quartz")

from flow import audio as audio_mod  # noqa: E402
from flow import cleanup, focus, hotkey, i18n, insert, llm_service, logfile, stt  # noqa: E402
from flow.config import FlowConfig  # noqa: E402
from flow.platform_darwin import insert_mac, user_input_mac  # noqa: E402

AUDIO = np.full(16_000, 0.1, np.float32)
TEXT = ("text", "field")
HERE, ELSEWHERE = insert_mac.Target(1, "a"), insert_mac.Target(2, "b")
REAL_CLEAN = cleanup.clean_transcript


def until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


class FakeHUD:
    def __init__(self):
        self.pills = []

    def show(self, text, color="white", hide_after=None):
        self.pills.append((text, color))

    def show_live(self, confirmed, tentative, head="● ", color="red"):
        self.pills.append((head + confirmed + "|" + tentative, color))

    def hide(self):
        self.pills.append(("", "hidden"))

    @property
    def last(self):
        return self.pills[-1][0]


class FakeRecorder:
    overflows, start_delay_s, truncated, captured_s = 0, 0.0, False, 0.0

    def __init__(self, _config=None):
        self.start, self.cancel = Mock(), Mock()

    def stop(self):
        return AUDIO

    def snapshot(self):
        return AUDIO


@pytest.fixture
def app(monkeypatch, tmp_path):
    from PyObjCTools import AppHelper

    language = i18n.get_language()
    monkeypatch.chdir(tmp_path)  # settings.json
    monkeypatch.setattr(flow_app, "HUD", FakeHUD)
    monkeypatch.setattr(flow_app.rumps, "Timer", lambda *_a: SimpleNamespace(start=lambda: None))
    monkeypatch.setattr(flow_app.rumps, "quit_application", Mock())
    monkeypatch.setattr(AppHelper, "callAfter", lambda f, *a: f(*a))
    monkeypatch.setattr(flow_app, "_play", Mock())
    monkeypatch.setattr(flow_app, "request_accessibility", lambda: True)
    monkeypatch.setattr(flow_app, "request_input_monitoring", lambda: True)
    monkeypatch.setattr(flow_app.FlowApp, "_boot", lambda self: None)
    monkeypatch.setattr(audio_mod, "Recorder", FakeRecorder)
    monkeypatch.setattr(focus, "focused_text_target", lambda: TEXT)
    monkeypatch.setattr(hotkey, "PushToTalk", lambda *a: Mock())
    monkeypatch.setattr(stt, "available_choices", lambda _c: {"auto", "whisper-turbo"})
    monkeypatch.setattr(stt, "resolve_accurate_model", lambda _c: None)
    monkeypatch.setattr(stt, "warm_up", lambda _c: 0.1)
    monkeypatch.setattr(stt, "switch_engine", lambda _c: 0.1)
    monkeypatch.setattr(stt, "transcribe", lambda *_a, **_k: heard("Среща утре"))
    monkeypatch.setattr(cleanup, "warm_up", Mock(return_value=0.1))
    monkeypatch.setattr(cleanup, "prime", Mock())
    monkeypatch.setattr(cleanup, "clean_transcript",
                        Mock(return_value=cleanup.CleanupResult("Среща утре.", "", False, None, 0.1)))
    monkeypatch.setattr(llm_service, "ensure_running", Mock(return_value=False))
    monkeypatch.setattr(llm_service, "stop", Mock())
    monkeypatch.setattr(insert, "front_target", lambda: HERE)
    monkeypatch.setattr(insert, "text_before_caret", lambda: None)
    monkeypatch.setattr(insert, "paste_text", Mock(return_value="pasted"))
    monkeypatch.setattr(insert, "paste_remote", Mock(return_value="clipboard-only"))
    monkeypatch.setattr(insert, "set_clipboard", Mock())
    monkeypatch.setattr(insert, "get_clipboard", lambda: "нещо чуждо")
    monkeypatch.setattr(insert, "seconds_since_input", lambda esc=True: 1e9)
    monkeypatch.setattr(user_input_mac.keys, "start", Mock())
    monkeypatch.setattr(user_input_mac.keys, "_paste_at", 0.0)
    app = flow_app.FlowApp(FlowConfig(live_mode="off", ui_language="bg"))
    app._list_ollama_models = lambda: ["todorov/bggpt:latest"]
    app._recorder = FakeRecorder()
    app._state = "ready"
    yield app
    app._quitting, app._recording_active = True, False  # ends its threads
    app._llm_wake.set()
    app._undelivered.clear()
    i18n.set_language(language)
    logfile.set_with_text(False)


def later(app):
    """The pill on screen has had its time."""
    app._kept_until = 0.0
    app._tick(None)


def heard(text):
    return stt.SttResult(text=text, language="bg", detected_language="bg",
                         detect_time_s=0.0, decode_time_s=0.0)


def dictate(app, held=1.0):
    app._on_start()
    app._on_stop(held)


def work(app):
    """Run the queued jobs, as the worker thread does."""
    app._jobs.put(None)
    app._worker()


# ---- where the text goes ------------------------------------------------------

def test_the_text_belongs_where_the_key_was_released(app, monkeypatch):
    dictate(app)
    monkeypatch.setattr(insert, "front_target", lambda: ELSEWHERE)
    insert.paste_text.return_value = "other-app"
    work(app)
    assert insert.paste_text.call_args.kwargs["target"] == HERE
    text, color = app._hud.pills[-1]
    assert "Прозорецът се смени" in text and "клипборда" in text and "✓" not in text
    assert color == "orange"
    assert "Pop" not in str(flow_app._play.call_args_list)
    assert app._last_inserted == ""


def test_a_silent_clipboard_is_not_called_a_permission(app):
    insert.paste_text.return_value = "clipboard-error"
    insert.set_clipboard.side_effect = OSError("hung")
    dictate(app)
    work(app)
    assert "Клипбордът не отговори" in app._hud.last and "Клипбордът" in app._status_text
    assert "Accessibility" not in app._hud.last + app._status_text


def test_a_silent_clipboard_after_the_field_changed(app):
    insert.set_clipboard.side_effect = OSError("hung")
    session = Mock(mode="field", typed="среща")
    session.finish.return_value = False
    app._handle_job(AUDIO, TEXT, session)
    assert "Клипбордът не отговори" in app._hud.last


@pytest.mark.parametrize("before, target, lead", [
    ("Среща утре.", HERE, " "), ("", HERE, ""), ("Друго\n", HERE, ""), (None, ELSEWHERE, "")])
def test_space_only_right_behind_the_previous_dictation(app, monkeypatch, before, target, lead):
    dictate(app)
    work(app)
    assert insert.paste_text.call_args.args[0] == "Среща утре."
    monkeypatch.setattr(insert, "text_before_caret", lambda: before)
    monkeypatch.setattr(insert, "front_target", lambda: target)
    dictate(app)
    work(app)
    assert insert.paste_text.call_args.args[0] == lead + "Среща утре."


def test_live_text_keeps_the_language_of_a_longer_stretch(app, monkeypatch):
    """A later piece is heard without what came before it."""
    from flow import live
    made, asked = {}, []
    monkeypatch.setattr(live, "LiveSession", lambda _c, _s, transcribe, *a, **k:
                        made.update(transcribe=transcribe) or Mock())
    monkeypatch.setattr(stt, "transcribe",
                        lambda *_a, language=None, **_k: asked.append(language) or heard("Среща"))
    app.config.live_mode = "hud"
    app._start_live(app._recorder)
    for seconds in (5, 20, 9):
        assert made["transcribe"](np.zeros(seconds * 16_000, np.float32)) == "Среща"
    assert asked == [None, None, "bg"]


def test_live_text_uses_the_same_rule(app, monkeypatch):
    from flow import live
    made = {}
    monkeypatch.setattr(live, "LiveSession", lambda *a, **k: made.update(k) or Mock())
    session = Mock(mode="field", typed=" среща утре")
    session.finish.return_value = True
    app._handle_job(AUDIO, TEXT, session, None, HERE)
    app.config.live_mode = "hud"
    app._start_live(app._recorder)
    assert made["lead_in"]() == " "                    # a moment ago, same place
    monkeypatch.setattr(insert, "text_before_caret", lambda: "")
    assert made["lead_in"]() == ""


# ---- two dictations in a row ----------------------------------------------------

def test_a_result_does_not_cover_a_running_recording(app):
    dictate(app)
    app._on_start()
    before = list(app._hud.pills)
    work(app)
    insert.paste_text.assert_called_once()
    assert app._state == "recording" and app._hud.pills == before


def test_a_result_does_not_cover_the_next_one_in_line(app):
    dictate(app)
    dictate(app)
    app._handle_job(*app._jobs.get())
    assert app._state == "processing" and app._hud.last == "Обработва…"


def test_text_left_on_the_clipboard_is_told_after_the_recording(app):
    insert.paste_text.return_value = "other-app"
    dictate(app)
    app._on_start()
    work(app)
    app._tick(None)
    assert "Прозорецът" not in app._hud.last and app._state == "recording"
    insert.paste_text.return_value = "pasted"
    app._on_stop(1.0)
    app._tick(None)
    assert app._hud.last == "Обработва…"
    work(app)
    app._tick(None)
    assert app._hud.last == "✓ Вмъкнато"  # that has to be seen too
    later(app)
    assert "Прозорецът се смени" in app._hud.last and "клипборда" in app._status_text
    shown = len(app._hud.pills)
    app._tick(None)
    later(app)
    assert len(app._hud.pills) == shown and not app._deferred


@pytest.mark.parametrize("ends", ["inserted", "cancelled"])
def test_a_message_covered_by_the_next_recording_is_told_again(app, ends):
    def record():
        app._on_start()
        if ends == "cancelled":
            app._on_cancel()
        else:
            app._on_stop(1.0)
            work(app)

    insert.paste_text.return_value = "other-app"
    dictate(app)
    app._on_start()
    work(app)
    insert.paste_text.return_value = "pasted"
    app._on_stop(1.0)
    work(app)
    later(app)
    assert "По-ранна диктовка" in app._hud.last
    record()  # at once
    last = app._hud.last
    assert "По-ранна диктовка" not in last
    later(app)
    assert "По-ранна диктовка" in app._hud.last
    app._kept_until = 0.0  # seen, though the timer has not run since
    record()
    later(app)
    assert app._hud.last == last and not app._deferred


@pytest.mark.parametrize("what, told", [
    ("crash", "Грешка"), ("silence", "Тишина"), ("hallucination", "Само шум")])
def test_what_became_of_the_earlier_dictation_is_told(app, monkeypatch, what, told):
    from flow import __main__ as main
    good = main.run_pipeline
    first = Mock(side_effect=RuntimeError("x")) if what == "crash" else Mock(
        return_value=main.PipelineResult(status=what))
    monkeypatch.setattr(main, "run_pipeline", first)
    dictate(app)
    dictate(app)
    app._jobs.put(None)
    first_job = app._jobs.get()
    app._handle_job(*first_job)
    app._unfinished -= 1
    monkeypatch.setattr(main, "run_pipeline", good)
    app._worker()
    assert app._hud.last == "✓ Вмъкнато"
    later(app)
    assert "По-ранна диктовка" in app._hud.last and told in app._hud.last


def test_every_postponed_message_is_told(app, monkeypatch):
    app._unfinished = 2
    app._report(None, "⚠ Едно", "red", hide_after=0.1, keep=True)
    app._report(None, "⚠ Две", "red", hide_after=0.1, keep=True)
    app._report(None, "⚠ Две", "red", hide_after=0.1, keep=True)
    app._unfinished = 0
    app._tick(None)
    app._tick(None)
    assert app._hud.last.endswith("Едно")  # not wiped away by the next one
    time.sleep(0.12)
    app._tick(None)
    app._tick(None)
    later(app)
    assert [p[0][-3:] for p in app._hud.pills[-2:]] == ["дно", "Две"] and not app._deferred


def test_a_message_told_meanwhile_is_no_trouble(app):
    """_deferred may be emptied while the timer waits for the lock."""
    app._deferred = [(None, "Едно", "red", 1.0)]
    app._rec_lock = Mock(acquire=lambda blocking: app._deferred.clear() or True)
    app._tell_deferred()
    assert not app._hud.pills


# ---- text that could not be inserted ------------------------------------------

@pytest.fixture
def clipboard(monkeypatch):
    board = SimpleNamespace(text="", refuse=False)

    def put(text):
        if board.refuse:
            raise OSError("busy")
        board.text = text

    monkeypatch.setattr(insert, "set_clipboard", put)
    monkeypatch.setattr(insert, "get_clipboard", lambda: board.text)
    return board


def undelivered(app, text, status="other-app"):
    insert.paste_text.return_value = status
    cleanup.clean_transcript.return_value = cleanup.CleanupResult(text, "", False, None, 0.1)
    dictate(app)
    work(app)


def overlapping(app, *texts, verdict=("text", "field")):
    """Each dictation but the last ends while the next one is recorded."""
    app._on_start()
    for i, text in enumerate(texts):
        until(lambda: app._focus_verdict == verdict)
        app._on_stop(1.0)
        if i < len(texts) - 1:
            app._on_start()
        cleanup.clean_transcript.return_value = cleanup.CleanupResult(text, "", False, None, 0.1)
        work(app)


@pytest.mark.parametrize("status", ["other-app", "clipboard-only", "clipboard-error"])
def test_the_clipboard_holds_every_undelivered_dictation(app, clipboard, status):
    insert.paste_text.return_value = status
    overlapping(app, "Първа.", "Втора.", "Трета.")
    assert clipboard.text == "Първа.\nВтора.\nТрета."
    assert app._hud.last.endswith("· 3 диктовки")
    assert insert.paste_text.call_args.kwargs["leave"] is False
    assert "клипборда" in app._hud.last and "Клипбордът не" not in app._hud.last


def test_a_text_the_user_was_told_about_is_not_repeated(app, clipboard):
    """They may have said it again, so an old one must not come along."""
    undelivered(app, "Лично до Мария.")
    undelivered(app, "Среща в шест.")
    assert clipboard.text == "Среща в шест." and "диктовки" not in app._hud.last


def test_a_text_whose_message_is_still_to_come_is_not_dropped(app, clipboard):
    insert.paste_text.return_value = "other-app"
    dictate(app)
    app._on_start()
    work(app)
    insert.paste_text.return_value = "pasted"
    app._on_stop(1.0)
    work(app)  # "✓ Вмъкнато"; nothing has been said about the first one yet
    undelivered(app, "Трета.")
    assert clipboard.text == "Среща утре.\nТрета."


def test_words_missing_in_the_field_are_not_called_a_success(app, clipboard):
    session = Mock(mode="field-raw", typed="среща", gap=True)
    session.finish.return_value = False
    app._handle_job(AUDIO, TEXT, session)
    assert "липсват думи" in app._hud.last and "клипборда" in app._hud.last
    assert clipboard.text == "Среща утре"


def test_live_text_that_missed_its_field_joins_them(app, clipboard):
    undelivered(app, "Първа.")
    session = Mock(mode="field", typed="среща")
    session.finish.return_value = False
    app._handle_job(AUDIO, TEXT, session)
    assert clipboard.text == "Първа.\nПърва."


def press_v(flags):
    """The user's own key press, as the event tap reports it; nothing is posted."""
    event = Quartz.CGEventCreateKeyboardEvent(None, user_input_mac.KVK_ANSI_V, True)
    Quartz.CGEventSetFlags(event, flags)
    user_input_mac.keys._on_event(None, Quartz.kCGEventKeyDown, event, None)


@pytest.mark.parametrize("after", ["copied", "Cmd+V", "Ctrl+V"])
def test_what_the_user_has_dealt_with_is_not_repeated(app, clipboard, after):
    undelivered(app, "Първа.")
    if after == "copied":
        clipboard.text = "нещо чуждо"
    else:
        press_v(Quartz.kCGEventFlagMaskCommand if after == "Cmd+V" else Quartz.kCGEventFlagMaskControl)
    undelivered(app, "Втора.")
    assert clipboard.text == "Втора."


def dictated(app, monkeypatch, text, verdict, status="pasted"):
    monkeypatch.setattr(focus, "focused_text_target", lambda: verdict)
    insert.paste_text.return_value = status
    cleanup.clean_transcript.return_value = cleanup.CleanupResult(text, "", False, None, 0.1)
    app._on_start()
    until(lambda: app._focus_verdict == verdict)
    app._on_stop(1.0)


CELL, REMOTE = ("soft-no-text", "cell"), ("remote", "rdp")


def test_texts_that_were_pasted_do_not_pile_up_on_the_clipboard(app, clipboard, monkeypatch):
    for text in ("Едно.", "Две."):
        dictated(app, monkeypatch, text, CELL)
        work(app)
        assert clipboard.text == text and "Текстът е и в клипборда" in app._hud.last


def test_a_postponed_message_about_a_doubtful_field_is_true(app, clipboard, monkeypatch):
    monkeypatch.setattr(focus, "focused_text_target", lambda: CELL)
    insert.paste_text.return_value = "pasted"
    overlapping(app, "Първа.", "Втора.", verdict=CELL)
    later(app)
    assert "По-ранна диктовка: Няма поле? Текстът е и в клипборда" in app._hud.last
    assert clipboard.text == "Първа.\nВтора."


def test_a_message_the_user_has_followed_is_not_repeated(app, clipboard):
    insert.paste_text.return_value = "other-app"
    dictate(app)
    app._on_start()
    work(app)
    insert.paste_text.return_value = "pasted"
    app._on_stop(1.0)
    work(app)
    later(app)
    assert "По-ранна диктовка" in app._hud.last
    press_v(Quartz.kCGEventFlagMaskCommand)
    dictate(app)  # while the message is still on screen
    work(app)
    later(app)
    assert app._hud.last == "✓ Вмъкнато" and not app._deferred


def test_one_paste_answers_every_message_about_the_clipboard(app, clipboard):
    insert.paste_text.return_value = "other-app"
    overlapping(app, "Първа.", "Втора.", "Трета.")
    app._report(None, "⚠ Грешка", "red", keep=True, own_jobs=-1)
    later(app)
    assert "По-ранна диктовка" in app._hud.last and "Cmd+V" in app._hud.last
    press_v(Quartz.kCGEventFlagMaskCommand)
    later(app)
    assert app._hud.last.endswith("Грешка")  # nothing was pasted that answers this one


@pytest.fixture
def remote(clipboard, monkeypatch):
    def stage(text, _config):
        try:
            insert.set_clipboard(text)
        except OSError:
            return "clipboard-error"
        return "clipboard-only"

    monkeypatch.setattr(insert, "paste_remote", Mock(side_effect=stage))
    return clipboard


@pytest.mark.parametrize("first", ["remote", "missed its window"])
def test_remote_dictations_in_a_row_are_all_ready_to_paste(app, remote, monkeypatch, first):
    """The first one ends while the second is recorded."""
    dictated(app, monkeypatch, "Първа.", *((REMOTE,) if first == "remote" else (TEXT, "other-app")))
    app._on_start()
    until(lambda: app._focus_verdict[0] != "unknown")
    work(app)
    assert remote.text == "Първа."
    monkeypatch.setattr(app, "_focus_verdict", REMOTE)
    cleanup.clean_transcript.return_value = cleanup.CleanupResult("Втора.", "", False, None, 0.1)
    app._on_stop(1.0)
    work(app)
    assert "Готово за Ctrl+V" in app._hud.last and "2 диктовки" in app._hud.last
    later(app)
    assert "По-ранна диктовка" in app._hud.last
    assert remote.text == "Първа.\nВтора."  # so both messages are true
    insert.paste_remote.assert_called_with("Първа.\nВтора.", app.config)


@pytest.mark.parametrize("first", [REMOTE, TEXT])
def test_a_remote_dictation_does_not_bring_an_old_text_along(app, remote, monkeypatch, first):
    dictated(app, monkeypatch, "Лично до Мария.", first, "other-app")
    work(app)
    dictated(app, monkeypatch, "Рестартирай сървъра.", REMOTE)
    work(app)
    assert remote.text == "Рестартирай сървъра." and "диктовки" not in app._hud.last


def test_a_remote_dictation_follows_a_pasted_one_alone(app, remote, monkeypatch):
    dictated(app, monkeypatch, "Първа.", REMOTE)
    work(app)
    press_v(Quartz.kCGEventFlagMaskControl)
    dictated(app, monkeypatch, "Втора.", REMOTE)
    work(app)
    assert remote.text == "Втора."


def test_a_refused_remote_text_is_not_called_ready(app, remote, monkeypatch):
    remote.refuse = True
    dictated(app, monkeypatch, "Първа.", REMOTE)
    work(app)
    assert "пазя текста" in app._hud.last and "Готово" not in str(app._hud.pills)
    remote.refuse = False
    dictated(app, monkeypatch, "Втора.", REMOTE)
    work(app)
    assert remote.text == "Първа.\nВтора."


@pytest.mark.parametrize("recovers", [True, False])
def test_a_refused_text_is_kept_and_retried(app, clipboard, recovers):
    app._undelivered._EVERY_S, app._undelivered._FOR_S = 0.05, 0.3
    clipboard.refuse = True
    undelivered(app, "Първа.", "clipboard-error")
    assert "пазя текста" in app._hud.last
    clipboard.refuse = not recovers
    app._kept_until = 0.0
    until(lambda: "пазя текста" not in app._hud.last)
    assert ("Текстът вече е в клипборда" in app._hud.last) == recovers
    assert ("не се запази" in app._hud.last) != recovers
    assert clipboard.text == ("Първа." if recovers else "")


def test_quit_tries_once_more_with_a_refused_text(app, clipboard, quick):
    clipboard.refuse = True
    undelivered(app, "Първа.", "clipboard-error")
    clipboard.refuse, app._kept_until = False, 0.0
    quit_and_wait(app)
    assert clipboard.text == "Първа." and "в клипборда" in app._hud.last


def test_a_crashed_job_does_not_leave_processing(app):
    app._on_start()
    app._live = Mock(mode="hud", typed="", join=Mock(side_effect=RuntimeError("x")))
    app._on_stop(1.0)
    work(app)
    assert app._state == "ready" and "Грешка" in app._hud.last


# ---- the helper that decodes ahead ----------------------------------------------

def test_no_text_field_stops_the_decoding_ahead(app, monkeypatch):
    monkeypatch.setattr(focus, "focused_text_target", lambda: ("no-text", "desktop"))
    ahead = Mock()
    monkeypatch.setattr(app, "_start_ahead", lambda _r: setattr(app, "_ahead", ahead))
    app._on_start()
    until(lambda: "Няма избрано" in app._hud.last)
    app._recorder.cancel.assert_called_once()
    ahead.stop.assert_called_once()
    assert app._ahead is None


def test_a_new_recording_stops_a_forgotten_helper(app):
    app._ahead = old = Mock()
    app._start_ahead(app._recorder)
    old.stop.assert_called_once()


# ---- time limit -------------------------------------------------------------------

@pytest.mark.parametrize("live", [False, True])
def test_countdown_then_stop_at_the_limit(app, live):
    app._on_start()
    if live:
        app._live_shown = ("среща", "утре")
    app._recorder.captured_s = app.config.max_recording_s - 8.5
    until(lambda: "още 9 s" in app._hud.last)
    assert ("среща|утре" in app._hud.last) == live
    app._recorder.captured_s = app.config.max_recording_s - 7.5
    until(lambda: "още 8 s" in app._hud.last)
    app._recorder.captured_s = app.config.max_recording_s
    until(lambda: app._jobs.qsize() == 1)
    assert "3 мин" in app._hud.last and app._state == "processing"
    app._on_stop(200.0)  # the key is released at last
    assert app._jobs.qsize() == 1


def test_the_limit_of_an_old_recording_leaves_the_new_one_alone(app):
    app._on_start()
    app._on_stop(180.0, app._rec_gen - 1)
    assert app._recording_active


def test_the_next_recording_starts_without_a_countdown(app):
    app._seconds_left = 3
    app._on_start()
    assert app._hud.last == "● Записва…"


# ---- without the AI model -----------------------------------------------------------

def test_dictation_works_without_the_ai_model_until_it_comes_back(app, monkeypatch):
    monkeypatch.setattr(flow_app, "_LLM_RETRY_MAX_S", 0.05)
    cleanup.warm_up.side_effect = cleanup.CleanupWarmupError("URLError: refused")
    models = [None]
    app._list_ollama_models = lambda: models[0]
    app._start_up()
    assert app._state == "ready" and app._ptt is not None
    assert "без чистене: Ollama не отговаря" in app._status_text
    assert app._hud.pills[-1][1] == "orange"
    icon = app._status_icon = Mock()
    app._tick(None)
    assert icon.update.call_args.args[0] == "degraded"

    dictate(app)
    until(lambda: app._unfinished == 0)
    cleanup.clean_transcript.assert_not_called()  # it would wait for a dead server
    assert insert.paste_text.call_args.args[0] == "Среща утре"
    assert "без чистене (Ollama не отговаря)" in app._hud.last

    models[0] = ["todorov/bggpt:latest", "llama3.2:3b"]
    cleanup.warm_up.side_effect = None
    until(lambda: app._llm_down is None and "Готово — задръж" in app._status_text)
    until(lambda: "диктовките вече се чистят" in app._hud.last)
    assert set(app._model_items) == set(models[0])
    assert llm_service.ensure_running.call_count >= 2


def test_ollama_dying_later_is_noticed_from_a_real_refusal(app, monkeypatch):
    with socket.socket() as s:  # a port nobody listens on
        s.bind(("127.0.0.1", 0))
        app.config.ollama_url = f"http://127.0.0.1:{s.getsockname()[1]}/v1/chat/completions"
    monkeypatch.setattr(cleanup, "clean_transcript", REAL_CLEAN)
    dictate(app)
    work(app)
    assert app._llm_down and app._llm_wake.is_set()
    assert "URLError" not in app._hud.last and "Ollama не отговаря" in app._hud.last


@pytest.mark.parametrize("reason", ["Timeout after 30.0s: x", "HTTP 404: no such model",
                                    "Connection failed: ConnectionResetError()"])
def test_no_answer_counts_as_down(app, reason):
    cleanup.clean_transcript.return_value = cleanup.CleanupResult("Среща", None, True, reason, 1.0)
    dictate(app)
    work(app)
    assert app._llm_down is not None


def test_the_reason_in_the_pill_ends_with_a_whole_word(app):
    app.config.ollama_model = "todorov/bggpt-gemma"
    app._llm_down = app._llm_problem(RuntimeError("404"))
    dictate(app)
    work(app)
    assert app._hud.last == "Вмъкнато без чистене (моделът todorov/bggpt-gemma липсва)"
    assert flow_app._short("едно две три, четири", 14) == "едно две три…"
    assert flow_app._short("едно две", 8) == "едно две"


def test_a_rejected_answer_does_not(app):
    cleanup.clean_transcript.return_value = cleanup.CleanupResult(
        "Среща", "x", True, "AI моделът изпусна думи", 1.0)
    dictate(app)
    work(app)
    assert app._llm_down is None and "изпусна думи" in app._hud.last


def test_picking_a_model_brings_the_cleanup_back(app):
    app._llm_lost()
    app.set_ollama_model("llama3.2:3b")
    until(lambda: "Модел готов" in app._hud.last)
    assert app._llm_down is None and "llama3.2:3b" in app._status_text
    llm_service.ensure_running.assert_called()


@pytest.mark.parametrize("state", ["ready", "error", "warming", "perm"])
@pytest.mark.parametrize("works", [True, False])
def test_the_pill_of_a_picked_model_never_hangs(app, state, works):
    app._state = state
    if not works:
        cleanup.warm_up.side_effect = cleanup.CleanupWarmupError("HTTP 500: x")
    app.set_ollama_model("todorov/bggpt")
    until(lambda: "зареждане" not in app._hud.last)
    assert ("готов" if works else "не тръгна") in app._hud.last


def test_a_missing_model_is_named(app):
    app.config.ollama_model = "llama3.2:3b"
    assert "llama3.2:3b липсва" in app._llm_problem(RuntimeError("404"))[0]


def test_ollama_is_asked_without_a_proxy(app, monkeypatch):
    from flow import local_http
    del app._list_ollama_models
    get = Mock(return_value={"models": [{"name": "b"}, {"name": "a"}]})
    monkeypatch.setattr(local_http, "get_json", get)
    assert app._list_ollama_models() == ["a", "b"]
    assert get.call_args.args[0] == "http://localhost:11434/api/tags"


# ---- boot ---------------------------------------------------------------------------

def test_another_speech_model_can_be_picked_when_the_first_fails(app, monkeypatch):
    monkeypatch.setattr(stt, "warm_up", Mock(side_effect=RuntimeError("no such file")))
    boot = threading.Thread(target=app._start_up, daemon=True)
    boot.start()
    until(lambda: app._state == "error")
    assert "Разпознаване на реч" in app._status_text and app._ptt is None
    app._sync_menu()
    assert not app._stt_menu._menuitem.isHidden()
    app.set_stt_engine("whisper-turbo")
    boot.join(5.0)
    assert app._state == "ready" and app._ptt is not None


def test_the_only_speech_model_can_be_tried_again(app):
    app._stt_available, app._speech_failed = {"auto"}, True
    app._sync_menu()
    assert not app._stt_menu._menuitem.isHidden()
    app.set_stt_engine("auto")
    assert app._speech_loaded.wait(5.0) and not app._speech_failed


def test_an_unexpected_boot_error_is_visible(monkeypatch):
    app = flow_app.FlowApp.__new__(flow_app.FlowApp)
    app._hud = FakeHUD()
    app._start_up = Mock(side_effect=AttributeError("boom"))
    app._boot()
    assert app._state == "error" and "не тръгна" in app._status_text and app._hud.pills


def test_log_writes_are_protected_before_anything_else(monkeypatch):
    class First(Exception):
        pass

    monkeypatch.setattr(logfile, "protect_streams", Mock(side_effect=First))
    monkeypatch.setattr(flow_app, "FlowApp", Mock())
    monkeypatch.setattr("flow.singleinstance.acquire", Mock(return_value=False))
    with pytest.raises(First):
        flow_app.main()


def test_the_log_is_rotated_at_start(monkeypatch):
    calls = []
    monkeypatch.setattr(logfile, "protect_streams", lambda: calls.append("protect"))
    monkeypatch.setattr(logfile, "rotate", calls.append)
    monkeypatch.setattr("flow.singleinstance.acquire", lambda: True)
    monkeypatch.setattr(flow_app.signal, "signal", Mock())
    monkeypatch.setattr("flow.platform_darwin.keylayout_mac.prime", Mock())
    monkeypatch.setattr(flow_app, "FlowApp", Mock())
    flow_app.main()
    assert calls == ["protect", flow_app.paths.log_path()]


# ---- the log ---------------------------------------------------------------------------

@pytest.mark.parametrize("wanted", [False, True])
@pytest.mark.parametrize("kind", ["paste", "remote", "live", "noise"])
def test_dictated_text_reaches_the_log_only_when_asked(app, monkeypatch, capsys, wanted, kind):
    app.set_log_dictations(wanted)
    if kind == "noise":
        monkeypatch.setattr(stt, "is_hallucination", lambda _t: True)
    session = Mock(mode="field", typed="среща") if kind == "live" else None
    app._handle_job(AUDIO, ("remote", "rdp") if kind == "remote" else TEXT, session)
    out = capsys.readouterr().out
    assert ("Среща утре" in out) == wanted
    assert "знака" in out or wanted


def test_log_dictations_is_saved_and_loaded(app):
    app._toggle_log_dictations()
    assert app._log_text_item.state == 1
    assert json.loads(open("settings.json", encoding="utf-8").read())["log_dictations"] is True
    logfile.set_with_text(False)
    fresh = flow_app.FlowApp(FlowConfig())
    assert fresh.config.log_dictations and fresh._log_text_item.state == 1
    assert logfile.text("проба") == "проба"


# ---- quit ---------------------------------------------------------------------------------

@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(flow_app, "_QUIT_WAIT_S", 0.2)
    monkeypatch.setattr(flow_app, "_QUIT_NOTE_S", 0.0)


def run_worker(app):
    worker = threading.Thread(target=app._worker, daemon=True)
    worker.start()
    return worker


def quit_and_wait(app):
    app._graceful_quit()
    until(lambda: flow_app.rumps.quit_application.called)


def test_quit_saves_recognized_text_that_is_still_being_cleaned(app, quick):
    go_on = threading.Event()
    cleaned = cleanup.clean_transcript.return_value
    cleanup.clean_transcript.side_effect = lambda *_a: go_on.wait(10) and cleaned
    worker = run_worker(app)
    dictate(app)
    quit_and_wait(app)
    insert.set_clipboard.assert_called_once_with("Среща утре")
    assert "клипборда" in app._hud.last
    llm_service.stop.assert_called_once()
    go_on.set()
    app._jobs.put(None)
    worker.join(5.0)
    insert.paste_text.assert_not_called()  # would put the old clipboard back


def test_quit_saves_the_dictations_still_in_line(app, quick, monkeypatch):
    """The first one hangs in the cleanup, the others were never looked at."""
    texts = iter(["Първа", "Втора", "Трета"])
    monkeypatch.setattr(stt, "transcribe", lambda *_a, **_k: heard(next(texts)))
    go_on = threading.Event()
    cleaned = cleanup.clean_transcript.return_value
    cleanup.clean_transcript.side_effect = lambda *_a: go_on.wait(10) and cleaned
    run_worker(app)
    for _ in range(3):
        dictate(app)
    quit_and_wait(app)
    go_on.set()
    insert.set_clipboard.assert_called_once_with("Първа\nВтора\nТрета")
    assert app._hud.last.startswith("Последните диктовки са в клипборда")
    assert cleanup.clean_transcript.call_count == 1


def test_quit_does_not_claim_what_it_could_not_save(app, quick, monkeypatch):
    monkeypatch.setattr(flow_app, "_QUIT_MAX_S", 0.5)
    texts = iter(["Първа"])
    monkeypatch.setattr(stt, "transcribe",
                        lambda *_a, **_k: heard(next(texts, None) or time.sleep(3) or ""))
    cleanup.clean_transcript.side_effect = lambda *_a: time.sleep(3)
    run_worker(app)
    dictate(app)
    dictate(app)
    quit_and_wait(app)
    insert.set_clipboard.assert_called_once_with("Първа")
    assert "Не всичко се запази" in app._hud.last


def test_quit_leaves_time_to_read_the_last_messages(app, quick, monkeypatch):
    """Both dictations ended at once, before the drain had anything to do."""
    monkeypatch.setattr(flow_app, "_QUIT_NOTES_MAX_S", 1.0)
    insert.paste_text.return_value = "other-app"
    dictate(app)
    work(app)
    app._deferred.append((None, "⚠ По-ранна диктовка: Грешка", "red", 0.2))
    app._kept_until = time.monotonic() + 0.3
    start = time.monotonic()
    quit_and_wait(app)
    assert time.monotonic() - start >= 0.45
    assert app._hud.last == "⚠ По-ранна диктовка: Грешка"


@pytest.mark.parametrize("hangs", ["start", "stop"])
def test_quit_does_not_wait_for_ever_for_a_hung_microphone(app, quick, monkeypatch, hangs):
    monkeypatch.setattr(flow_app, "_QUIT_STOP_S", 0.2)
    monkeypatch.setattr(flow_app, "_QUIT_MAX_S", 0.6)
    let_go = threading.Event()
    if hangs == "stop":
        app._on_start()
    monkeypatch.setattr(app._recorder, hangs, lambda: let_go.wait(10) and AUDIO)
    if hangs == "start":
        threading.Thread(target=app._on_start, daemon=True).start()
        until(app._rec_lock.locked)
    start = time.monotonic()
    app._graceful_quit()
    assert time.monotonic() - start < 0.1  # the menu does not hang either
    until(lambda: flow_app.rumps.quit_application.called, 3.0)
    assert ("не се запази" in str(app._hud.pills)) == (hangs == "stop")
    let_go.set()


def test_quit_waits_for_a_microphone_that_is_slow_to_stop(app, quick, monkeypatch):
    monkeypatch.setattr(flow_app, "_QUIT_STOP_S", 0.1)
    run_worker(app)
    app._on_start()
    monkeypatch.setattr(app._recorder, "stop", lambda: time.sleep(0.5) or AUDIO)
    app._graceful_quit()
    until(lambda: "Довършвам" in app._hud.last)
    until(lambda: flow_app.rumps.quit_application.called)
    insert.set_clipboard.assert_called_once_with("Среща утре")
    assert "в клипборда" in app._hud.last


def test_quit_waits_for_a_recording_that_has_just_been_stopped(app, quick, monkeypatch):
    """The key was released, but the microphone still has the audio."""
    monkeypatch.setattr(flow_app, "_QUIT_STOP_S", 0.1)
    run_worker(app)
    app._on_start()
    monkeypatch.setattr(app._recorder, "stop", lambda: time.sleep(0.5) or AUDIO)
    threading.Thread(target=app._on_stop, args=(1.0,), daemon=True).start()
    until(lambda: app._stopping)
    quit_and_wait(app)
    insert.set_clipboard.assert_called_once_with("Среща утре")
    assert "в клипборда" in app._hud.last and not app._stopping


def test_quit_does_not_wait_for_every_attempt_of_a_hung_clipboard(app, quick, monkeypatch):
    monkeypatch.setattr(flow_app, "_QUIT_NOTES_MAX_S", 0.4)
    app._undelivered._EVERY_S = 0.05
    insert.paste_text.return_value = "clipboard-error"
    insert.set_clipboard.side_effect = OSError("hung")
    dictate(app)
    work(app)
    calls = insert.set_clipboard.call_count
    let_go = threading.Event()
    insert.set_clipboard.side_effect = lambda _t: let_go.wait(5) and None
    until(lambda: insert.set_clipboard.call_count > calls)  # the attempt in the background
    start, before = time.monotonic(), len(app._hud.pills)
    quit_and_wait(app)
    assert time.monotonic() - start < 1.5
    assert "Довършвам" in app._hud.pills[before][0] and "не се запази" in app._hud.last
    let_go.set()


def test_the_menu_does_not_wait_for_a_hung_microphone(app):
    with app._rec_lock:
        start = time.monotonic()
        app.set_ui_language("en")
        app._tick(None)
        assert time.monotonic() - start < 0.3
        assert "Готово" in app._status_text or "Зареждане" in app._status_text
        app.set_hotkey("f13")  # gives up and says so
        assert app.config.hotkey == "auto" and time.monotonic() - start < 3.0
    app._tick(None)
    assert app._status_text.startswith("Ready")


def test_quit_waits_longer_for_speech_not_recognized_yet(app, quick, monkeypatch):
    go_on = threading.Event()
    monkeypatch.setattr(stt, "transcribe", lambda *_a, **_k: go_on.wait(10) and heard("Среща утре"))
    run_worker(app)
    dictate(app)
    app._graceful_quit()
    until(lambda: "Довършвам" in app._hud.last)
    assert not flow_app.rumps.quit_application.called
    go_on.set()
    until(lambda: flow_app.rumps.quit_application.called)
    # in the field or on the clipboard, exactly one of them
    assert insert.paste_text.called != insert.set_clipboard.called


def test_quit_does_not_wait_for_ever(app, quick, monkeypatch):
    monkeypatch.setattr(flow_app, "_QUIT_MAX_S", 0.4)
    monkeypatch.setattr(stt, "transcribe", lambda *_a, **_k: time.sleep(3) or heard("Среща утре"))
    run_worker(app)
    dictate(app)
    quit_and_wait(app)
    assert "не се запази" in app._hud.last
    insert.set_clipboard.assert_not_called()


def test_quit_with_nothing_to_do(app, quick):
    run_worker(app)
    quit_and_wait(app)
    insert.set_clipboard.assert_not_called()
    app._on_start()
    app._recorder.start.assert_not_called()


# ---- settings.json --------------------------------------------------------------------------

def test_a_broken_settings_file_is_kept(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"speaker_rhotacism": true, "hotkey": "f13",}', encoding="utf-8")
    flow_app.save_settings(FlowConfig(), str(path))
    assert '"hotkey": "f13"' in (tmp_path / "settings.json.bad").read_text(encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8"))["hotkey"] == "auto"


def test_keys_of_others_are_left_alone(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"бъдеща": "стойност", "hotkey": "f13"}, ensure_ascii=False),
                    encoding="utf-8")
    flow_app.save_settings(FlowConfig(hotkey="cmd_r"), str(path))
    s = json.loads(path.read_text(encoding="utf-8"))
    assert s["бъдеща"] == "стойност" and s["hotkey"] == "cmd_r"
    assert os.listdir(tmp_path) == ["settings.json"]


def test_a_failed_write_leaves_the_old_settings(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    flow_app.save_settings(FlowConfig(hotkey="f13"), str(path))

    def full_disk(_obj, f, **_k):
        f.write('{"hot')
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(flow_app.json, "dump", full_disk)
    flow_app.save_settings(FlowConfig(hotkey="cmd_r"), str(path))
    assert json.loads(path.read_text(encoding="utf-8"))["hotkey"] == "f13"


def test_one_bad_value_does_not_hide_the_rest(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"hotkey": [], "live_mode": "field"}', encoding="utf-8")
    config = FlowConfig()
    flow_app.load_settings(config, str(path))
    assert config.hotkey == "auto" and config.live_mode == "field"
