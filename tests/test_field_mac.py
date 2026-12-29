"""Caret and key safety of the mac live-text backend — no real AX, no real keys."""

from __future__ import annotations

import time

import pytest

Quartz = pytest.importorskip("Quartz")  # mac-only module under test

from flow.platform_darwin import field_mac, insert_mac, user_input_mac  # noqa: E402

TYPED = "Тестово изречение за проверка на полето"


@pytest.fixture()
def field(monkeypatch):
    monkeypatch.setattr(user_input_mac.keys, "start", lambda: None)  # no event tap
    monkeypatch.setattr(insert_mac, "front_target", lambda: insert_mac.Target(1))
    monkeypatch.setattr(field_mac, "_SETTLE_S", 0.0)
    return field_mac.MacField()


def _app(monkeypatch, context, value):
    """The focused field: its caret_context and its whole text."""
    monkeypatch.setattr(insert_mac, "caret_context", lambda *_: context)
    monkeypatch.setattr(insert_mac, "focused_element", lambda _t: "field")
    monkeypatch.setattr(insert_mac, "_ax_get", lambda *_: value)


@pytest.mark.parametrize("context, value, verdict", [
    (("Здравей. " + TYPED, 0), None, True),
    (("Тестово изречение за проверка\n  на\u00a0полето\u200b", 0), None, True),  # wrapped
    ((TYPED + " Поздрави", 0), TYPED + " Поздрави", False),  # the user wrote on
    ((TYPED, 5), TYPED, False),            # a selection: Backspace takes that first
    (("", 0), TYPED, False),               # caret moved to the start
    (("", 0), "", None),                   # hidden, always empty input field
    (None, TYPED, True),                   # no caret, but the text is there
    (None, "нещо друго", False),
    (None, None, None),                    # the app exposes nothing
])
def test_caret_follows(monkeypatch, field, context, value, verdict):
    _app(monkeypatch, context, value)
    assert field.caret_follows(TYPED) is verdict


def test_a_slow_app_gets_time_to_show_what_was_typed(monkeypatch, field):
    monkeypatch.setattr(field_mac, "_SETTLE_S", 5.0)
    monkeypatch.setattr(field_mac, "_SETTLE_POLL_S", 0.0)
    states = iter([("Тест", 0), ("Тестово изречение", 0), (TYPED, 0)])
    monkeypatch.setattr(insert_mac, "caret_context", lambda *_: next(states))
    assert field.caret_follows(TYPED) is True


def test_live_text_stays_out_of_another_chat(monkeypatch, field):
    seen = []
    monkeypatch.setattr(insert_mac, "type_text", lambda *a: seen.append(a) or "typed")
    monkeypatch.setattr(insert_mac, "paste_text", lambda *a, **k: seen.append((a, k)) or "other-app")
    assert field.type("дума")
    assert not field.paste("много думи") and len(seen) == 2
    (_text, _config, target), kwargs = seen[1]
    assert target == insert_mac.Target(1) and kwargs == {"leave": False}
    monkeypatch.setattr(insert_mac, "front_target", lambda: insert_mac.Target(2))
    assert not field.type("дума") and len(seen) == 2


@pytest.mark.parametrize("long", [False, True])
def test_live_text_stays_in_the_field_where_it_began(monkeypatch, field, long):
    """The key went down with no field in focus, then the user clicked into one."""
    def go_to(element, name):
        monkeypatch.setattr(insert_mac, "front_target", lambda: insert_mac.Target(
            1, "w", "Форма", element, name, time.monotonic()))

    monkeypatch.setattr(insert_mac, "type_text", lambda *_: "typed")
    monkeypatch.setattr(insert_mac, "paste_text", lambda *_a, **_k: "pasted")
    monkeypatch.setattr(insert_mac, "seconds_since_input", lambda: 0.0)
    monkeypatch.setattr(insert_mac, "_is_field", lambda element: element != "button")
    go_to("button", None)
    here = field_mac.MacField()
    go_to("f1", "Име")
    assert (here.paste if long else here.type)("дума") and here.type("дума")
    go_to("f2", "Адрес")
    assert not here.type("дума") and not here.paste("дума")


def test_a_piece_in_another_chat_does_not_make_it_the_target(monkeypatch, field):
    """An app that does not name its fields: the title follows the click a bit later."""
    monkeypatch.setattr(insert_mac, "type_text", lambda *_: "typed")
    monkeypatch.setattr(insert_mac, "seconds_since_input", lambda: 0.0)
    monkeypatch.setattr(insert_mac, "_is_field", lambda _e: False)

    def go_to(title):
        monkeypatch.setattr(insert_mac, "front_target", lambda: insert_mac.Target(
            1, "w", title, "group", None, time.monotonic()))

    go_to("Мария")
    here = field_mac.MacField()
    assert here.type("дума")
    monkeypatch.setattr(insert_mac, "seconds_since_input", lambda: time.monotonic() - clicked)
    clicked = time.monotonic()
    assert here.type("дума")  # the title is still the old one
    go_to("Шеф")
    assert not here.type("дума")


# ---- the user's keys -----------------------------------------------------------

def _key(code, own=False):
    event = Quartz.CGEventCreateKeyboardEvent(None, code, True)  # never posted
    if own:
        Quartz.CGEventSetIntegerValueField(
            event, Quartz.kCGEventSourceUserData, insert_mac.OWN_EVENT_TAG)
    return event


@pytest.fixture()
def watch():
    w = user_input_mac.KeyWatch()
    w._key_at = w._esc_at = time.monotonic() - 100
    return w


def _press(watch, event):
    assert watch._on_event(None, Quartz.kCGEventKeyDown, event, None) is event


def test_only_the_users_own_keys_count(watch):
    _press(watch, _key(0, own=True))
    _press(watch, _key(field_mac.KVK_DELETE, own=True))
    _press(watch, _key(user_input_mac.KVK_F13))  # push-to-talk for the next dictation
    assert watch.seconds_since(esc=True) > 90
    _press(watch, _key(0))
    assert watch.seconds_since(esc=False) < 5


def test_esc_counts_only_when_asked(watch):
    _press(watch, _key(user_input_mac.KVK_ESCAPE))
    assert watch.seconds_since(esc=False) > 90
    assert watch.seconds_since(esc=True) < 5


@pytest.mark.parametrize("flags", [Quartz.kCGEventFlagMaskCommand, Quartz.kCGEventFlagMaskControl])
@pytest.mark.parametrize("char", ["v", "ж"])
def test_the_users_own_paste_is_noticed(watch, flags, char):
    start = time.monotonic()
    v = _key(user_input_mac.KVK_ANSI_V)
    Quartz.CGEventSetFlags(v, 0)
    _press(watch, v)
    ours = _key(user_input_mac.KVK_ANSI_V, own=True)
    Quartz.CGEventSetFlags(ours, Quartz.kCGEventFlagMaskCommand)
    _press(watch, ours)
    assert not watch.pasted_since(start)
    Quartz.CGEventSetFlags(v, flags)
    Quartz.CGEventKeyboardSetUnicodeString(v, 1, char)  # the place counts, not the letter
    _press(watch, v)
    assert watch.pasted_since(start) and not watch.pasted_since(time.monotonic())


def test_missed_keys_are_treated_as_pressed(monkeypatch, watch):
    assert user_input_mac.KeyWatch().seconds_since(esc=False) == 0.0  # not watching
    enabled = []
    monkeypatch.setattr(Quartz, "CGEventTapEnable", lambda tap, on: enabled.append(on))
    watch._on_event(None, Quartz.kCGEventTapDisabledByTimeout, None, None)
    assert enabled == [True] and watch.seconds_since(esc=False) < 5


def test_without_permission_the_watch_says_so(monkeypatch, capsys):
    monkeypatch.setattr(Quartz, "CGEventTapCreate", lambda *_: None)
    w = user_input_mac.KeyWatch()
    w._running = True
    w._run()
    assert w.seconds_since(esc=False) == 0.0 and not w._running
    assert capsys.readouterr().out


def test_everything_we_post_is_tagged(monkeypatch, field):
    posted = []
    monkeypatch.setattr(Quartz, "CGEventPost", lambda _tap, event: posted.append(event))
    monkeypatch.setattr(insert_mac, "can_post_events", lambda: True)
    assert field.type("аб😀")
    field.backspace(2)
    insert_mac._post_cmd_v(0.0)
    insert_mac._post_ctrl_v(0.0)
    assert len(posted) == 6 + 4 + 4 + 4
    for event in posted:
        assert Quartz.CGEventGetIntegerValueField(
            event, Quartz.kCGEventSourceUserData) == insert_mac.OWN_EVENT_TAG
    typed = [Quartz.CGEventKeyboardGetUnicodeString(e, 4, None, None)[1] for e in posted[:6:2]]
    assert typed == ["а", "б", "😀"]
