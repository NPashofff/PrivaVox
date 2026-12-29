"""insert.lead_in: a space only right behind the previous dictation."""

from __future__ import annotations

import time

import pytest

from flow import insert

LAST = "Тестово изречение."


@pytest.mark.parametrize("before, lead", [
    ("Тестово изречение.", " "),
    ("Нещо по-рано. Тестово изречение.", " "),
    ("изречение.\u200b", " "),            # the zero-width character of a web editor
    ("Тестово\u00a0изречение.", " "),
    ("", ""),                             # an empty search box
    ("Тестово изречение. ", ""),
    ("Тестово изречение.\n", ""),
    ("съвсем друг текст", ""),
])
def test_lead_in_looks_at_the_text_before_the_caret(monkeypatch, before, lead):
    monkeypatch.setattr(insert, "front_target", lambda: "тук")
    monkeypatch.setattr(insert, "same_target", lambda a, b: a == b)
    monkeypatch.setattr(insert, "text_before_caret", lambda: before)
    # an old dictation is fine: the field itself says that it is still there
    assert insert.lead_in(LAST, "тук", time.monotonic() - 1000) == lead


@pytest.mark.parametrize("last, target, age, lead", [
    (LAST, "тук", 5, " "),
    (LAST, "тук", 61, ""),
    (LAST, "там", 5, ""),                 # another app
    ("", "тук", 5, ""),                   # nothing inserted yet
    ("Нов ред.\n", "тук", 5, ""),
])
def test_lead_in_when_the_field_cannot_be_read(monkeypatch, last, target, age, lead):
    monkeypatch.setattr(insert, "front_target", lambda: "тук")
    monkeypatch.setattr(insert, "same_target", lambda a, b: a == b)
    monkeypatch.setattr(insert, "text_before_caret", lambda: None)
    monkeypatch.setattr(insert, "seconds_since_input", lambda esc: 1e9)
    assert insert.lead_in(last, target, time.monotonic() - age) == lead


@pytest.mark.parametrize("since_input, lead", [
    (4.0, ""),       # Enter in a terminal, or a click elsewhere
    (6.0, " "),
    (None, " "),     # nobody is watching (Windows)
])
def test_no_space_after_the_user_did_something(monkeypatch, since_input, lead):
    monkeypatch.setattr(insert, "front_target", lambda: None)
    monkeypatch.setattr(insert, "text_before_caret", lambda: None)
    # the Esc that cancels a dictation changes nothing in the field
    monkeypatch.setattr(insert, "seconds_since_input", lambda esc: 0.0 if esc else since_input)
    assert insert.lead_in(LAST, None, time.monotonic() - 5) == lead


def test_a_renamed_window_does_not_matter_when_the_text_is_there(monkeypatch):
    monkeypatch.setattr(insert, "same_target", lambda a, b: False)
    monkeypatch.setattr(insert, "text_before_caret", lambda: LAST)
    assert insert.lead_in(LAST, None, time.monotonic() - 5) == " "
