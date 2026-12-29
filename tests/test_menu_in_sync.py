"""The Mac menu after any pick must look like one freshly built with the same
settings: ticks, labels, subtitles and the status line."""
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="mac only")
flow_app = pytest.importorskip("flow.app", reason="mac shell deps not installed")

from flow import cleanup, i18n, llm_service, logfile, stt  # noqa: E402
from flow.config import FlowConfig  # noqa: E402

MODELS = ["todorov/bggpt:2.6b", "todorov/bggpt:latest"]
ALL_ENGINES = {"auto", "whisper-turbo", "govorbg"}


class Now:
    """threading.Thread that runs its work at once; the boot never starts."""

    def __init__(self, target, args=(), daemon=None):
        self.start = (lambda: None) if target.__name__ == "_boot" else lambda: target(*args)


@pytest.fixture
def build(monkeypatch):
    language = i18n.get_language()
    monkeypatch.setattr(flow_app, "HUD", lambda: SimpleNamespace(show=lambda *a, **k: None))
    monkeypatch.setattr(flow_app.rumps, "Timer", lambda *_a: SimpleNamespace(start=lambda: None))
    monkeypatch.setattr(flow_app.threading, "Thread", Now)
    monkeypatch.setattr(flow_app, "load_settings", lambda _c: None)
    monkeypatch.setattr(flow_app, "save_settings", lambda _c: None)
    monkeypatch.setattr(stt, "switch_engine", lambda _c: 0.1)
    monkeypatch.setattr(cleanup, "warm_up", lambda _c: 0.1)
    monkeypatch.setattr(llm_service, "ensure_running", lambda _c: False)

    def make(config, engines=ALL_ENGINES, state="ready"):
        app = flow_app.FlowApp(replace(config))
        app._populate_model_menu(MODELS)
        app._stt_available = set(engines)
        if state == "perm":
            app._missing = ["accessibility", "input"]
        app._state = state
        app._refresh_status_text()
        app._sync_menu()
        return app

    yield make
    i18n.set_language(language)
    logfile.set_with_text(False)


def look(app):
    """Everything the user sees in the menu, submenus included."""
    app._sync_menu()  # what the 0.2 s timer does

    def rows(menu):
        out = []
        for item in menu.itemArray():
            if item.isSeparatorItem() or item.isHidden():
                continue
            subtitle = item.subtitle() if item.respondsToSelector_("subtitle") else ""
            out.append((item.title(), subtitle or "", item.state()))
            if item.submenu():
                out.append(rows(item.submenu()))
        return out

    return rows(app._menu._menu)


PICKS = [
    *[("ui_language", "set_ui_language", k) for k in ("en", "bg")],
    *[("language_mode", "set_language_mode", k) for k in ("en", "auto", "bg")],
    *[("hotkey", "set_hotkey", k) for k in ("cmd_r", "f13", "alt_r")],
    *[("live_mode", "set_live_mode", k) for k in ("field", "off", "field-raw", "hud")],
    *[("stt_engine", "set_stt_engine", k) for k in ("whisper-turbo", "govorbg", "auto")],
    *[("ollama_model", "set_ollama_model", k) for k in MODELS],
    *[("manage_ollama", "set_manage_ollama", k) for k in (False, True)],
    *[("log_dictations", "set_log_dictations", k) for k in (True, False)],
]


@pytest.mark.parametrize("state", ["ready", "perm"])
def test_every_pick_shows_at_once(build, state):
    app = build(FlowConfig(ui_language="bg", hotkey="alt_r"), state=state)
    for field, setter, value in PICKS * 2:
        getattr(app, setter)(value)
        assert getattr(app.config, field) == value
        seen, status = look(app), app._status_text
        fresh = build(app.config, state=state)
        if setter == "set_ollama_model" and state == "ready":
            seen[0] = look(fresh)[0]  # announces the model instead
            assert flow_app.menubar_mac.model_label(value) in status
            app._refresh_status_text()
        assert seen == look(fresh), (setter, value)


def test_a_slow_model_does_not_announce_itself_over_a_newer_pick(build, monkeypatch):
    app = build(FlowConfig())

    def slow(_config):
        app.config.ollama_model = MODELS[1]  # picked while the first one loads
        return 0.1

    monkeypatch.setattr(cleanup, "warm_up", slow)
    before = app._status_text
    app.set_ollama_model(MODELS[0])
    assert app._status_text == before


def test_whisper_is_not_called_large_when_it_is_not_there(build):
    labels = str(look(build(FlowConfig(), engines={"auto", "govorbg"})))
    assert "Whisper" in labels and "large-v3" not in labels
    assert "Whisper large-v3" in str(look(build(FlowConfig())))
