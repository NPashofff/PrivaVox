"""Mac menu bar helpers (flow/platform_darwin/menubar_mac.py)."""

import pytest

menubar_mac = pytest.importorskip(
    "flow.platform_darwin.menubar_mac", reason="mac only (AppKit)")


@pytest.mark.parametrize("name, label", [
    ("todorov/bggpt:latest", "BgGPT 4B (recommended)"),
    ("todorov/bggpt", "BgGPT 4B (recommended)"),
    ("todorov/bggpt:Gemma-3-12B-IT-Q4_K_M", "BgGPT 12B"),
    ("todorov/bggpt:2.6B-IT-v1.0.Q8_0", "BgGPT 2.6B"),
    ("hf.co/someone/other-model:latest", "other-model"),
    ("llama3.2:3b", "llama3.2:3b"),
])
def test_model_label(name, label, monkeypatch):
    monkeypatch.setattr(menubar_mac, "t", lambda bg, en: en)
    assert menubar_mac.model_label(name) == label


@pytest.mark.parametrize("text", [
    "Вмъкнато (1.2 s) — готово",
    "Готово — задръж дясната ⌥ и говори",
    "Няма Accessibility — текстът е в клипборда (Cmd+V)",
])
def test_pill_shows_the_whole_message(text):
    from flow.hud import HUD

    hud = HUD()
    hud._ensure_panel()
    hud._label.setStringValue_(text)
    hud._place(text)
    assert hud._label.cell().cellSize().width <= hud._label.frame().size.width


def test_live_text_wraps_where_it_was_measured():
    from flow.hud import HUD

    hud = HUD()
    hud._apply_live(0, "Това е по-дълъг текст, който се появява, докато още говоря, "
                       "и трябва да стигне до последната си дума", "без да се реже", "● ", "red")
    label = hud._label
    size = label.frame().size
    needed = label.cell().cellSizeForBounds_(((0, 0), (size.width, 10_000.0)))
    hud._hide_now()
    assert needed.height <= size.height
