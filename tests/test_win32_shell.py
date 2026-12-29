"""W2: win32 shell pieces testable on macOS + the simulated-win32 checks.

The pystray tray app itself can only run on real Windows (W4), but its
settings merge-write, model normalization, tray-image fallback and module
import are platform-neutral — tested here. The subprocess tests re-run flow
with sys.platform faked to "win32" BEFORE any flow import (the W1 trick) to
prove the dispatch/path/config wiring picks the Windows branches.
"""

from __future__ import annotations

import json
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from flow import audio as audio_mod
from flow import cleanup, focus, hotkey, i18n, insert, llm_service, logfile, stt
from flow.config import FlowConfig
from flow.platform_win32 import insert_win

shell = pytest.importorskip(
    "flow.platform_win32.shell",
    reason="pystray/Pillow not installed (W2 dev dependencies)",
)

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------
# settings.json: tolerant load + merge-write (the Install-PrivaVox.ps1 contract)
# --------------------------------------------------------------------------

def test_load_settings_reads_installer_provisioned_keys(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({
        "language_mode": "bg",
        "ollama_model": "todorov/bggpt:latest",
        "stt_engine": "faster-whisper-cuda",
        "stt_model": "deepdml/faster-whisper-large-v3-turbo-ct2",
        "speaker_rhotacism": True,
    }), encoding="utf-8")
    config = FlowConfig()
    shell.load_settings(config, str(path))
    assert config.language_mode == "bg"
    assert config.ollama_model == "todorov/bggpt:latest"
    assert config.stt_engine == "faster-whisper-cuda"
    assert config.stt_model == "deepdml/faster-whisper-large-v3-turbo-ct2"
    assert config.speaker_rhotacism is True  # accessibility opt-in honored


def test_load_settings_is_tolerant(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({
        "language_mode": "klingon",          # invalid → ignored
        "ollama_model": "",                  # empty → ignored
        "stt_engine": "whisper-cpp",         # unknown → ignored (loudly)
        "stt_model": 42,                     # wrong type → ignored
        "speaker_rhotacism": "да",           # wrong type (not bool) → ignored
        "future_key": {"x": 1},              # unknown → ignored
    }), encoding="utf-8")
    config = FlowConfig()
    shell.load_settings(config, str(path))
    defaults = FlowConfig()
    assert (config.language_mode, config.ollama_model,
            config.stt_engine, config.stt_model, config.speaker_rhotacism) == (
        defaults.language_mode, defaults.ollama_model,
        defaults.stt_engine, defaults.stt_model, defaults.speaker_rhotacism)


def test_load_settings_missing_and_corrupt_files(tmp_path):
    config = FlowConfig()
    shell.load_settings(config, str(tmp_path / "missing.json"))  # no raise
    bad = tmp_path / "bad.json"
    bad.write_text("{нещо счупено", encoding="utf-8")
    shell.load_settings(config, str(bad))                        # no raise
    lst = tmp_path / "list.json"
    lst.write_text("[1, 2]", encoding="utf-8")
    shell.load_settings(config, str(lst))                        # no raise
    assert config.language_mode == FlowConfig().language_mode


def test_save_settings_merges_over_installer_keys(tmp_path):
    path = tmp_path / "settings.json"
    # what Install-PrivaVox.ps1 provisioned (plus a hypothetical future key)
    path.write_text(json.dumps({
        "stt_engine": "faster-whisper-cpu",
        "stt_model": "small",
        "ollama_model": "todorov/bggpt:latest",
        "speaker_rhotacism": True,
        "installer_marker": "v3",
    }), encoding="utf-8")
    config = FlowConfig()
    shell.load_settings(config, str(path))
    config.language_mode = "en"              # the user picked a language
    shell.save_settings(config, str(path))
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk == {
        "language_mode": "en",
        "ui_language": "bg",                 # contract key (default Bulgarian)
        "ollama_model": "todorov/bggpt:latest",
        "hotkey": "auto",                    # contract key since the picker
        "stt_engine": "faster-whisper-cpu",  # SURVIVED the save
        "stt_model": "small",                # SURVIVED the save
        "speaker_rhotacism": True,           # accessibility opt-in survives too
        "manage_ollama": True,               # contract key since the Ollama toggle
        "log_dictations": False,             # contract key since the log toggle
        "installer_marker": "v3",            # unknown keys survive too
    }


def test_save_settings_creates_fresh_file(tmp_path):
    path = tmp_path / "settings.json"
    config = FlowConfig(language_mode="bg")
    shell.save_settings(config, str(path))
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["language_mode"] == "bg"
    assert set(on_disk) == {"language_mode", "ui_language", "ollama_model",
                            "hotkey", "stt_engine", "stt_model", "manage_ollama",
                            "log_dictations"}


def test_a_broken_settings_file_is_kept(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"speaker_rhotacism": true, "hotkey": "f13",}', encoding="utf-8")
    shell.save_settings(FlowConfig(), str(path))
    assert '"hotkey": "f13"' in (tmp_path / "settings.json.bad").read_text(encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8"))["hotkey"] == "auto"


def test_a_failed_write_leaves_the_old_settings(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    shell.save_settings(FlowConfig(hotkey="f13"), str(path))

    def full_disk(_obj, f, **_k):
        f.write('{"hot')
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(shell.json, "dump", full_disk)
    shell.save_settings(FlowConfig(hotkey="ctrl_r"), str(path))
    assert json.loads(path.read_text(encoding="utf-8"))["hotkey"] == "f13"


def test_a_file_saved_by_notepad_and_one_bad_value(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"hotkey": [], "stt_model": "small", "log_dictations": true}',
                    encoding="utf-8-sig")
    config = FlowConfig()
    shell.load_settings(config, str(path))
    assert (config.hotkey, config.stt_model, config.log_dictations) == ("auto", "small", True)
    shell.save_settings(config, str(path))
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]  # not taken for broken


def test_hotkey_setting_round_trip_and_tolerance(tmp_path):
    path = tmp_path / "settings.json"
    config = FlowConfig()
    config.hotkey = "f13"                    # a hotkey-picker choice
    shell.save_settings(config, str(path))
    fresh = FlowConfig()
    shell.load_settings(fresh, str(path))
    assert fresh.hotkey == "f13"
    path.write_text(json.dumps({"hotkey": "hyper"}), encoding="utf-8")
    fresh = FlowConfig()
    shell.load_settings(fresh, str(path))    # unknown key name → ignored, loudly
    assert fresh.hotkey == "auto"


# --------------------------------------------------------------------------
# small shell helpers
# --------------------------------------------------------------------------

def test_norm_model_matches_ollama_latest_semantics():
    assert shell._norm_model("todorov/bggpt") == "todorov/bggpt:latest"
    assert shell._norm_model("todorov/bggpt:latest") == "todorov/bggpt:latest"
    assert shell._norm_model("a:b") == "a:b"


def test_tray_image_loads_or_falls_back(tmp_path, monkeypatch):
    img = shell._load_tray_image()          # repo run: assets/app-icon.png
    assert img.size[0] > 0
    # empty runtime dir + no repo assets → drawn fallback
    monkeypatch.setattr(shell.paths, "runtime_dir", lambda: str(tmp_path))
    monkeypatch.setattr(shell.os.path, "abspath", lambda p: str(tmp_path / "x"))
    img = shell._load_tray_image()
    assert img.mode == "RGBA" and img.size == (64, 64)


def test_tray_image_prefers_color_app_icon(tmp_path, monkeypatch):
    # W4 finding: the black template glyph is invisible on a dark taskbar —
    # when the runtime dir has both icons, the COLOR one must win. Icons are
    # resolved against the absolute runtime dir, not the CWD.
    from PIL import Image

    Image.new("RGBA", (10, 10), (255, 0, 0, 255)).save(tmp_path / "app-icon.png")
    Image.new("RGBA", (8, 8), (0, 0, 255, 255)).save(tmp_path / "menubar-icon.png")
    monkeypatch.setattr(shell.paths, "runtime_dir", lambda: str(tmp_path))
    # keep the repo-assets fallback out of this test (point it at an empty dir)
    monkeypatch.setattr(shell.os.path, "abspath", lambda p: str(tmp_path / "sub" / "sub" / "sub" / "x"))
    assert shell._load_tray_image().size == (10, 10)
    (tmp_path / "app-icon.png").unlink()    # older runtime dir: glyph only
    assert shell._load_tray_image().size == (8, 8)


def test_tray_fallback_placeholder_is_visible_color(tmp_path, monkeypatch):
    monkeypatch.setattr(shell.paths, "runtime_dir", lambda: str(tmp_path))
    monkeypatch.setattr(shell.os.path, "abspath", lambda p: str(tmp_path / "x"))
    img = shell._load_tray_image().convert("RGBA")
    colors = {rgb for _, rgb in img.getcolors(maxcolors=100_000)}
    assert (60, 52, 137, 255) in colors     # brand purple, opaque
    assert (93, 202, 165, 255) in colors    # brand teal
    assert not any(c[:3] == (0, 0, 0) and c[3] > 0 for c in colors)  # no black-on-dark trap


def test_play_never_raises_off_windows():
    shell._play("Pop")
    shell._play("несъществуващ")


# --------------------------------------------------------------------------
# dictionary token cap without mlx_whisper (the Windows runtime has none)
# --------------------------------------------------------------------------

def test_dictionary_prompt_works_without_mlx_tokenizer(monkeypatch):
    from flow import dictionary

    monkeypatch.setattr(dictionary, "_tokenizer", lambda: None)  # win32 regime
    d = dictionary.Dictionary(terms=("Примеров", "PrivaVox", "ротацизъм"))
    prompt = dictionary.build_stt_prompt(d)
    assert prompt is not None and prompt.startswith(dictionary.STT_PROMPT_PREFIX)
    assert "Примеров" in prompt
    assert dictionary.build_stt_prompt(dictionary.EMPTY) is None  # unchanged


def test_dictionary_fallback_estimate_is_conservative():
    from flow import dictionary

    tok = dictionary._tokenizer()
    if tok is None:  # pragma: no cover - only when mlx_whisper is absent
        pytest.skip("mlx_whisper missing here — nothing to compare against")
    for text in (
        " Речник/Glossary: Кузманов, Щърбева, въглехидрати, Джурджевич, кюфтенца",
        " ъглъчът щърбият по-щастлив",
        " PrivaVox BgGPT Ollama faster-whisper Примеров",
    ):
        real = len(tok.encode(text))
        estimate = max(1, -(-3 * len(text) // 4))  # the fallback formula
        assert estimate >= real, f"estimate {estimate} < real {real} for {text!r}"


def test_dictionary_fallback_cap_truncates(monkeypatch):
    from flow import dictionary

    monkeypatch.setattr(dictionary, "_tokenizer", lambda: None)
    many = tuple(f"термин{i:03}" for i in range(200))  # ~far past 120 tokens
    prompt = dictionary.build_stt_prompt(dictionary.Dictionary(terms=many))
    assert prompt is not None
    kept = prompt[len(dictionary.STT_PROMPT_PREFIX) + 1:].split(", ")
    assert 0 < len(kept) < 200                       # capped, not everything
    assert kept == list(many[: len(kept)])           # order preserved, prefix kept


# --------------------------------------------------------------------------
# simulated win32 (sys.platform faked before ANY flow import — the W1 trick)
# --------------------------------------------------------------------------

def _run_faked_win32(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", "import sys; sys.platform = 'win32'\n" + code],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )


def test_simulated_win32_paths_and_dispatch():
    proc = _run_faked_win32(
        "import flow.platform_impl as p; assert p.IS_WINDOWS and not p.IS_MAC\n"
        "import flow.paths as paths\n"
        "assert paths.runtime_dir().endswith('PrivaVox'), paths.runtime_dir()\n"
        "assert paths.lock_path().endswith('flow.lock')\n"
        "assert paths.log_path().endswith('PrivaVox.log')\n"
        "import flow.stt as stt\n"
        "from flow.config import FlowConfig\n"
        "assert stt.resolve_engine_kind(FlowConfig()) == 'faster-whisper'\n"
        "assert stt.resolve_model(FlowConfig()) == stt.FASTER_WHISPER_DEFAULT_MODEL\n"
        "c = FlowConfig(stt_engine='faster-whisper-cpu', stt_model='small')\n"
        "assert stt.resolve_model(c) == 'small'\n"
        "print('OK')\n"
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_simulated_win32_modules_compile():
    # Full import needs Windows (msvcrt, pynput's win32 backend); syntax/AST
    # validity of every platform_win32 module is checkable here.
    proc = _run_faked_win32(
        "import ast, pathlib\n"
        "for p in sorted(pathlib.Path('flow/platform_win32').glob('*.py')):\n"
        "    src = p.read_text(encoding='utf-8')\n"
        "    ast.parse(src, filename=str(p))\n"
        "    compile(src, str(p), 'exec')\n"
        "print('OK')\n"
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_hotkey_auto_resolves_per_platform(monkeypatch):
    import flow.hotkey as hotkey
    from pynput import keyboard

    monkeypatch.setattr(hotkey, "IS_MAC", True)
    assert hotkey.resolve_hotkey("auto") == keyboard.Key.alt_r
    monkeypatch.setattr(hotkey, "IS_MAC", False)
    assert hotkey.resolve_hotkey("auto") == keyboard.Key.ctrl_r
    assert hotkey.resolve_hotkey("ctrl_r") == keyboard.Key.ctrl_r  # explicit
    with pytest.raises(ValueError, match="Unsupported hotkey"):
        hotkey.resolve_hotkey("hyper")


def test_mac_app_import_still_clean():
    proc = subprocess.run(
        [sys.executable, "-c", "import flow.app; print('OK')"],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


# --------------------------------------------------------------------------
# the running app, headless: everything outside the process is faked
# (the mac counterpart is tests/test_app_shell.py)
# --------------------------------------------------------------------------

AUDIO = np.full(16_000, 0.1, np.float32)
HERE, ELSEWHERE = 101, 202  # window handles
REAL_CLEAN = cleanup.clean_transcript


def until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


class FakeHUD:
    def __init__(self):
        self.pills = []
        self.close = Mock()

    def show(self, text, color="white", hide_after=None):
        self.pills.append((text, color))

    def hide(self):
        self.pills.append(("", "hidden"))

    @property
    def last(self):
        return self.pills[-1][0]


class FakeRecorder:
    truncated, captured_s = False, 0.0

    def __init__(self, _config=None):
        self.start, self.cancel = Mock(), Mock()

    def stop(self):
        return AUDIO


def heard(text):
    return stt.SttResult(text=text, language="bg", detected_language="bg",
                         detect_time_s=0.0, decode_time_s=0.0)


@pytest.fixture
def app(monkeypatch, tmp_path):
    import pystray

    language = i18n.get_language()
    monkeypatch.chdir(tmp_path)  # dictionary.txt
    monkeypatch.setattr(shell.paths, "runtime_dir", lambda: str(tmp_path))
    monkeypatch.setattr(shell, "HUD", FakeHUD)
    monkeypatch.setattr(shell, "_play", Mock())
    monkeypatch.setattr(pystray, "Icon", lambda *_a, menu, **_k: Mock(menu=menu))
    monkeypatch.setattr(audio_mod, "Recorder", FakeRecorder)
    monkeypatch.setattr(focus, "focused_text_target", lambda: ("unknown", "win32"))
    monkeypatch.setattr(hotkey, "IS_MAC", False)
    monkeypatch.setattr(hotkey, "PushToTalk", lambda *a: Mock())
    monkeypatch.setattr(stt, "warm_up", lambda _c: 0.1)
    monkeypatch.setattr(stt, "transcribe", lambda *_a, **_k: heard("Среща утре"))
    monkeypatch.setattr(cleanup, "warm_up", Mock(return_value=0.1))
    monkeypatch.setattr(cleanup, "clean_transcript",
                        Mock(return_value=cleanup.CleanupResult("Среща утре.", "", False, None, 0.1)))
    monkeypatch.setattr(llm_service, "ensure_running", Mock(return_value=False))
    monkeypatch.setattr(llm_service, "stop", Mock())
    monkeypatch.setattr(insert, "front_target", lambda: HERE)
    monkeypatch.setattr(insert, "same_target", lambda a, b: a is None or b is None or a == b)
    monkeypatch.setattr(insert, "text_before_caret", lambda: None)
    monkeypatch.setattr(insert, "paste_text", Mock(return_value="pasted"))
    monkeypatch.setattr(insert, "set_clipboard", Mock())
    monkeypatch.setattr(insert_win, "clipboard_is_ours", lambda: True)
    monkeypatch.setattr(insert_win, "watch_keys", Mock())
    monkeypatch.setattr(insert_win, "_last_act", 0.0)
    monkeypatch.setattr(insert, "seconds_since_input", lambda esc=True: None)
    app = shell.PrivaVoxApp(FlowConfig(ui_language="bg"))
    app._list_ollama_models = lambda: ["todorov/bggpt:latest"]
    app._recorder = FakeRecorder()
    app._state = "ready"
    yield app
    app._quitting, app._recording_active = True, False  # ends its threads
    app._llm_wake.set()
    app._undelivered.clear()  # no retries into the next test
    i18n.set_language(language)
    logfile.set_with_text(False)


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
    assert "Прозорецът се смени" in text and "Ctrl+V" in text and color == "orange"
    assert "Pop" not in str(shell._play.call_args_list)
    assert app._last_inserted == ""


@pytest.mark.parametrize("clipboard_works", [True, False])
def test_nothing_is_pasted_into_our_own_open_menu(app, monkeypatch, clipboard_works):
    if not clipboard_works:
        insert.set_clipboard.side_effect = RuntimeError("busy")
    dictate(app)
    monkeypatch.setattr(insert, "front_target", lambda: None)
    work(app)
    insert.paste_text.assert_not_called()
    insert.set_clipboard.assert_called_once_with("Среща утре.")
    assert ("е в клипборда" if clipboard_works else "опитвам пак") in app._hud.last


@pytest.mark.parametrize("busy, words", [
    (True, "Клипбордът не отговори"), (False, "Вмъкването не мина")])
def test_each_failure_has_its_own_message(app, busy, words):
    insert.paste_text.return_value = "clipboard-error" if busy else "clipboard-only"
    insert.set_clipboard.side_effect = RuntimeError("busy") if busy else None
    dictate(app)
    work(app)
    assert words in app._hud.last and words in app._status_text
    assert ("е в клипборда" in app._hud.last) == (not busy)


def test_undelivered_texts_are_kept_together(app, monkeypatch):
    said = iter(["Първа.", "Втора."])
    cleanup.clean_transcript.side_effect = lambda *_a: cleanup.CleanupResult(
        next(said), "", False, None, 0.1)
    insert.paste_text.return_value = "other-app"
    dictate(app)
    dictate(app)
    work(app)
    assert insert.set_clipboard.call_args.args == ("Първа.\nВтора.",)


@pytest.mark.parametrize("recovers", [True, False])
def test_a_text_the_clipboard_refused_is_tried_again(app, monkeypatch, recovers):
    monkeypatch.setattr(app._undelivered, "_EVERY_S", 0.05)
    monkeypatch.setattr(app._undelivered, "_FOR_S", 0.2)
    insert.paste_text.return_value = "clipboard-error"
    insert.set_clipboard.side_effect = RuntimeError("busy")
    dictate(app)
    work(app)
    assert "пазя текста" in app._hud.last
    if recovers:
        insert.set_clipboard.side_effect = None
        until(lambda: "прие текста" in app._hud.last)
        assert insert.set_clipboard.call_args.args == ("Среща утре.",)
    else:
        until(lambda: "текстът се загуби" in app._hud.last)
    assert not app._clipboard_refused


def test_space_only_right_after_the_previous_dictation(app, monkeypatch):
    def said():
        dictate(app)
        work(app)
        return insert.paste_text.call_args.args[0]

    assert said() == "Среща утре."
    assert said() == " Среща утре."
    app._last_time -= 61
    assert said() == "Среща утре."
    monkeypatch.setattr(insert, "front_target", lambda: ELSEWHERE)
    assert said() == "Среща утре."


def test_no_space_once_the_user_pressed_a_key_or_clicked(app):
    dictate(app)
    work(app)
    insert_win._last_act = time.monotonic()  # Enter: the message is sent
    dictate(app)
    work(app)
    assert insert.paste_text.call_args.args[0] == "Среща утре."
    dictate(app)
    work(app)                                # nothing touched since that one
    assert insert.paste_text.call_args.args[0] == " Среща утре."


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


@pytest.mark.parametrize("ending", ["insert", "esc", "short"])
def test_text_left_on_the_clipboard_is_told_after_the_recording(app, ending):
    insert.paste_text.return_value = "other-app"
    dictate(app)
    app._on_start()
    work(app)
    assert "Прозорецът" not in app._hud.last and app._state == "recording"
    insert.paste_text.return_value = "pasted"
    if ending == "esc":
        app._on_cancel()
    elif ending == "short":
        app._on_stop(0.1)
    else:
        app._on_stop(1.0)
        assert app._hud.last == "Обработва…"
        work(app)
    until(lambda: "Прозорецът се смени" in app._hud.last)
    assert "клипборда" in app._status_text
    dictate(app)
    work(app)
    assert app._hud.last == "✓ Вмъкнато"  # told once


def test_a_crashed_job_does_not_leave_processing(app, monkeypatch):
    monkeypatch.setattr(stt, "transcribe", Mock(side_effect=RuntimeError("x")))
    dictate(app)
    work(app)
    assert app._state == "ready" and "Грешка" in app._hud.last and app._unfinished == 0


@pytest.mark.parametrize("ending", ["crash", "silence", "noise"])
def test_a_failed_dictation_is_told_after_the_newer_one(app, monkeypatch, ending):
    good = stt.transcribe
    if ending == "crash":
        monkeypatch.setattr(stt, "transcribe", Mock(side_effect=RuntimeError("x")))
    elif ending == "noise":
        monkeypatch.setattr(stt, "is_hallucination", lambda _t: True)
    else:
        monkeypatch.setattr(FakeRecorder, "stop", lambda _self: AUDIO * 0)
    dictate(app)
    monkeypatch.setattr(FakeRecorder, "stop", lambda _self: AUDIO)
    app._on_start()
    work(app)
    assert app._state == "recording" and app._hud.last == "● Записва…"
    monkeypatch.setattr(stt, "transcribe", good)
    monkeypatch.setattr(stt, "is_hallucination", lambda _t: False)
    app._on_stop(1.0)
    work(app)
    assert app._hud.last == "✓ Вмъкнато"  # has its time first
    assert "Вмъкнато" in app._status_text
    words = {"crash": "Грешка", "silence": "Тишина", "noise": "Само шум"}[ending]
    until(lambda: words in app._hud.last)
    assert app._hud.last.startswith("По-ранна диктовка: ")


def test_kept_messages_are_told_one_after_the_other(app, monkeypatch):
    insert.paste_text.return_value = "other-app"
    monkeypatch.setattr(shell.threading, "Timer", Mock())
    dictate(app)
    app._on_start()
    work(app)
    monkeypatch.setattr(stt, "transcribe", Mock(side_effect=RuntimeError("x")))
    app._on_stop(1.0)
    work(app)
    assert "Прозорецът се смени" in app._hud.last
    seconds, tell_next = shell.threading.Timer.call_args.args
    assert 2.5 < seconds <= 3.0
    app._note_until = 0.0  # that much later
    tell_next()
    assert "Грешка" in app._hud.last and not app._deferred


def test_a_result_with_no_pill_does_not_hold_back_the_next(app):
    app._show_report("x", "x", "white", 60)
    app._report("y", None)
    app._report("z", "z", keep=True)
    assert app._hud.last == "z"


def test_a_hung_microphone_does_not_hold_the_result(app, monkeypatch):
    """The next recording hangs while it opens; the worker must get on."""
    monkeypatch.setattr(shell, "_LOCK_WAIT_S", 0.05)
    insert.paste_text.return_value = "other-app"
    dictate(app)
    app._jobs.put(None)
    with app._rec_lock:
        worker = threading.Thread(target=app._worker, daemon=True)
        worker.start()
        worker.join(3.0)
        assert not worker.is_alive() and app._unfinished == 0
        before = app._hud.last
    assert before == "Обработва…"  # the pill is the next recording's
    app._tell_deferred()
    assert "По-ранна диктовка: ⚠ Прозорецът се смени" in app._hud.last


def test_a_microphone_that_fails_slowly_does_not_hide_the_result(app, monkeypatch):
    monkeypatch.setattr(shell, "_LOCK_WAIT_S", 0.05)
    monkeypatch.setattr(shell.threading, "Timer", Mock())
    insert.paste_text.return_value = "other-app"
    dictate(app)

    def start():
        work(app)  # the earlier dictation ends while the microphone opens
        raise OSError("device lost")

    app._recorder.start = start
    app._on_start()
    assert app._hud.last == "Микрофонът отказа достъп"  # has its time first
    seconds, tell = shell.threading.Timer.call_args.args
    assert 2.0 < seconds <= 2.5
    app._note_until = 0.0  # that much later
    tell()
    assert "По-ранна диктовка: ⚠ Прозорецът се смени" in app._hud.last


def test_a_text_pasted_into_a_doubtful_field_is_not_added_to_the_next(app, monkeypatch):
    said = iter(["Първа.", "Втора."])
    cleanup.clean_transcript.side_effect = lambda *_a: cleanup.CleanupResult(
        next(said), "", False, None, 0.1)
    monkeypatch.setattr(focus, "focused_text_target", lambda: ("soft-no-text", "cell"))
    for _ in range(2):
        app._on_start()
        until(lambda: app._focus_verdict[0] == "soft-no-text")
        app._on_stop(1.0)
        work(app)
    assert insert.set_clipboard.call_args.args == ("Втора.",)


def test_a_message_covered_by_a_new_recording_does_not_hold_back_the_next(app):
    insert.paste_text.return_value = "other-app"
    dictate(app)
    work(app)
    insert.paste_text.return_value = "clipboard-only"
    dictate(app)  # within the 3 s of the first message
    work(app)
    assert "Вмъкването не мина" in app._hud.last


# ---- time limit -------------------------------------------------------------------

def test_countdown_then_stop_at_the_limit(app):
    app._on_start()
    app._recorder.captured_s = app.config.max_recording_s - 8.5
    until(lambda: "още 9 s" in app._hud.last)
    app._recorder.captured_s = app.config.max_recording_s - 7.5
    until(lambda: "още 8 s" in app._hud.last)
    app._recorder.captured_s = app.config.max_recording_s
    until(lambda: app._jobs.qsize() == 1)
    until(lambda: "3 мин" in app._hud.last)
    app._on_stop(200.0)  # the key is released at last
    assert app._jobs.qsize() == 1
    app._on_start()
    assert app._hud.last == "● Записва…"  # no countdown yet


def test_the_limit_of_an_old_recording_leaves_the_new_one_alone(app):
    app._on_start()
    app._on_stop(180.0, app._rec_gen - 1)
    assert app._recording_active


# ---- without the AI model -----------------------------------------------------------

def test_dictation_works_without_the_ai_model_until_it_comes_back(app, monkeypatch):
    monkeypatch.setattr(shell, "_LLM_RETRY_MAX_S", 0.05)
    cleanup.warm_up.side_effect = cleanup.CleanupWarmupError("URLError: refused")
    models = [None]
    app._list_ollama_models = lambda: models[0]
    app._boot()
    assert app._state == "ready" and app._ptt is not None and app._worker_thread.is_alive()
    insert_win.watch_keys.assert_called_once()
    assert "без чистене: Ollama не отговаря" in app._status_text
    assert app._hud.pills[-1][1] == "orange" and app._icon.title.startswith("⚠️")

    dictate(app)
    until(lambda: app._unfinished == 0)
    cleanup.clean_transcript.assert_not_called()  # it would wait for a dead server
    assert insert.paste_text.call_args.args[0] == "Среща утре"
    assert "без чистене (Ollama не отговаря)" in app._hud.last

    models[0] = ["todorov/bggpt:latest", "llama3.2:3b"]
    cleanup.warm_up.side_effect = None
    until(lambda: "диктовките вече се чистят" in app._hud.last)
    assert app._llm_down is None and "Готово — задръж" in app._status_text
    assert app._models == models[0] and app._icon.title.startswith("🎙")


def test_ollama_dying_later_is_noticed_from_a_real_refusal(app, monkeypatch):
    with socket.socket() as s:  # a port nobody listens on
        s.bind(("127.0.0.1", 0))
        app.config.ollama_url = f"http://127.0.0.1:{s.getsockname()[1]}/v1/chat/completions"
    monkeypatch.setattr(cleanup, "clean_transcript", REAL_CLEAN)
    dictate(app)
    work(app)
    assert app._llm_down and app._llm_wake.is_set()
    assert "URLError" not in app._hud.last and "Ollama не отговаря" in app._hud.last


def test_a_rejected_answer_does_not_count_as_down(app):
    cleanup.clean_transcript.return_value = cleanup.CleanupResult(
        "Среща", "x", True, "AI моделът изпусна думи", 1.0)
    dictate(app)
    work(app)
    assert app._llm_down is None and "изпусна думи" in app._hud.last


@pytest.mark.parametrize("works", [True, False])
@pytest.mark.parametrize("state", ["ready", "error", "warming"])
def test_the_pill_of_a_picked_model_never_hangs(app, state, works):
    app._state = state
    app._llm_down = ("x", "x")
    if not works:
        cleanup.warm_up.side_effect = cleanup.CleanupWarmupError("HTTP 500: x")
    app.set_ollama_model("todorov/bggpt")
    until(lambda: "зареждане" not in app._hud.last)
    assert ("готов" if works else "не тръгна") in app._hud.last
    assert (app._llm_down is None) == works
    llm_service.ensure_running.assert_called()


def test_the_reason_in_the_pill_is_not_cut_in_a_word(app):
    app.config.ollama_model = "hf.co/INSAIT-Institute/BgGPT-Gemma-2-2.6B-IT-v1.0-GGUF:Q4_K_M"
    app._llm_down = app._llm_problem(RuntimeError("404"))
    dictate(app)
    work(app)
    assert app._hud.last == "Вмъкнато без чистене (моделът липсва)"
    # what to do about it stays in the menu and the tooltip
    assert "избери друг или пусни Install-PrivaVox.bat" in app._status_text


def test_a_missing_model_is_named(app):
    app.config.ollama_model = "llama3.2:3b"
    assert "llama3.2:3b липсва" in app._llm_problem(RuntimeError("404"))[0]


def test_both_shells_recognize_a_silent_model_the_same_way():
    flow_app = pytest.importorskip("flow.app", reason="mac shell deps not installed")
    assert shell._LLM_NO_ANSWER == flow_app._LLM_NO_ANSWER


def test_ollama_is_asked_without_a_proxy(app, monkeypatch):
    from flow import local_http

    del app._list_ollama_models
    get = Mock(return_value={"models": [{"name": "b"}, {"name": "a"}]})
    monkeypatch.setattr(local_http, "get_json", get)
    assert app._list_ollama_models() == ["a", "b"]
    assert get.call_args.args[0] == "http://localhost:11434/api/tags"


def test_an_unexpected_boot_error_is_visible(app):
    app._start_up = Mock(side_effect=AttributeError("boom"))
    app._boot()
    assert app._state == "error" and "не тръгна" in app._status_text and app._hud.pills


# ---- the log ---------------------------------------------------------------------------

@pytest.mark.parametrize("wanted", [False, True])
@pytest.mark.parametrize("kind", ["paste", "noise"])
def test_dictated_text_reaches_the_log_only_when_asked(app, monkeypatch, capsys, wanted, kind):
    app.set_log_dictations(wanted)
    if kind == "noise":
        monkeypatch.setattr(stt, "is_hallucination", lambda _t: True)
    dictate(app)
    work(app)
    out = capsys.readouterr().out
    assert ("Среща утре" in out) == wanted
    assert "знака" in out or wanted


def test_log_dictations_is_saved_and_loaded(app, tmp_path):
    app._toggle_log_dictations()
    assert json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))["log_dictations"]
    logfile.set_with_text(False)
    assert shell.PrivaVoxApp(FlowConfig()).config.log_dictations
    assert logfile.text("проба") == "проба"


def test_start_protects_the_new_log_and_rotates_it(monkeypatch):
    calls = []
    monkeypatch.setattr(shell, "_setup_logging", lambda: calls.append("redirect"))
    monkeypatch.setattr(logfile, "protect_streams", lambda: calls.append("protect"))
    monkeypatch.setattr("flow.singleinstance.acquire", lambda: calls.append("alone") or True)
    monkeypatch.setattr(logfile, "rotate", calls.append)
    monkeypatch.setattr(shell, "PrivaVoxApp", Mock())
    shell.main()
    assert calls == ["redirect", "protect", "alone", shell.paths.log_path()]


# ---- quit ---------------------------------------------------------------------------------

@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(shell, "_QUIT_WAIT_S", 0.2)
    monkeypatch.setattr(shell, "_QUIT_NOTE_S", 0.0)


def run_worker(app):
    app._worker_thread = threading.Thread(target=app._worker, daemon=True)
    app._worker_thread.start()


def quit_and_wait(app):
    app._graceful_quit()
    until(lambda: app._icon.stop.called)
    llm_service.stop.assert_called_once()
    app._hud.close.assert_called_once()


def test_quit_saves_recognized_text_that_is_still_being_cleaned(app, quick):
    go_on = threading.Event()
    cleaned = cleanup.clean_transcript.return_value
    cleanup.clean_transcript.side_effect = lambda *_a: go_on.wait(10) and cleaned
    run_worker(app)
    dictate(app)
    quit_and_wait(app)
    insert.set_clipboard.assert_called_once_with("Среща утре")
    assert "клипборда" in app._hud.last
    go_on.set()
    app._worker_thread.join(5.0)
    insert.paste_text.assert_not_called()  # would put the old clipboard back


def test_quit_keeps_everything_that_was_waiting(app, quick, monkeypatch):
    """The menu has taken the focus: nothing is pasted, all goes to the clipboard."""
    go_on = threading.Event()
    monkeypatch.setattr(stt, "transcribe", lambda *_a, **_k: go_on.wait(10) and heard("Среща утре"))
    monkeypatch.setattr(shell, "_QUIT_WAIT_S", 5.0)
    run_worker(app)
    dictate(app)
    app._on_start()  # still recording
    app._graceful_quit()
    go_on.set()
    until(lambda: app._icon.stop.called)
    insert.paste_text.assert_not_called()
    # the first was already being processed; the rest are not cleaned
    insert.set_clipboard.assert_called_once_with("Среща утре.\nСреща утре")


def test_quit_waits_longer_for_speech_not_recognized_yet(app, quick, monkeypatch):
    go_on = threading.Event()
    monkeypatch.setattr(stt, "transcribe", lambda *_a, **_k: go_on.wait(10) and heard("Среща утре"))
    run_worker(app)
    dictate(app)
    app._graceful_quit()
    until(lambda: "Довършвам" in app._hud.last)
    assert not app._icon.stop.called
    go_on.set()
    until(lambda: app._icon.stop.called)
    assert "Среща утре" in insert.set_clipboard.call_args.args[0]


def test_quit_does_not_wait_for_ever(app, quick, monkeypatch):
    monkeypatch.setattr(shell, "_QUIT_MAX_S", 0.4)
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


def test_quit_with_a_hung_microphone(app, quick, monkeypatch):
    """_on_start holds the lock for ever; neither the menu nor quitting may wait."""
    monkeypatch.setattr(shell, "_LOCK_WAIT_S", 0.1)
    hung = threading.Event()
    app._recorder.start = Mock(side_effect=lambda: hung.wait(20))
    threading.Thread(target=app._on_start, daemon=True).start()
    until(lambda: app._recorder.start.called)
    run_worker(app)
    asked = time.monotonic()
    app.set_ui_language("en")
    app.set_hotkey("f13")
    assert time.monotonic() - asked < 5
    assert app.config.hotkey == "auto" and "Recording in progress" in app._hud.last
    quit_and_wait(app)
    hung.set()


def test_quit_tells_what_a_hung_microphone_held_back(app, quick, monkeypatch):
    monkeypatch.setattr(shell, "_LOCK_WAIT_S", 0.05)
    insert.paste_text.return_value = "other-app"
    dictate(app)
    hung = threading.Event()
    app._recorder.start = Mock(side_effect=lambda: hung.wait(20))
    threading.Thread(target=app._on_start, daemon=True).start()
    until(lambda: app._recorder.start.called)
    run_worker(app)
    until(lambda: app._deferred)
    assert app._hud.last == "Обработва…"
    app._deferred.append(("втора", "втора", "red", 2.5))
    quit_and_wait(app)
    assert "Прозорецът се смени" in app._hud.pills[-2][0] and app._hud.last == "втора"
    hung.set()


def test_quit_lets_the_last_message_be_read(app, monkeypatch):
    monkeypatch.setattr(shell, "_QUIT_NOTE_S", 0.4)
    insert.paste_text.return_value = "other-app"
    run_worker(app)
    dictate(app)
    until(lambda: "Прозорецът се смени" in app._hud.last)
    until(lambda: app._unfinished == 0)
    asked = time.monotonic()
    quit_and_wait(app)
    assert time.monotonic() - asked >= 0.4 and "Прозорецът се смени" in app._hud.last


@pytest.mark.parametrize("recovers", [True, False])
def test_quit_tries_once_more_with_a_text_the_clipboard_refused(app, quick, recovers):
    insert.paste_text.return_value = "clipboard-error"
    insert.set_clipboard.side_effect = RuntimeError("busy")
    run_worker(app)
    dictate(app)
    until(lambda: "пазя текста" in app._hud.last)
    if recovers:
        insert.set_clipboard.side_effect = [RuntimeError("busy"), None]
    quit_and_wait(app)
    assert ("е в клипборда" if recovers else "не се запази") in app._hud.last


def test_quit_does_not_deny_a_text_the_clipboard_took_meanwhile(app, quick, monkeypatch):
    """It is free again only while the earlier messages are being read."""
    monkeypatch.setattr(stt, "transcribe",
                        lambda *_a, **_k: until(lambda: app._quitting) or heard("Среща утре"))
    insert.set_clipboard.side_effect = RuntimeError("busy")
    read = app._let_notes_be_read
    monkeypatch.setattr(app, "_let_notes_be_read", lambda: (
        read(), setattr(insert.set_clipboard, "side_effect", None)))
    dictate(app)
    run_worker(app)
    quit_and_wait(app)
    assert "Среща утре" in insert.set_clipboard.call_args.args[0]
    assert "е в клипборда" in app._hud.last


def test_quit_takes_the_text_of_a_worker_that_ends_just_then(app, quick):
    class Worker:
        def join(self, _timeout):
            pass

        def is_alive(self):  # it ends right before this answer
            app._rescued, app._unfinished = ["Среща утре."], 0
            return False

    app._worker_thread, app._unfinished = Worker(), 1
    app._drain()
    insert.set_clipboard.assert_called_once_with("Среща утре.")
    assert "е в клипборда" in app._hud.last


def test_quit_outwaits_a_stuck_model():
    assert shell._QUIT_MAX_S > FlowConfig().ollama_timeout_s


def test_quit_says_when_a_hung_microphone_took_the_recording(app, quick, monkeypatch):
    monkeypatch.setattr(shell, "_LOCK_WAIT_S", 0.1)
    hung = threading.Event()
    run_worker(app)
    app._on_start()
    app._recorder.stop = lambda: hung.wait(20)
    quit_and_wait(app)
    assert "не се запази" in app._hud.last
    app._jobs = Mock()  # a late end must not start anything
    hung.set()


def test_quit_says_so_when_the_key_was_released_before(app, quick, monkeypatch):
    monkeypatch.setattr(shell, "_LOCK_WAIT_S", 0.1)
    hung, stopping = threading.Event(), threading.Event()
    run_worker(app)
    app._on_start()
    app._recorder.stop = lambda: stopping.set() or hung.wait(20)
    threading.Thread(target=app._on_stop, args=(1.0,), daemon=True).start()
    assert stopping.wait(5)
    quit_and_wait(app)
    assert "не се запази" in app._hud.last
    app._jobs = Mock()  # a late end must not start anything
    hung.set()


@pytest.mark.parametrize("stuck", [False, True])
def test_quit_tells_a_failure_before_its_last_word(app, monkeypatch, stuck):
    """stuck: the next dictation is still being cleaned when quitting gives up."""
    monkeypatch.setattr(shell, "_QUIT_WAIT_S", 0.5)
    monkeypatch.setattr(shell, "_QUIT_NOTE_S", 0.3)
    shown, show = {}, app._hud.show
    monkeypatch.setattr(app._hud, "show", lambda text, *a, **k: (
        shown.setdefault(text, time.monotonic()), show(text, *a, **k)))
    transcribed, go_on = iter([RuntimeError("x"), heard("Втора")]), threading.Event()

    def transcribe(*_a, **_k):
        if not stuck:
            until(lambda: app._quitting)
        result = next(transcribed)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(stt, "transcribe", transcribe)
    if stuck:
        cleaned = cleanup.clean_transcript.return_value
        cleanup.clean_transcript.side_effect = lambda *_a: go_on.wait(10) and cleaned
    dictate(app)
    dictate(app)
    run_worker(app)
    if stuck:
        until(lambda: cleanup.clean_transcript.called)
    app._graceful_quit()
    until(lambda: app._icon.stop.called)
    go_on.set()
    insert.set_clipboard.assert_called_once_with("Втора")
    error, last = "По-ранна диктовка: Грешка — виж лога", app._hud.last
    assert "е в клипборда" in last and shown[last] - shown[error] >= 0.3


def test_a_note_waiting_for_its_turn_is_read_before_quitting(app, monkeypatch):
    monkeypatch.setattr(shell, "_QUIT_NOTE_S", 0.3)
    monkeypatch.setattr(shell.threading, "Timer", Mock())
    app._show_report("x", "✓", "green", 0.2)
    app._deferred.append(("текст", "бележка", "orange", 3.0))
    app._tell_deferred()
    app._quitting = True
    app._note_until = 0.0
    shell.threading.Timer.call_args.args[1]()  # it must not tell a second one meanwhile
    assert app._hud.last == "✓"
    app._quitting = False
    app._note_until = time.monotonic() + 0.2
    run_worker(app)
    asked = time.monotonic()
    quit_and_wait(app)
    assert app._hud.last == "бележка" and time.monotonic() - asked >= 0.4


def test_quitting_while_a_text_is_finished_does_not_lose_it(app):
    """Quit comes right after _handle_job has decided that the text goes in."""
    class Lock:
        def __enter__(self):
            pass

        def __exit__(self, *_exc):
            if cleanup.clean_transcript.called:
                app._quitting = True

    dictate(app)
    job, app._unfinished_lock = app._jobs.get(), Lock()
    app._handle_job(*job)
    insert.paste_text.assert_called_once()
    assert app._rescued == []


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_quit_works_even_when_the_microphone_does_not_stop(app, quick):
    app._on_start()
    app._recorder.stop = Mock(side_effect=OSError("device lost"))
    app._graceful_quit()
    until(lambda: app._icon.stop.called)


# ---- the tray menu ---------------------------------------------------------------------------

def _texts(menu):
    for item in menu.items:
        yield item.text
        if item.submenu is not None:
            yield from _texts(item.submenu)


def test_the_whole_menu_follows_the_interface_language(app):
    app.set_ui_language("en")
    app._icon.update_menu.assert_called()
    # the language picker names each language in its own words
    own = {"Български", "UI language / Език на интерфейса"}
    texts = [t for t in _texts(app._icon.menu) if t not in own]
    assert [t for t in texts if re.search("[а-яА-Я]", t)] == []
    assert {"Dictation language", "Quit PrivaVox", "Right Ctrl", "Bulgarian only",
            "Write dictated text to the log"} <= set(texts)
    app.set_ui_language("bg")
    assert "Спри PrivaVox" in list(_texts(app._icon.menu))


def test_the_menu_is_refreshed_in_every_state(app):
    app._state = "recording"
    app._icon.update_menu.reset_mock()
    app.set_ui_language("en")
    app._icon.update_menu.assert_called()


def test_the_chosen_model_is_ticked_under_its_full_name(app):
    app._models = ["llama3.2:3b", "todorov/bggpt:latest"]
    app.config.ollama_model = "todorov/bggpt"
    assert [i.text for i in app._model_items() if i.checked] == ["todorov/bggpt:latest"]
