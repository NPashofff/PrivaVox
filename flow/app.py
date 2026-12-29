"""Flow menu bar app: the UX shell around the dictation pipeline.

Run with:  python -m flow.app   (Flow.app bundle does exactly this)

Adds on top of the plain daemon (python -m flow):
- menu bar icon with live state (warming / ready / recording / processing)
- native macOS permission prompts (Accessibility + Input Monitoring get
  requested programmatically, so the user never hunts for the "+" button)
- audio cues on record start / insert / failure
- Quit, open-dictionary and open-log menu items
- pickers: език на диктовката, клавиш за диктовка (live listener swap), AI модел

The pipeline itself lives in flow.__main__ / flow.* and is unchanged.
"""

from __future__ import annotations

# ---- Windows crash-logging preamble (MUST stay first; stdlib-only) ----------
# pythonw.exe has no console: sys.stdout/stderr are None, so any exception —
# including one raised by the heavy top-level imports below (numpy at line ~30,
# the win32 shell at line ~48, and everything they pull in) — is otherwise
# swallowed with no trace and PrivaVox.log is never created. We arm logging
# BEFORE those imports so ANY failure (Python exception or native hard crash)
# lands in PrivaVox.log.
#
# Guarded on sys.platform == "win32", so macOS is a byte-for-byte no-op (the
# Flow.app launcher owns the mac redirect). `python -m flow` (the daemon entry,
# flow/__main__.py) never imports this module, so it is unaffected. Uses only
# stdlib (os, sys, faulthandler, traceback) — nothing here can fail on a broken
# third-party install, which is the whole point.
import os as _os
import sys as _sys

if _sys.platform == "win32":
    import faulthandler as _faulthandler

    def _privavox_early_log():
        # Do NOT import flow.paths here — it pulls flow.platform_impl and could
        # itself be part of a broken import graph. Recompute the path inline
        # with the same %LOCALAPPDATA%\PrivaVox contract paths.py encodes
        # (paths.runtime_dir / log_path). Small, deliberate duplication.
        base = _os.environ.get("LOCALAPPDATA") or _os.path.join(
            _os.path.expanduser("~"), "AppData", "Local")
        d = _os.path.join(base, "PrivaVox")
        try:
            _os.makedirs(d, exist_ok=True)
        except Exception:
            pass
        return open(_os.path.join(d, "PrivaVox.log"),
                    "a", buffering=1, encoding="utf-8", errors="replace")

    try:
        _privavox_log = _privavox_early_log()
        # pythonw → sys.stdout/stderr are None; redirect them NOW so every
        # print() and the interpreter's own traceback have somewhere to go.
        if _sys.stdout is None:
            _sys.stdout = _privavox_log
        if _sys.stderr is None:
            _sys.stderr = _privavox_log
        # Native hard crashes (a bad DLL inside numpy/pystray/…) → C traceback
        # in the log instead of a silent exit.
        _faulthandler.enable(file=_privavox_log)

        def _privavox_excepthook(exc_type, exc, tb):
            import traceback
            _privavox_log.write(
                "\n[flow.app] FATAL uncaught exception at startup:\n")
            traceback.print_exception(exc_type, exc, tb, file=_privavox_log)
            _privavox_log.flush()

        # Import-time failures escaping this module body route through here.
        _sys.excepthook = _privavox_excepthook
    except Exception:
        # Logging setup must NEVER be what kills startup — swallow and go on.
        pass
# ---- end preamble -----------------------------------------------------------

# Flow.app's own process gets no menu bar icon, so the app runs in its child.
if __name__ == "__main__" and _sys.platform == "darwin":
    from .platform_darwin import bundle_host as _bundle_host

    if _bundle_host.needed():
        _sys.exit(_bundle_host.run())

import ctypes
import json
import math
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

from . import __version__, i18n, logfile, paths
from .config import FlowConfig
from .dictionary import load_configured_dictionary
from .i18n import t
from .platform_impl import IS_MAC
from .undelivered import Undelivered

if IS_MAC:
    import AppKit
    import rumps

    from .hud import HUD
    from .platform_darwin import menubar_mac, user_input_mac
else:
    # The W2 pystray shell (flow/platform_win32/shell.py). Importing it
    # eagerly keeps a missing dependency (pystray/Pillow/…) loud at import
    # time — parity with the AppKit imports above; main() dispatches to it.
    from .platform_win32 import shell as _win_shell  # noqa: F401

    # `class FlowApp(rumps.App)` is a MODULE-LEVEL statement — it executes on
    # every platform, so its base class must resolve off-mac too. This stand-in
    # lets the module import cleanly on Windows; nothing mac-only is ever
    # instantiated there (main() dispatches to the win32 shell first). Without
    # it the import dies with a NameError — and under pythonw (no console) that
    # death is silent.
    class _MacOnly:
        App = object

    rumps = _MacOnly

_SETTINGS_PANES = {
    "input": "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent",
    "accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
    "microphone": "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
}

_LANGUAGE_S = 15.0      # live text: speech this long settles its language
_COUNTDOWN_S = 10       # the pill counts these last seconds of a recording

# Quitting: a dictation on its way gets this long to reach the field…
_QUIT_WAIT_S = 3.0
_QUIT_MAX_S = 30.0      # …and this long if its speech is not even recognized yet
_QUIT_STOP_S = 2.0      # for a microphone that hangs while nothing is recorded
_QUIT_NOTE_S = 2.5      # how long the last message stays before the app is gone
_QUIT_NOTES_MAX_S = 10.0  # and all the earlier ones that were not told yet

_LLM_RETRY_MAX_S = 60.0
# How cleanup.clean_transcript's fallback_reason begins when the model gave no
# answer at all, as opposed to an answer that was rejected.
_LLM_NO_ANSWER = ("URLError", "Connection failed", "Timeout after", "HTTP ")
_OLLAMA_SILENT = ("Ollama не отговаря", "Ollama is not responding")


def _langs() -> tuple[tuple[str, str], ...]:
    # dictation-language picker labels; t() is evaluated at menu-build time so
    # the active UI language (set before any menu is built) is honored, and a
    # live UI-language switch re-reads them on rebuild.
    return (("auto", t("Автоматично разпознаване", "Auto-detect")),
            ("bg", t("Само български", "Bulgarian only")),
            ("en", t("Само английски", "English only")))


def _hotkeys() -> tuple[tuple[str, str], ...]:
    # Curated push-to-talk keys for THIS platform (flow/hotkey.py knows more,
    # but the menu offers only combinations that make sense on a mac keyboard).
    return (("alt_r", t("Дясна ⌥ (Option)", "Right ⌥ (Option)")),
            ("cmd_r", t("Дясна ⌘ (Command)", "Right ⌘ (Command)")),
            ("f13", "F13"))


# how the key reads inside "задръж … и говори" status texts
def _hotkey_hints() -> dict[str, str]:
    return {"alt_r": t("дясната ⌥", "the right ⌥"),
            "cmd_r": t("дясната ⌘", "the right ⌘"),
            "f13": "F13"}


# The UI-language picker itself (independent of dictation language). Keys are
# the values written to config.ui_language / settings.json.
def _ui_langs() -> tuple[tuple[str, str], ...]:
    return (("bg", "Български"), ("en", "English"))


def _live_modes() -> tuple[tuple[str, str], ...]:
    # keys: flow.live.LIVE_MODES
    return (("off", t("Изключен", "Off")),
            ("hud", t("В балончето на екрана", "In the on-screen pill")),
            ("field", t("В полето, с чистене накрая", "In the field, cleaned up at the end")),
            ("field-raw", t("В полето, без чистене (най-бързо)",
                            "In the field, no cleanup (fastest)")))


# Back-compat module constants: some tests iterate _HOTKEYS / read _HOTKEY_HINTS
# directly (headless, before set_language). They resolve to the default-BG
# labels/hints, matching the pre-i18n literals byte-for-byte.
_LANGS = _langs()
_HOTKEYS = _hotkeys()
_HOTKEY_HINTS = _hotkey_hints()


def _stt_engines(available: set[str] | None = None) -> tuple[tuple[str, str], ...]:
    # turbo is offered only next to large-v3; without it "auto" is turbo itself
    large = available is None or "whisper-turbo" in available
    return (("auto", "Whisper large-v3" if large else "Whisper"),
            ("whisper-turbo", t("Whisper turbo (по-бърз)", "Whisper turbo (faster)")),
            ("govorbg", t("GovorBG (български, най-бърз)", "GovorBG (Bulgarian, fastest)")))


def _short(text: str, limit: int = 40) -> str:
    """`text` cut between two words, for the pill."""
    if len(text) <= limit:
        return text
    return text[:limit].rpartition(" ")[0].rstrip(" ,;:—-(") + "…"


def _norm_model(name: str) -> str:
    # Ollama resolves bare names to ":latest" — compare normalized
    return name if ":" in name else f"{name}:latest"


# ---- settings (module-level so the suite can test them headlessly) ----------

def load_settings(config: FlowConfig, path: str = "settings.json") -> None:
    """Tolerant settings.json → config merge (unknown/invalid keys ignored)."""
    from .hotkey import VALID_HOTKEYS
    from .live import LIVE_MODES

    try:
        s = _read_settings(path)
        if s.get("language_mode") in ("auto", "en", "bg"):
            config.language_mode = s["language_mode"]
        if s.get("ui_language") in ("bg", "en"):
            config.ui_language = s["ui_language"]
        if isinstance(s.get("ollama_model"), str) and s["ollama_model"]:
            config.ollama_model = s["ollama_model"]
        if isinstance(s.get("speaker_rhotacism"), bool):
            config.speaker_rhotacism = s["speaker_rhotacism"]
        if isinstance(s.get("hotkey"), str) and s["hotkey"] in VALID_HOTKEYS:
            config.hotkey = s["hotkey"]
        if s.get("stt_engine") in ("auto", "whisper-turbo", "govorbg"):
            config.stt_engine = s["stt_engine"]
        if s.get("live_mode") in LIVE_MODES:
            config.live_mode = s["live_mode"]
        if isinstance(s.get("manage_ollama"), bool):
            config.manage_ollama = s["manage_ollama"]
        if isinstance(s.get("debug_save_recording"), bool):
            config.debug_save_recording = s["debug_save_recording"]
        if type(s.get("collect_recordings")) is int and s["collect_recordings"] >= 0:
            config.collect_recordings = s["collect_recordings"]
        if isinstance(s.get("log_dictations"), bool):
            config.log_dictations = s["log_dictations"]
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"[flow.app] settings.json unreadable: {e!r}")


def _read_settings(path: str) -> dict:
    with open(path, encoding="utf-8-sig") as f:
        s = json.load(f)
    if not isinstance(s, dict):
        raise ValueError("not a JSON object")
    return s


def save_settings(config: FlowConfig, path: str = "settings.json") -> None:
    """Write the menu's settings and leave the other keys in the file alone.

    A file that can't be read (a typo made by hand) is kept as settings.json.bad.
    """
    unreadable = False
    try:
        try:
            s = _read_settings(path)
        except FileNotFoundError:
            s = {}
        except Exception as e:
            print(f"[flow.app] settings.json unreadable, kept as {path}.bad: {e!r}")
            s, unreadable = {}, True
        s.update({"language_mode": config.language_mode,
                  "ui_language": config.ui_language,
                  "ollama_model": config.ollama_model,
                  "speaker_rhotacism": config.speaker_rhotacism,
                  "hotkey": config.hotkey,
                  "live_mode": config.live_mode,
                  "stt_engine": config.stt_engine,
                  "manage_ollama": config.manage_ollama,
                  "debug_save_recording": config.debug_save_recording,
                  "collect_recordings": config.collect_recordings,
                  "log_dictations": config.log_dictations})
        # beside the file and then into its place: a crash or a full disk in
        # mid-write must not leave half a settings.json
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(s, f, ensure_ascii=False)
        if unreadable:
            os.replace(path, path + ".bad")
        os.replace(path + ".tmp", path)
    except Exception as e:
        print(f"[flow.app] settings.json write failed: {e!r}")


def _play(sound: str) -> None:
    subprocess.Popen(
        ["afplay", f"/System/Library/Sounds/{sound}.aiff"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def request_input_monitoring() -> bool:
    """Trigger the native Input Monitoring prompt (adds Flow to the list)."""
    try:
        iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
        iokit.IOHIDRequestAccess.restype = ctypes.c_bool
        iokit.IOHIDRequestAccess.argtypes = [ctypes.c_uint]
        return bool(iokit.IOHIDRequestAccess(1))  # kIOHIDRequestTypeListenEvent
    except Exception as e:  # pragma: no cover - depends on macOS
        print(f"[flow.app] IOHIDRequestAccess unavailable: {e!r}")
        return True


def request_accessibility() -> bool:
    """Trigger the native Accessibility prompt (adds Flow to the list)."""
    try:
        from ApplicationServices import (  # type: ignore
            AXIsProcessTrustedWithOptions,
            kAXTrustedCheckOptionPrompt,
        )

        return bool(AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True}))
    except Exception as e:  # pragma: no cover - depends on macOS
        print(f"[flow.app] AXIsProcessTrustedWithOptions unavailable: {e!r}")
        return True


def check_input_monitoring() -> bool:
    """Silent Input Monitoring check (no prompt): 0 == kIOHIDAccessTypeGranted."""
    try:
        iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
        iokit.IOHIDCheckAccess.restype = ctypes.c_int
        iokit.IOHIDCheckAccess.argtypes = [ctypes.c_uint]
        return iokit.IOHIDCheckAccess(1) == 0  # kIOHIDRequestTypeListenEvent
    except Exception:  # pragma: no cover - depends on macOS
        return True


def check_accessibility() -> bool:
    """Silent Accessibility check (no prompt)."""
    try:
        from ApplicationServices import AXIsProcessTrusted  # type: ignore

        return bool(AXIsProcessTrusted())
    except Exception:  # pragma: no cover - depends on macOS
        return True


class FlowApp(rumps.App):
    def __init__(self, config: FlowConfig | None = None) -> None:
        super().__init__("PrivaVox", quit_button=None)
        self._status_icon = None  # created with the status item, see _setup_menu_bar
        self.config = config or FlowConfig()
        self._load_settings()
        i18n.set_language(self.config.ui_language)
        self._state = "warming"
        self._status_text = t("Зареждане на моделите…", "Loading models…")
        self._missing: list[str] = []

        self._status_item = rumps.MenuItem(t("Зареждане на моделите…", "Loading models…"))
        self._perm_item = rumps.MenuItem(
            t("Отвори настройките за поверителност", "Open Privacy settings"),
            callback=self._open_settings)
        self._lang_menu = rumps.MenuItem(t("Език на диктовката", "Dictation language"))
        self._lang_items: dict[str, rumps.MenuItem] = {}
        for key, label in _langs():
            item = rumps.MenuItem(label, callback=self._pick_language)
            item._flow_lang = key
            self._lang_items[key] = item
            self._lang_menu.add(item)
        self._sync_language_checkmarks()
        self._hotkey_menu = rumps.MenuItem(t("Клавиш за диктовка", "Dictation key"))
        self._hotkey_items: dict[str, rumps.MenuItem] = {}
        for key, label in _hotkeys():
            item = rumps.MenuItem(label, callback=self._pick_hotkey)
            item._flow_hotkey = key
            self._hotkey_items[key] = item
            self._hotkey_menu.add(item)
        self._sync_hotkey_checkmarks()
        self._live_menu = rumps.MenuItem(t("Текст на живо", "Live text"))
        self._live_items: dict[str, rumps.MenuItem] = {}
        for key, label in _live_modes():
            item = rumps.MenuItem(label, callback=self._pick_live)
            item._flow_live = key
            self._live_items[key] = item
            self._live_menu.add(item)
        self._sync_live_checkmarks()
        self._stt_menu = rumps.MenuItem(t("Разпознаване на реч", "Speech recognition"))
        self._stt_items: dict[str, rumps.MenuItem] = {}
        for key, label in _stt_engines():
            item = rumps.MenuItem(label, callback=self._pick_stt_engine)
            item._flow_stt = key
            self._stt_items[key] = item
            self._stt_menu.add(item)
        self._sync_stt_checkmarks()
        self._model_menu = rumps.MenuItem(t("AI модел", "AI model"))
        self._model_items: dict[str, rumps.MenuItem] = {}
        self._ui_lang_menu = rumps.MenuItem(
            t("Език на интерфейса", "UI language"))
        self._ui_lang_items: dict[str, rumps.MenuItem] = {}
        for key, label in _ui_langs():
            item = rumps.MenuItem(label, callback=self._pick_ui_language)
            item._flow_ui_lang = key
            self._ui_lang_items[key] = item
            self._ui_lang_menu.add(item)
        self._sync_ui_language_checkmarks()
        self._manage_item = rumps.MenuItem(
            t("Спирай Ollama с PrivaVox", "Stop Ollama with PrivaVox"),
            callback=self._toggle_manage_ollama)
        self._sync_manage_checkmark()
        self._log_text_item = rumps.MenuItem(
            t("Записвай текста в лога", "Write dictated text to the log"),
            callback=self._toggle_log_dictations)
        self._sync_log_text_checkmark()
        self._dict_item = rumps.MenuItem(
            t("Отвори личния речник", "Open personal dictionary"),
            callback=self._open_dictionary)
        self._log_item = rumps.MenuItem(t("Покажи лога", "Show log"), callback=self._open_log)
        self._quit_item = rumps.MenuItem(t("Спри PrivaVox", "Quit PrivaVox"), callback=self._graceful_quit)
        self._settings_menu = rumps.MenuItem(t("Настройки", "Settings"))
        self._settings_menu.update([self._ui_lang_menu, self._manage_item, self._log_item,
                                    self._log_text_item])
        self.menu = [self._status_item, self._perm_item, None,
                     self._live_menu, self._lang_menu, self._hotkey_menu,
                     self._stt_menu, self._model_menu, self._dict_item, None, self._settings_menu, self._quit_item]
        for item, symbol in ((self._perm_item, "hand.raised"),
                             (self._live_menu, "text.bubble"),
                             (self._lang_menu, "globe"),
                             (self._hotkey_menu, "keyboard"),
                             (self._stt_menu, "waveform"),
                             (self._model_menu, "sparkles"),
                             (self._dict_item, "character.book.closed"),
                             (self._settings_menu, "gearshape"),
                             (self._quit_item, "power")):
            menubar_mac.set_symbol(item, symbol)
        self._stt_available = {"auto"}  # filled by _boot, the imports are slow
        self._speech_failed = False     # no speech model: _boot waits for a pick
        self._speech_loaded = threading.Event()
        self._sync_menu()
        rumps.events.before_start.register(self._setup_menu_bar)

        self._hud = HUD()
        # the previous dictation, where and when (time.monotonic) it went in
        self._last_inserted = ""
        self._last_target = None
        self._last_time = 0.0
        # recorder + focus-probe state; _rec_lock serializes hotkey callbacks
        # (listener thread) against the parallel focus probe, the time limit
        # and the results of earlier dictations
        self._recorder = None
        self._rec_lock = threading.Lock()
        self._recording_active = False
        self._stopping = False           # the microphone has not let go of it yet
        self._rec_gen = 0                # which recording a probe belongs to
        self._focus_verdict: tuple[str, str] = ("unknown", "not-probed")
        self._live_shown: tuple[str, str] | None = None  # preview in the pill
        self._seconds_left: int | None = None            # countdown in the pill
        # results to tell later (see _report): the first one leaves the list when
        # it has been in the pill (_telling) for its whole time (_kept_until,
        # time.monotonic()), so a new recording cannot cover it for good
        self._deferred: list[tuple] = []
        self._telling = False
        self._kept_until = 0.0
        self._status_stale = False  # see _refresh_status_text
        # live text (flow/live.py): the session of the recording in progress,
        # and how many dictations are still on their way into the field
        self._live = None
        self._ahead = None  # flow/ahead.py, same lifetime as the session
        self._unfinished = 0
        self._unfinished_lock = threading.Lock()
        # recognized dictations that are not finished, by number: their text, ""
        # once it is being inserted. From _abandoned on nothing is inserted and
        # the texts wait here for _drain(). All under _unfinished_lock.
        self._heard: dict[int, str] = {}
        self._job_count = 0
        self._abandoned = False
        # what could not be inserted: on the clipboard, or waiting for it
        self._undelivered = Undelivered(self._put_undelivered, self._undelivered_is_ours)
        self._undelivered.on_result = self._report_late_clipboard
        self._left_text, self._left_at = "", 0.0  # what it put there, and when
        self._clipboard_refused = False
        self._quitting = False
        # why dictations go in uncleaned (bg, en), None = cleanup works
        self._llm_down: tuple[str, str] | None = None
        self._llm_wake = threading.Event()
        self._llm_lock = threading.Lock()  # two threads must not start two servers
        # live push-to-talk listener + its callbacks (set once by _boot), so
        # the hotkey picker can stop/recreate the listener without a restart
        self._ptt = None
        self._ptt_callbacks: tuple | None = None
        # job = the arguments of _handle_job; None = quit
        self._jobs: queue.Queue[tuple | None] = queue.Queue()
        rumps.Timer(self._tick, 0.2).start()
        threading.Thread(target=self._boot, daemon=True).start()

    def _sync_manage_checkmark(self) -> None:
        self._manage_item.state = 1 if self.config.manage_ollama else 0

    def _toggle_manage_ollama(self, _sender=None) -> None:
        self.set_manage_ollama(not self.config.manage_ollama)

    def set_manage_ollama(self, enabled: bool) -> None:
        """Toggle whether quitting PrivaVox also stops Ollama.

        Turning it ON mid-session cannot retroactively adopt an Ollama we did
        not start, so it takes effect from the next launch; turning it OFF
        disowns the serve child we do have, leaving it running after quit.
        """
        from . import llm_service

        self.config.manage_ollama = enabled
        self._sync_manage_checkmark()
        self._save_settings()
        print(f"[flow.app] manage_ollama -> {enabled}")
        if enabled:
            owned = llm_service.owns_server()
            self._hud.show(
                t("Ollama ще спира с PrivaVox", "Ollama will stop with PrivaVox") if owned
                else t("Ollama ще спира с PrivaVox — от следващия старт",
                       "Ollama will stop with PrivaVox — from the next launch"),
                hide_after=2.5)
        else:
            llm_service.disown()
            self._hud.show(t("Ollama ще остава след изход", "Ollama will keep running after quit"),
                           hide_after=2.0)

    def _sync_log_text_checkmark(self) -> None:
        self._log_text_item.state = 1 if self.config.log_dictations else 0

    def _toggle_log_dictations(self, _sender=None) -> None:
        self.set_log_dictations(not self.config.log_dictations)

    def set_log_dictations(self, enabled: bool) -> None:
        self.config.log_dictations = enabled
        logfile.set_with_text(enabled)
        self._sync_log_text_checkmark()
        self._save_settings()
        print(f"[flow.app] log_dictations -> {enabled}")
        self._hud.show(
            t("Логът вече пази и текста на диктовките", "The log now keeps the dictated text too")
            if enabled else
            t("Текстът на диктовките не влиза в лога", "Dictated text stays out of the log"),
            hide_after=2.0)

    # ---- AI model -----------------------------------------------------------

    def set_ollama_model(self, name: str) -> None:
        self.config.ollama_model = name
        self._sync_model_checkmarks()
        self._save_settings()
        print(f"[flow.app] ollama model -> {name}")
        label = menubar_mac.model_label(name)
        self._hud.show(t(f"Модел: {label} — зареждане…", f"Model: {label} — loading…"),
                       hide_after=None)

        def warm() -> None:
            try:
                secs = self._load_llm()
            except Exception as e:
                print(f"[flow.app] model warm-up failed: {e!r}")
                if self.config.ollama_model == name:  # no other one picked meanwhile
                    problem = self._llm_problem(e)
                    self._llm_lost(problem)
                    reason = t(*problem)
                    self._report(None, t(f"Моделът не тръгна: {reason}", f"Model didn't start: {reason}"),
                                 "red", hide_after=3.0, keep=True, own_jobs=0)
                return
            print(f"[flow.app] model {name} warmed in {secs:.1f}s")
            if self.config.ollama_model != name:
                return
            self._llm_back()
            # before the end of the boot, or without a permission, it is not "ready"
            text = t(f"Готово — модел {label}", f"Ready — model {label}")
            self._report(text if self._state == "ready" else None,
                         t(f"Модел готов ({secs:.1f} s)", f"Model ready ({secs:.1f} s)"),
                         "green", hide_after=1.5, own_jobs=0)

        threading.Thread(target=warm, daemon=True).start()

    def _load_llm(self) -> float:
        """Start Ollama if needed and load the chosen model. Raises on failure."""
        from . import cleanup, llm_service

        with self._llm_lock:
            llm_service.ensure_running(self.config)
        return cleanup.warm_up(self.config)

    def _llm_problem(self, error: Exception) -> tuple[str, str]:
        """Why the model did not load, in words for the user (bg, en)."""
        models = self._fill_model_menu()
        model = self.config.ollama_model
        if models is None:
            return _OLLAMA_SILENT
        if _norm_model(model) not in {_norm_model(m) for m in models}:
            return (f"моделът {model} липсва — избери друг или пусни инсталатора",
                    f"model {model} is missing — pick another or run the installer")
        label = menubar_mac.model_label(model)
        return (_short(f"{label} не тръгна ({error}", 79) + ")",
                _short(f"{label} didn't start ({error}", 79) + ")")

    def _llm_lost(self, reason: tuple[str, str] = _OLLAMA_SILENT) -> None:
        """The model does not answer. Until _mend_llm() gets it back, dictations
        go in uncleaned at once instead of each waiting for it in vain."""
        self._llm_down = reason
        self._refresh_status_text()
        self._llm_wake.set()

    def _llm_back(self) -> None:
        if self._llm_down is None:
            return
        self._llm_down = None
        self._fill_model_menu()
        self._refresh_status_text()

    def _mend_llm(self) -> None:
        """Background thread: whenever cleanup is down, try until it is back."""
        delay = None  # until something goes wrong
        while not self._quitting:
            self._llm_wake.wait(delay)
            self._llm_wake.clear()
            if self._llm_down is None:
                delay = None
                continue
            if self._quitting:
                return
            model, error = self.config.ollama_model, None
            try:
                self._load_llm()
            except Exception as e:
                error = e
            if self.config.ollama_model != model:
                delay = 1.0  # that pick loads its own model
            elif error is not None:
                reason = self._llm_problem(error)
                if reason != self._llm_down:
                    print(f"[flow.app] cleanup is down: {reason[1]} ({error!r})")
                self._llm_down = reason
                self._refresh_status_text()
                delay = min(2 * (delay or 1.0), _LLM_RETRY_MAX_S)
            elif self._llm_down is not None:
                print("[flow.app] cleanup works again")
                self._llm_back()
                self._report(None, t("AI моделът е готов — диктовките вече се чистят",
                                     "The AI model is ready — dictations are cleaned up now"),
                             "green", hide_after=2.5, own_jobs=0)

    def _list_ollama_models(self) -> list[str] | None:
        """Model names known to Ollama; None when the server can't be reached."""
        try:
            from . import llm_service, local_http

            tags = local_http.get_json(f"{llm_service.base_url(self.config)}/api/tags", timeout=5)
            return sorted(m["name"] for m in tags.get("models") or [])
        except Exception as e:
            print(f"[flow.app] can't list Ollama models: {e!r}")
            return None

    def _fill_model_menu(self) -> list[str] | None:
        """Offer the models Ollama has; returns them, None = it is silent."""
        models = self._list_ollama_models()
        if models:
            from PyObjCTools import AppHelper
            AppHelper.callAfter(self._populate_model_menu, models)
        return models

    def _sync_model_checkmarks(self) -> None:
        for key, item in self._model_items.items():
            item.state = 1 if _norm_model(key) == _norm_model(self.config.ollama_model) else 0

    def _populate_model_menu(self, models: list[str]) -> None:
        """Add what is new to the model submenu; runs on the main thread."""
        for name in models:
            if name in self._model_items:
                continue
            item = rumps.MenuItem(menubar_mac.model_label(name),
                                  callback=lambda _s, n=name: self.set_ollama_model(n))
            self._model_items[name] = item
            # keyed by the full name: two builds may share a label
            self._model_menu[name] = item
        self._sync_model_checkmarks()

    def set_language_mode(self, key: str) -> None:
        label = dict(_langs())[key]
        self.config.language_mode = key
        self._sync_language_checkmarks()
        self._save_settings()
        print(f"[flow.app] language mode -> {key}")
        self._hud.show(t(f"Език: {label}", f"Language: {label}"), hide_after=1.2)

    # ---- hotkey picker ------------------------------------------------------

    def _hotkey_name(self) -> str:
        """config.hotkey with "auto" resolved to the platform default."""
        from . import hotkey as hotkey_mod

        try:
            return hotkey_mod.resolve_hotkey_name(self.config.hotkey)
        except ValueError:
            return self.config.hotkey

    def _hotkey_hint(self) -> str:
        """How "задръж … и говори" texts name the current key."""
        name = self._hotkey_name()
        return _hotkey_hints().get(name, name)

    def set_hotkey(self, key: str) -> None:
        """Menu pick: persist + live-swap the push-to-talk listener."""
        label = dict(_hotkeys()).get(key, key)
        # held for long only by a microphone that does not open: the menu must
        # not hang with it
        free = self._rec_lock.acquire(timeout=0.5)
        try:
            if not free or self._recording_active:
                # never kill an in-flight dictation from a menu click
                self._hud.show(t("⚠ Записът тече — пусни клавиша и опитай пак",
                                 "⚠ Recording in progress — release the key and try again"),
                               "orange", hide_after=2.5)
                return
            self.config.hotkey = key
            old, self._ptt = self._ptt, None
            if old is not None:
                old.stop()  # signal only — the old thread unwinds by itself
        finally:
            if free:
                self._rec_lock.release()
        self._sync_hotkey_checkmarks()
        self._refresh_status_text()  # it names the key to hold
        self._save_settings()
        print(f"[flow.app] hotkey -> {key}")
        if old is not None:
            self._start_ptt()  # same callbacks, fresh listener + thread
        # before _boot reaches the listener there is nothing to restart: the
        # first PushToTalk is built from config.hotkey, which is already set
        self._hud.show(t(f"Клавиш: {label}", f"Key: {label}"), hide_after=1.5)

    def _start_ptt(self) -> None:
        from . import hotkey as hotkey_mod

        on_start, on_stop, on_cancel = self._ptt_callbacks
        ptt = hotkey_mod.PushToTalk(on_start, on_stop, on_cancel, self.config)
        self._ptt = ptt
        threading.Thread(target=self._run_ptt, args=(ptt,), daemon=True).start()

    def _run_ptt(self, ptt) -> None:
        try:
            ptt.run_forever()
        except Exception as e:
            if self._ptt is ptt:  # a replaced listener winding down is no error
                self._set("error", t("Hotkey слушателят падна — виж лога",
                                     "Hotkey listener crashed — see the log"))
            print(f"[flow.app] hotkey listener failed: {e!r}")

    def _sync_hotkey_checkmarks(self) -> None:
        current = self._hotkey_name()
        for key, item in self._hotkey_items.items():
            item.state = 1 if key == current else 0

    def _pick_hotkey(self, sender) -> None:
        self.set_hotkey(sender._flow_hotkey)

    # ---- live text ----------------------------------------------------------

    def _sync_stt_checkmarks(self) -> None:
        for key, item in self._stt_items.items():
            item.state = 1 if key == self.config.stt_engine else 0

    def _pick_stt_engine(self, sender) -> None:
        self.set_stt_engine(sender._flow_stt)

    def set_stt_engine(self, key: str) -> None:
        """Menu pick: change the speech model without a restart. When none is
        loaded, picking the same one tries it again."""
        same = key == self.config.stt_engine and not self._speech_failed
        if same or key not in dict(_stt_engines()):
            return
        self.config.stt_engine = key
        self._sync_stt_checkmarks()
        self._save_settings()
        print(f"[flow.app] stt engine -> {key}")
        label = dict(_stt_engines(self._stt_available))[key]
        self._hud.show(t(f"Разпознаване: {label} — зареждане…",
                         f"Speech recognition: {label} — loading…"), hide_after=None)

        def load() -> None:
            from . import stt

            try:
                secs = self._load_speech(stt.switch_engine)
            except Exception as e:
                print(f"[flow.app] speech model failed: {e!r}")
                self._report(None, t(f"Моделът не тръгна: {e}", f"Model didn't start: {e}"),
                             "red", hide_after=3.0, keep=True, own_jobs=0)
                return
            print(f"[flow.app] speech model {self.config.stt_engine} ready in {secs:.1f}s")
            if self.config.stt_engine == key:
                self._report(None, t(f"Разпознаване: {label}", f"Speech recognition: {label}"),
                             "green", hide_after=1.8, own_jobs=0)
            if self._speech_failed:
                self._speech_failed = False
                self._speech_loaded.set()  # _boot goes on

        threading.Thread(target=load, daemon=True).start()

    def _load_speech(self, load) -> float:
        """load(config), going back to Whisper when GovorBG does not start."""
        try:
            return load(self.config)
        except Exception as e:
            if self.config.stt_engine != "govorbg":
                raise
            print(f"[flow.app] GovorBG не тръгна, връщам Whisper: {e!r}")
            self.config.stt_engine = "auto"
            self._hud.show(t("⚠ GovorBG не тръгна — ползвам Whisper",
                             "⚠ GovorBG didn't start — using Whisper"), "orange", hide_after=3.0)
            return load(self.config)

    def _sync_live_checkmarks(self) -> None:
        for key, item in self._live_items.items():
            item.state = 1 if key == self.config.live_mode else 0

    def _pick_live(self, sender) -> None:
        self.set_live_mode(sender._flow_live)

    def set_live_mode(self, key: str) -> None:
        """Menu pick; a recording in progress keeps the mode it started with."""
        self.config.live_mode = key
        self._sync_live_checkmarks()
        self._save_settings()
        print(f"[flow.app] live mode -> {key}")
        label = dict(_live_modes())[key]
        self._hud.show(t(f"Текст на живо: {label}", f"Live text: {label}"), hide_after=1.8)

    def _start_live(self, recorder) -> None:
        """Start the live-text session of the recording that just began."""
        from . import live, stt

        self._stop_live()
        if self.config.live_mode == "off":
            return

        language = None

        def transcribe(audio: np.ndarray) -> str:
            nonlocal language
            heard = stt.transcribe(audio, language=language, config=self.config)
            if audio.size >= _LANGUAGE_S * self.config.sample_rate:
                language = heard["language"]  # a later piece alone may mislead
            return "" if stt.is_hallucination(heard["text"]) else heard["text"]

        def can_type() -> bool | None:
            verdict, detail = self._focus_verdict
            if verdict not in ("text", "unknown"):
                return None  # remote session / no field: preview instead
            # not before the probe has answered, and never into the middle of
            # an earlier dictation that is still being inserted
            return detail != "probe-pending" and self._unfinished == 0

        def show(confirmed: str, tentative: str) -> None:
            self._live_shown = (confirmed, tentative)
            self._show_recording()

        typer = None
        if self.config.live_mode in live.FIELD_MODES:
            from .platform_darwin.field_mac import MacField

            typer = live.FieldTyper(MacField(self.config))
        self._live = live.LiveSession(
            self.config, recorder.snapshot, transcribe, show, typer, can_type,
            lead_in=self._lead_in)
        self._live.start()

    def _start_ahead(self, recorder) -> None:
        """Decode finished stretches of a long dictation while it goes on."""
        from . import ahead, stt

        self._stop_ahead()
        # field-raw has no accurate pass at the end, so there is none to hasten
        if self.config.live_mode != "field-raw" and stt.resolve_accurate_model(self.config):
            self._ahead = ahead.AheadTranscriber(self.config, recorder.snapshot)
            self._ahead.start()

    def _stop_ahead(self):
        ahead, self._ahead = self._ahead, None
        if ahead is not None:
            ahead.stop()
        return ahead

    def _stop_live(self):
        """Detach the current session (no more typing/preview) and return it."""
        session, self._live = self._live, None
        if session is not None:
            session.stop()
        return session

    def _lead_in(self) -> str:
        # consecutive dictations must not glue together:
        # "…точка.Искам" → "…точка. Искам"
        from . import insert

        return insert.lead_in(self._last_inserted, self._last_target, self._last_time)

    def _remember(self, text: str, target) -> None:
        """What the next dictation may have to continue ("" = nothing)."""
        self._last_inserted, self._last_target = text, target
        self._last_time = time.monotonic()

    def _enqueue(self, job: tuple) -> None:
        with self._unfinished_lock:
            self._unfinished += 1
        self._jobs.put(job)

    # ---- settings ---------------------------------------------------------

    def _load_settings(self) -> None:
        # settings.json lives in the app runtime dir (the process cwd)
        load_settings(self.config)
        logfile.set_with_text(self.config.log_dictations)

    def _save_settings(self) -> None:
        save_settings(self.config)

    def _sync_language_checkmarks(self) -> None:
        for key, item in self._lang_items.items():
            item.state = 1 if key == self.config.language_mode else 0

    def _pick_language(self, sender) -> None:
        self.set_language_mode(sender._flow_lang)

    # ---- UI-language picker ------------------------------------------------

    def _sync_ui_language_checkmarks(self) -> None:
        for key, item in self._ui_lang_items.items():
            item.state = 1 if key == self.config.ui_language else 0

    def _pick_ui_language(self, sender) -> None:
        self.set_ui_language(sender._flow_ui_lang)

    def set_ui_language(self, key: str) -> None:
        """Menu pick: switch the whole UI language live (menus + status + HUD).

        Guard mirrors the other pickers: ignore anything that isn't a real UI
        language. i18n.set_language() itself also rejects bad values, so a
        stray key never changes config or persists.
        """
        if key not in ("bg", "en"):
            return
        self.config.ui_language = key
        i18n.set_language(key)
        self._sync_ui_language_checkmarks()
        self._save_settings()
        print(f"[flow.app] ui language -> {key}")
        # Relabel every already-built menu item in place and refresh the live
        # status text — the change is visible immediately, no restart required.
        self._relabel_menus()
        self._refresh_status_text()
        self._hud.show(t("Език на интерфейса: Български",
                         "UI language: English"), hide_after=1.5)

    def _relabel_menus(self) -> None:
        """Re-apply t()-resolved titles to every menu item."""
        self._perm_item.title = t("Отвори настройките за поверителност", "Open Privacy settings")
        self._lang_menu.title = t("Език на диктовката", "Dictation language")
        for key, label in _langs():
            if key in self._lang_items:
                self._lang_items[key].title = label
        self._hotkey_menu.title = t("Клавиш за диктовка", "Dictation key")
        for key, label in _hotkeys():
            if key in self._hotkey_items:
                self._hotkey_items[key].title = label
        self._live_menu.title = t("Текст на живо", "Live text")
        for key, label in _live_modes():
            if key in self._live_items:
                self._live_items[key].title = label
        self._stt_menu.title = t("Разпознаване на реч", "Speech recognition")
        self._model_menu.title = t("AI модел", "AI model")
        self._ui_lang_menu.title = t("Език на интерфейса", "UI language")
        self._manage_item.title = t("Спирай Ollama с PrivaVox", "Stop Ollama with PrivaVox")
        self._dict_item.title = t("Отвори личния речник", "Open personal dictionary")
        self._log_item.title = t("Покажи лога", "Show log")
        self._log_text_item.title = t("Записвай текста в лога", "Write dictated text to the log")
        self._quit_item.title = t("Спри PrivaVox", "Quit PrivaVox")
        self._settings_menu.title = t("Настройки", "Settings")
        for name, item in self._model_items.items():
            item.title = menubar_mac.model_label(name)

    def _missing_text(self) -> str:
        names = {"accessibility": "Accessibility", "input": "Input Monitoring"}
        what = t(" и ", " and ").join(names[m] for m in self._missing)
        return t(f"Липсва: {what} — включи PrivaVox там, ще продължа сам",
                 f"Missing: {what} — enable PrivaVox there, I'll continue on my own")

    def _ready_text(self) -> str:
        if self._llm_down is not None:
            bg, en = self._llm_down
            return t(f"Готово, но без чистене: {bg}", f"Ready, but without cleanup: {en}")
        return t(f"Готово — задръж {self._hotkey_hint()} и говори",
                 f"Ready — hold {self._hotkey_hint()} and speak")

    def _refresh_status_text(self) -> None:
        """Re-render the status line after the UI language, the dictation key
        or the AI model's health changed. Only the idle "ready" line and the
        missing permissions have a stable, re-derivable text; transient states
        (recording/processing) are left to their next natural update.

        Never waits, because the menu calls it: opening the microphone may hold
        the lock for long. Then _tick() tries again."""
        self._status_stale = True
        if not self._rec_lock.acquire(blocking=False):
            return
        try:
            self._status_stale = False
            if self._state == "perm":
                text = self._missing_text()
            elif self._state == "ready" and not self._recording_active:
                text = self._ready_text()
            else:
                return
            if text != self._status_text:
                self._set(self._state, text)
        finally:
            self._rec_lock.release()

    # ---- UI plumbing ------------------------------------------------------

    def _set(self, state: str, text: str) -> None:
        self._state = state
        self._status_text = text
        print(f"[flow.app] {state}: {text}", flush=True)

    def _report(self, text: str | None, pill: str | None, color: str = "white",
                hide_after: float = 2.5, keep: bool = False, own_jobs: int = 1) -> None:
        """How a background job ended: status line (None = leave it as it is)
        and pill (None = hide it).

        While a newer dictation is recorded or processed both belong to it: the
        message is dropped or, with keep=True, told once that one is over.
        own_jobs: how many of the unfinished dictations are the caller's.
        """
        with self._rec_lock:
            if not self._recording_active and self._unfinished <= own_jobs:
                self._show_report(text, pill, color, hide_after)
                return
            print(f"[flow.app] not shown over a newer dictation: {text or pill}")
            if not keep:
                return
            if own_jobs:  # by then the user has seen how the newer one ended
                earlier = t("По-ранна диктовка: ", "Earlier dictation: ")
                text = text and earlier + text
                pill = "⚠ " + earlier + pill.removeprefix("⚠ ")
            if (text, pill, color, hide_after) not in self._deferred:
                self._deferred.append((text, pill, color, hide_after))

    def _show_report(self, text, pill, color, hide_after) -> None:
        if text is not None:
            self._set("ready", text)
        if pill is None:
            self._hud.hide()
        else:
            self._hud.show(pill, color, hide_after=hide_after)
        self._telling = False
        self._kept_until = 0.0 if pill is None else time.monotonic() + hide_after

    def _tell_deferred(self) -> None:
        """Main-thread timer: the messages that _report() had to put off, one
        after the other."""
        if (not self._deferred or time.monotonic() < self._kept_until
                or not self._rec_lock.acquire(blocking=False)):
            return
        try:
            self._forget_pasted()
            idle = not self._recording_active and self._unfinished == 0
            if self._deferred and (idle or self._abandoned):
                if self._telling:  # until now
                    self._deferred.pop(0)
                    self._telling = False
                if self._deferred:
                    self._show_report(*self._deferred[0])
                    self._telling = True
        finally:
            self._rec_lock.release()

    def _forget_pasted(self) -> None:
        """Drop the messages that ask for a paste the user has made since, with
        _rec_lock held. One paste brings all the texts they speak of."""
        if self._deferred and user_input_mac.keys.pasted_since(self._left_at):
            left = [m for m in self._deferred if "+V" not in (m[1] or "")]
            self._telling = self._telling and left[:1] == self._deferred[:1]
            self._deferred = left

    def _show_recording(self) -> None:
        """The pill of the recording in progress: where the text will go, the
        live text and the countdown to the time limit."""
        verdict, left = self._focus_verdict[0], self._seconds_left
        color = "red" if verdict not in ("remote", "soft-no-text") and left is None else "orange"
        if self._live_shown is not None:
            head = "● " if left is None else t(f"● още {left} s · ", f"● {left} s left · ")
            if verdict == "remote":
                head += t("Ctrl+V там: ", "Ctrl+V there: ")
            elif verdict == "soft-no-text":
                head = ("" if left is None else head) + t("⚠ Няма поле? ", "⚠ No field? ")
            self._hud.show_live(*self._live_shown, head, color)
            return
        text = t("● Записва…", "● Recording…")
        if left is not None:
            text += t(f" още {left} s", f" {left} s left")
        if verdict == "remote":
            text += t(" (отдалечена сесия → Ctrl+V там)", " (remote session → Ctrl+V there)")
        elif verdict == "soft-no-text":
            text += t(" ⚠ вероятно няма текстово поле", " ⚠ probably no text field")
        self._hud.show(text, color)

    def _setup_menu_bar(self) -> None:
        """Runs once, when rumps has created the status item."""
        # Menu bar only, no Dock icon. Set at runtime, not in Info.plist: a
        # re-sign would invalidate the TCC grants keyed to the bundle signature.
        AppKit.NSApplication.sharedApplication().setActivationPolicy_(
            AppKit.NSApplicationActivationPolicyAccessory)
        self._status_icon = menubar_mac.StatusIcon(
            self._nsapp.nsstatusitem, "menubar-icon.png")
        menubar_mac.on_reopen(lambda: self._hud.show(self._status_text, hide_after=2.0))

    def _tick(self, _sender) -> None:
        """Main-thread UI refresh; the state itself is set from any thread."""
        if self._status_icon is not None:
            degraded = self._state == "ready" and self._llm_down is not None
            self._status_icon.update("degraded" if degraded else self._state, self._status_text)
        if self._status_stale:
            self._refresh_status_text()
        self._tell_deferred()
        self._sync_menu()

    def _sync_menu(self) -> None:
        if self._status_item.title != self._status_text:
            self._status_item.title = self._status_text
        self._perm_item._menuitem.setHidden_(not self._missing)
        # hidden while there is nothing to choose from, or to try again
        self._stt_menu._menuitem.setHidden_(
            len(self._stt_available) < 2 and not self._speech_failed)
        engines = dict(_stt_engines(self._stt_available))
        for key, item in self._stt_items.items():
            item._menuitem.setHidden_(key not in self._stt_available)
            if item.title != engines[key]:
                item.title = engines[key]
        self._sync_stt_checkmarks()  # may fall back to Whisper on another thread
        for item, value in (
                (self._live_menu, dict(_live_modes())[self.config.live_mode]),
                (self._lang_menu, dict(_langs())[self.config.language_mode]),
                (self._hotkey_menu, dict(_hotkeys()).get(self._hotkey_name(), self._hotkey_name())),
                (self._stt_menu, engines[self.config.stt_engine]),
                (self._model_menu, menubar_mac.model_label(self.config.ollama_model))):
            menubar_mac.set_subtitle(item, value)

    def _open_settings(self, _sender) -> None:
        for pane in self._missing or ["input"]:
            subprocess.Popen(["open", _SETTINGS_PANES[pane]])

    def _open_dictionary(self, _sender) -> None:
        subprocess.Popen(["open", "-t", self.config.dictionary_path])

    def _open_log(self, _sender) -> None:
        subprocess.Popen(["open", paths.log_path()])

    # ---- startup ----------------------------------------------------------

    def _boot(self) -> None:
        try:
            self._start_up()
        except Exception as e:  # never a dead key behind "Затопляне…"
            traceback.print_exc()
            print(f"[flow.app] boot failed: {e!r}")
            self._set("error", t("PrivaVox не тръгна — виж лога и го пусни пак",
                                 "PrivaVox didn't start — see the log and start it again"))
            self._hud.show(t("PrivaVox не тръгна — виж лога", "PrivaVox didn't start — see the log"),
                           "red", hide_after=4.0)

    def _load_first_speech(self) -> None:
        """Load the speech model. Without one there is no dictation, so when it
        fails, wait until a pick from the menu works."""
        from . import stt

        self._stt_available = stt.available_choices(self.config)
        speech = "GovorBG" if self.config.stt_engine == "govorbg" else "Whisper"
        self._set("warming", t(f"Затопляне на {speech}…", f"Warming up {speech}…"))
        try:
            self._load_speech(stt.warm_up)
        except Exception as e:
            print(f"[flow.app] speech model failed: {e!r}")
            self._speech_failed = True
            self._set("error", t("Моделът за реч не тръгна — избери от „Разпознаване на реч“",
                                 "The speech model didn't start — pick one in “Speech recognition”"))
            self._hud.show(t("⚠ Моделът за реч не тръгна — избери друг от менюто",
                             "⚠ The speech model didn't start — pick another in the menu"),
                           "red", hide_after=5.0)
            self._speech_loaded.wait()

    def _start_up(self) -> None:
        from . import audio as audio_mod
        from . import llm_service

        # Permissions first: fire the native macOS prompts immediately, then
        # warm the models while the user clicks through them.
        ax_ok = request_accessibility()
        im_ok = request_input_monitoring()

        self._load_first_speech()

        # Dictation works without the AI model, only uncleaned: say so and keep
        # trying in the background. (Starting Ollama ourselves also decides
        # whether quitting stops it again.)
        self._set("warming", t("Затопляне на BgGPT (Ollama)…", "Warming up BgGPT (Ollama)…"))
        try:
            self._load_llm()
        except Exception as e:
            print(f"[flow.app] LLM warm-up failed: {e!r}")
            self._llm_lost(self._llm_problem(e))
        else:
            self._fill_model_menu()
        threading.Thread(target=self._mend_llm, daemon=True).start()

        dictionary = load_configured_dictionary(self.config)
        print(f"[flow.app] dictionary: {len(dictionary.terms)} term(s)")

        # macOS pre-adds Flow to the permission lists via the prompts above;
        # here we wait for the toggles and relaunch ourselves — the user never
        # has to restart anything by hand.
        print(f"[flow.app] permissions: accessibility={ax_ok} input_monitoring={im_ok}")
        if not (ax_ok and im_ok):
            self._missing = [m for m, ok in
                             (("accessibility", ax_ok), ("input", im_ok)) if not ok]
            self._set("perm", self._missing_text())
            for pane in self._missing:
                subprocess.Popen(["open", _SETTINGS_PANES[pane]])
            while not (check_accessibility() and check_input_monitoring()):
                time.sleep(2.0)
            bundle_path = os.environ.get("FLOW_BUNDLE_PATH")  # set by the launcher
            if bundle_path:
                # Relaunch through LaunchServices, NOT os.exec*: after exec the
                # process identity becomes the bare python binary and the TCC
                # grants (keyed to the Flow.app bundle) stop applying.
                # Single-instance lock: os._exit closes our flock fd, so the
                # kernel releases the lock with this process (any death does);
                # the child's `sleep 1` covers the gap before the new instance
                # acquires it.
                print(f"[flow.app] permissions granted — relaunching {bundle_path}")
                # os._exit runs no atexit handlers: hand our Ollama over now,
                # or the fresh instance would see it as a foreign server and
                # never stop it. The relaunched boot starts its own.
                llm_service.stop()
                subprocess.Popen(["/bin/zsh", "-c", 'sleep 1; open "$FLOW_BUNDLE_PATH"'])
                os._exit(0)
            # dev run (python -m flow.app, no bundle): the fresh grants apply
            # to listeners this same process creates next — keep booting; if
            # the listener still fails, the error path below reports it.
            print("[flow.app] permissions granted — продължавам без рестарт (dev режим)")

        # Microphone: opening a short input stream triggers the mic prompt now
        # instead of mid-first-dictation. Run with a timeout — CoreAudio can
        # occasionally hang the open, and that must not brick the boot.
        self._recorder = audio_mod.Recorder(self.config)  # the shared dictation recorder

        def _mic_preflight() -> None:
            # THROWAWAY Recorder, never the shared one: a hung preflight
            # thread waking up later must not clobber a live dictation.
            probe = audio_mod.Recorder(self.config)
            try:
                probe.start()
                time.sleep(0.2)
                probe.cancel()
                print("[flow.app] mic preflight: OK")
            except Exception as e:
                print(f"[flow.app] mic preflight failed: {e!r}")

        pf = threading.Thread(target=_mic_preflight, daemon=True)
        pf.start()
        pf.join(timeout=5.0)
        if pf.is_alive():
            print("[flow.app] mic preflight hung (>5s) — continuing; "
                  "the mic prompt will appear on the first dictation")

        threading.Thread(target=self._worker, daemon=True).start()
        user_input_mac.keys.start()  # see insert.lead_in and same_target

        self._set("ready", self._ready_text())
        if self._llm_down is not None:
            self._hud.show("⚠ " + self._ready_text(), "orange", hide_after=5.0)
        else:
            self._hud.show(t(f"PrivaVox е готов — задръж {self._hotkey_hint()} и говори",
                             f"PrivaVox is ready — hold {self._hotkey_hint()} and speak"),
                           hide_after=3.0)
        _play("Glass")

        # callbacks live on self so the hotkey picker can rebuild the listener
        self._ptt_callbacks = (self._on_start, self._on_stop, self._on_cancel)
        self._start_ptt()

    # ---- recording: hotkey callbacks (dispatcher thread) and their helpers ---

    def _probe_focus(self, gen: int) -> None:
        # Runs in parallel with an already-recording mic (the AX round
        # trip costs 0.25–6 s worst case and must not delay audio).
        from . import focus

        verdict, detail = focus.focused_text_target()
        with self._rec_lock:
            if gen != self._rec_gen or not self._recording_active:
                return  # that recording is already gone — verdict is moot
            self._focus_verdict = (verdict, detail)
            if verdict == "no-text":
                # bare desktop: nothing to dictate into — cancel the
                # 50–300 ms of recording that already happened
                self._recording_active = False
                self._stop_live()  # typed nothing: it waits for our verdict
                self._stop_ahead()
                self._recorder.cancel()
                print(f"[flow.app] recording cancelled: no text field ({detail})")
                _play("Basso")
                self._set("ready", t("Няма избрано текстово поле — кликни в поле",
                                     "No text field selected — click into a field"))
                self._hud.show(t("⚠ Няма избрано текстово поле — кликни в поле и опитай пак",
                                 "⚠ No text field selected — click into a field and try again"),
                               "orange", hide_after=2.5)
            elif verdict == "soft-no-text":
                # doubtful target (cell/button/group): record anyway,
                # but say so — the insert keeps a clipboard safety net
                print(f"[flow.app] doubtful text target ({detail}) — recording continues")
                self._show_recording()
            elif verdict == "remote":
                # remote-desktop session: record, but the insert will only
                # put text on the clipboard (Cmd-V would type garbage there)
                print(f"[flow.app] remote-desktop target ({detail}) — clipboard only")
                self._show_recording()

    def _watch_limit(self, gen: int) -> None:
        """Count down the last seconds before max_recording_s, where the
        recorder starts to drop what is said, and end the recording there."""
        while True:
            time.sleep(0.1)
            with self._rec_lock:
                if gen != self._rec_gen or not self._recording_active:
                    return
                left = self.config.max_recording_s - self._recorder.captured_s
                if 0 < left <= _COUNTDOWN_S and math.ceil(left) != self._seconds_left:
                    self._seconds_left = math.ceil(left)
                    self._show_recording()
            if left <= 0:
                self._on_stop(self.config.max_recording_s, gen)
                return

    def _on_start(self) -> None:
        from . import cleanup

        # Mic FIRST — recording begins the instant the key goes down.
        # The focus probe used to run before this and its AX round-trip
        # (0.25 s Electron nudge, seconds on a hung app) clipped the
        # first word. Now it runs in parallel and cancels retroactively.
        with self._rec_lock:
            if self._quitting:
                return
            try:
                self._recorder.start()
            except Exception as e:
                self._recording_active = False
                self._set("error", t("Микрофонът отказа — виж Privacy → Microphone",
                                     "Microphone refused — see Privacy → Microphone"))
                self._hud.show(t("Микрофонът отказа достъп", "Microphone refused access"),
                               "red", hide_after=2.5)
                print(f"[flow.app] mic error: {e!r}")
                return
            self._recording_active = True
            self._forget_pasted()
            if self._telling:  # seen by now, or to be told again later
                if time.monotonic() >= self._kept_until:
                    self._deferred.pop(0)
                self._telling = False
            if self._unfinished == 0 and not self._deferred:
                self._undelivered.settled()  # nothing left to tell about it
            self._rec_gen += 1
            gen = self._rec_gen
            self._focus_verdict = ("unknown", "probe-pending")
            self._live_shown = self._seconds_left = None
            self._set("recording", t("Записва… (Esc отказва)", "Recording… (Esc cancels)"))
            self._show_recording()
        _play("Tink")
        if self.config.live_mode != "field-raw":  # that mode has no cleanup
            if self._llm_down is not None:
                self._llm_wake.set()  # needed soon: try again now
            else:
                threading.Thread(target=cleanup.prime, args=(self.config,), daemon=True).start()
        try:
            self._start_live(self._recorder)
        except Exception as e:  # never at the expense of the dictation
            print(f"[flow.app] live text failed to start: {e!r}")
        try:
            self._start_ahead(self._recorder)
        except Exception as e:
            print(f"[flow.app] ahead transcription failed to start: {e!r}")
        threading.Thread(target=self._probe_focus, args=(gen,), daemon=True).start()
        threading.Thread(target=self._watch_limit, args=(gen,), daemon=True).start()

    def _on_stop(self, held_s: float, gen: int | None = None) -> None:
        """The key was released, or the time limit of recording `gen` is up."""
        from . import audio as audio_mod
        from . import insert

        with self._rec_lock:
            if not self._recording_active or gen not in (None, self._rec_gen):
                return
            self._stopping = True  # first: _drain_and_quit() reads both
            self._recording_active = False
            try:
                session = self._stop_live()
                ahead = self._stop_ahead()
                audio = self._recorder.stop()
            finally:
                self._stopping = False
            # snapshot the parallel probe's verdict: the worker must NOT
            # re-probe at insert time (second AX round-trip on the hot
            # path); a probe still pending simply means "unknown"
            verdict = self._focus_verdict
            # Capture diagnostics for EVERY take: choppy transcripts with a
            # correct mic usually mean dropped buffers (overflows>0) or a
            # slow stream open eating the first syllable (start_delay).
            print(f"[flow.app] audio: {audio_mod.duration_s(audio, self.config.sample_rate):.2f}s "
                  f"rms={audio_mod.rms(audio):.4f} overflows={self._recorder.overflows} "
                  f"start_delay={self._recorder.start_delay_s * 1000:.0f}ms")
            if held_s < self.config.min_recording_s:
                self._set("ready", self._ready_text())
                self._hud.hide()
                return
            # the text belongs where the user is now, not where they go meanwhile
            target = insert.front_target()
            self._set("processing", t("Обработва…", "Processing…"))
            if gen is not None or self._recorder.truncated:
                # the user may still be talking: this must be heard and seen
                print(f"[flow.app] recording ended at the limit of {self.config.max_recording_s:.0f}s")
                _play("Ping")
                minutes = f"{self.config.max_recording_s / 60:g}"
                self._hud.show(t(f"Записът спря на {minutes} мин — обработва…",
                                 f"Recording stopped at {minutes} min — processing…"), "orange")
            else:
                self._hud.show(t("Обработва…", "Processing…"))
            self._enqueue((audio, verdict, session, ahead, target))

    def _on_cancel(self) -> None:
        with self._rec_lock:
            if not self._recording_active:
                return
            self._recording_active = False
            session = self._stop_live()
            self._stop_ahead()
            self._recorder.cancel()
            self._set("ready", t("Отказано — готово за нова диктовка",
                                 "Cancelled — ready for a new dictation"))
            self._hud.show(t("✕ Отказано", "✕ Cancelled"), hide_after=1.0)
            if session is not None:
                self._enqueue((None, ("unknown", "cancelled"), session))

    # ---- dictation worker -------------------------------------------------

    def _worker(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            with self._unfinished_lock:
                self._job_count += 1
                number = self._job_count
            try:
                self._handle_job(*job, number=number)
            except Exception as e:  # one bad job must not end all dictation
                print(f"[flow.app] dictation job failed: {e!r}")
                self._report_error()
            finally:
                with self._unfinished_lock:
                    if not (self._abandoned and self._heard.get(number)):
                        self._heard.pop(number, None)
                        self._unfinished -= 1

    def _handle_job(self, audio, probe, session=None, ahead=None, target=None,
                    number: int = 0) -> None:
        """One recording, in the order they were made.

        audio     what was said; None = cancelled, take back the live text
        probe     focus verdict snapshotted at the end of the recording
        session   its live text (flow/live.py) or None
        ahead     its AheadTranscriber or None
        target    insert.front_target() at the end of the recording
        number    its key in self._heard
        """
        # Lazy imports: keeps the pipeline stack (flow.__main__ → numpy again,
        # flow.cleanup, flow.stt) off flow.app's module-load path. It runs on
        # this worker thread the first time a job arrives — mac behaviour is
        # unchanged (run_pipeline is only ever called here), and on win32 the
        # shell has its own lazy re-import (shell.py), so nothing is lost.
        from . import recordings, stt
        from .__main__ import run_pipeline

        if session is not None:
            session.join()  # from here on only this thread types
        if audio is None:  # Esc
            if session.typed and not session.undo():
                print("[flow.app] cancelled: live text left in the field (focus moved)")
                self._report(None, t("✕ Отказано — написаното остана в полето",
                                     "✕ Cancelled — the typed text is still in the field"),
                             "orange", keep=True)
            return
        # the mode the recording started with, not a later menu pick
        raw_mode = session is not None and session.mode == "field-raw"
        llm_down = None if raw_mode else self._llm_down
        if self.config.debug_save_recording:
            # cwd is the app runtime dir (the launcher cd's there), so the
            # take lands next to settings.json as last-recording.wav.
            try:
                recordings.write_wav("last-recording.wav", audio, self.config.sample_rate)
            except Exception as e:
                print(f"[flow.app] debug wav save failed: {e!r}")

        def transcribe(samples: np.ndarray) -> stt.SttResult:
            if ahead is not None:
                heard = ahead.finish(samples)
            else:
                heard = stt.transcribe(samples, config=self.config, accurate=not raw_mode)
            if not stt.is_hallucination(heard["text"]):
                with self._unfinished_lock:
                    self._heard[number] = heard["text"]
            return heard

        try:
            clean = not raw_mode and llm_down is None and not self._abandoned
            result = run_pipeline(audio, self.config, clean=clean, transcribe=transcribe)
            kept = recordings.collect(audio, result, self.config)
            with self._unfinished_lock:
                if self._abandoned:
                    return  # quitting: _drain() puts the text on the clipboard
                if number in self._heard:
                    self._heard[number] = ""
            if llm_down is not None:
                result.used_fallback, result.fallback_reason = True, t(*llm_down)
            elif (result.fallback_reason or "").startswith(_LLM_NO_ANSWER):
                print(f"[flow.app] the AI model gave no answer: {result.fallback_reason}")
                result.fallback_reason = t(*_OLLAMA_SILENT)
                self._llm_lost()
            typed = session is not None and bool(session.typed)
            if typed and result.status != "ok":
                session.undo()  # the full pass says it was only noise
            if result.status == "too-short":
                self._report(t("Твърде кратко — игнорирано", "Too short — ignored"), None)
            elif result.status == "silence":
                text = t("Тишина — нищо не е вмъкнато", "Silence — nothing inserted")
                self._report(text, text, hide_after=1.6, keep=True)
            elif result.status == "hallucination":
                print(f"[flow.app] hallucination filtered: {logfile.text(result.raw_text)!r}")
                self._report(t("Шум/халюцинация — нищо не е вмъкнато",
                               "Noise/hallucination — nothing inserted"),
                             t("Само шум — нищо не е вмъкнато", "Just noise — nothing inserted"),
                             hide_after=1.6, keep=True)
            else:
                print(f"[flow.app] lang={result.language} (whisper detected: {result.detected_language})")
                print(f"[flow.app] raw:     {logfile.text(result.raw_text)}")
                print(f"[flow.app] cleaned: {logfile.text(result.cleaned_text)}")
                if result.used_fallback:
                    print(f"[flow.app] cleanup fell back to raw transcript ({result.fallback_reason})")
                if typed:
                    self._finish_live(session, result, probe[1], target)
                elif probe[0] == "remote":
                    self._insert_remote(result, probe[1])
                else:
                    self._insert(result, probe, target, kept)
        except Exception as e:
            print(f"[flow.app] pipeline error: {e!r}")
            self._report_error()

    def _report_error(self) -> None:
        _play("Basso")
        self._report(t("Грешка при обработка — виж лога", "Processing error — see the log"),
                     t("Грешка — виж лога", "Error — see the log"), "red", keep=True)

    def _report_inserted(self, result, kept: str = "") -> None:
        _play("Pop")
        total = result.timings.get("total_s", 0)
        if result.used_fallback:
            # what follows a dash is advice; the status line has it in full
            reason = _short((result.fallback_reason or "").split(" — ")[0])
            self._report(t(f"Вмъкнато без чистене ({total:.1f} s)",
                           f"Inserted without cleanup ({total:.1f} s)"),
                         t(f"Вмъкнато без чистене ({reason})",
                           f"Inserted without cleanup ({reason})"), "orange")
        else:
            self._report(t(f"Вмъкнато ({total:.1f} s) — готово", f"Inserted ({total:.1f} s) — done"),
                         t("✓ Вмъкнато", "✓ Inserted") + kept, "green", hide_after=1.2)

    # ---- text that could not be inserted ------------------------------------

    def _put_undelivered(self, text: str) -> None:
        from . import insert

        insert.set_clipboard(text)
        self._left_text, self._left_at = text, time.monotonic()

    def _undelivered_is_ours(self) -> bool:
        """Does the clipboard hold our text, not pasted by the user yet? By
        content: a dictation inserted meanwhile has put it there anew."""
        from . import insert

        return (not user_input_mac.keys.pasted_since(self._left_at)
                and insert.get_clipboard() == self._left_text)

    def _put_remote(self, text: str) -> None:
        from . import insert

        if insert.paste_remote(text, self.config) == "clipboard-error":
            raise RuntimeError("paste_remote")
        self._left_text, self._left_at = text, time.monotonic()

    def _keep(self, text: str, **how) -> bool:
        """Leave `text` on the clipboard for the user to paste, after what they
        could not have pasted yet. When the clipboard refuses, say so and keep trying.
        how: see Undelivered.keep()"""
        self._clipboard_refused = not self._undelivered.keep(text, **how)
        if self._clipboard_refused:
            self._report(t("Клипбордът не отговори — пазя текста и опитвам пак",
                           "Clipboard didn't respond — keeping the text and trying again"),
                         t("⚠ Клипбордът не отговори — пазя текста и опитвам пак до минута",
                           "⚠ Clipboard didn't respond — keeping the text, retrying for a minute"),
                         "orange", hide_after=3.0, keep=True)
        return not self._clipboard_refused

    def _several(self) -> str:
        """The end of a pill about the clipboard when it holds more than one."""
        count = self._undelivered.count
        return t(f" · {count} диктовки", f" · {count} dictations") if count > 1 else ""

    def _report_late_clipboard(self, ok: bool) -> None:
        """The end of those attempts."""
        self._clipboard_refused = False
        if ok:
            _play("Glass")
            self._report(t("Текстът вече е в клипборда — постави го", "The text is on the clipboard now — paste it"),
                         t("✓ Текстът вече е в клипборда — постави го",
                           "✓ The text is on the clipboard now — paste it") + self._several(),
                         "green", hide_after=4.0, keep=True, own_jobs=0)
        else:
            _play("Basso")
            self._report(t("Клипбордът не отговори — текстът не се запази, диктувай пак",
                           "Clipboard didn't respond — the text was not saved, dictate again"),
                         t("⚠ Клипбордът не отговори, текстът не се запази — диктувай пак",
                           "⚠ Clipboard didn't respond, the text was not saved — dictate again"),
                         "red", hide_after=5.0, keep=True, own_jobs=0)

    def _insert_remote(self, result, field_detail: str) -> None:
        # remote-desktop: the text only goes to the clipboard, the user pastes
        # it with a physical Ctrl+V — insert_mac.paste_remote says why.
        # Research: Microsoft RDC docs; needs clipboard redirection ON.
        # See README → Troubleshooting.
        self._remember("", None)  # remote clipboard is volatile
        ok = self._keep(result.cleaned_text, put=self._put_remote)
        print(f"[flow.app] remote-desktop ({field_detail}) — {'ready' if ok else 'clipboard-error'} "
              f"| total {result.timings.get('total_s', 0):.2f}s")
        if not ok:
            return
        _play("Glass")
        self._report(t("Отдалечена сесия — натисни Ctrl+V", "Remote session — press Ctrl+V"),
                     t("✓ Готово за Ctrl+V (отдалечена сесия)",
                       "✓ Ready for Ctrl+V (remote session)") + self._several(),
                     "green", hide_after=2.0, keep=True)

    def _insert(self, result, probe, target, kept: str) -> None:
        from . import insert

        # The focus verdict must never block an insert (Electron apps hide
        # their AX tree → "unknown"). It was probed DURING recording and
        # travels with the job: no second AX round-trip on the hot path.
        verdict, field_detail = probe
        text = self._lead_in() + result.cleaned_text
        status = insert.paste_text(text, self.config, target=target, leave=False)
        print(f"[flow.app] insert: {status} | field: {field_detail} "
              f"| total {result.timings.get('total_s', 0):.2f}s")
        if status == "pasted" and verdict not in ("no-text", "soft-no-text"):
            self._remember(text, target)
            self._report_inserted(result, kept)
            return
        # nothing (certain) was pasted: no success sound, nothing to continue
        self._remember("", None)
        if not self._keep(result.cleaned_text):
            return
        if status == "other-app":
            self._report(t("Прозорецът се смени — текстът е в клипборда (Cmd+V)",
                           "The window changed — text is on the clipboard (Cmd+V)"),
                         t("⚠ Прозорецът се смени — текстът е в клипборда, Cmd+V",
                           "⚠ The window changed — text is on the clipboard, Cmd+V") + self._several(),
                         "orange", hide_after=3.0, keep=True)
        elif status == "clipboard-only":
            self._report(t("Няма Accessibility — текстът е в клипборда (Cmd+V)",
                           "No Accessibility — text is on the clipboard (Cmd+V)"),
                         t("⚠ Няма Accessibility — текстът е в клипборда, Cmd+V",
                           "⚠ No Accessibility — text is on the clipboard, Cmd+V") + self._several(),
                         "orange", hide_after=3.0, keep=True)
        elif status == "clipboard-error":  # and a moment later it was fine
            self._report(t("Не се вмъкна — текстът е в клипборда (Cmd+V)",
                           "Not inserted — text is on the clipboard (Cmd+V)"),
                         t("⚠ Не се вмъкна — текстът е в клипборда, Cmd+V",
                           "⚠ Not inserted — text is on the clipboard, Cmd+V") + self._several(),
                         "orange", hide_after=3.0, keep=True)
        else:
            # doubtful paste target: the clipboard is a safety net
            self._report(t("Няма поле? Текстът е и в клипборда (Cmd+V)",
                           "No field? Text is also on the clipboard (Cmd+V)"),
                         t("⚠ Няма поле? Текстът е и в клипборда — Cmd+V",
                           "⚠ No field? Text is also on the clipboard — Cmd+V") + self._several(),
                         "orange", hide_after=3.0, keep=True)

    def _finish_live(self, session, result, field_detail: str, target) -> None:
        """Live words are already in the field: complete or replace them."""
        ok = session.finish(result.raw_text, result.cleaned_text)
        print(f"[flow.app] live insert ({session.mode}): {'ok' if ok else 'clipboard'} "
              f"| field: {field_detail} | total {result.timings.get('total_s', 0):.2f}s")
        if ok:
            self._remember(session.typed, target)
            self._report_inserted(result)
            return
        # the caret or the app changed: deleting blindly could eat the
        # user's own text, so what was typed stays and the rest is theirs
        self._remember("", None)
        if not self._keep(result.cleaned_text):
            return
        if session.gap:
            self._report(t("В полето липсват думи — целият текст е в клипборда (Cmd+V)",
                           "Words are missing in the field — the full text is on the clipboard (Cmd+V)"),
                         t("⚠ В полето липсват думи — целият текст е в клипборда, Cmd+V",
                           "⚠ Words are missing in the field — the full text is on the clipboard, Cmd+V")
                         + self._several(), "orange", hide_after=4.0, keep=True)
            return
        self._report(t("Полето се смени — целият текст е в клипборда (Cmd+V)",
                       "The field changed — the full text is on the clipboard (Cmd+V)"),
                     t("⚠ Полето се смени — целият текст е в клипборда, Cmd+V",
                       "⚠ The field changed — the full text is on the clipboard, Cmd+V") + self._several(),
                     "orange", hide_after=3.0, keep=True)

    # ---- quit ---------------------------------------------------------------

    def _graceful_quit(self, _sender=None) -> None:
        """Quit from the menu. A dictation on its way is not lost: it reaches
        its field or at least the clipboard. That is waited for on a thread of
        its own, so the pill can say what is going on."""
        if self._quitting:
            return
        self._quitting = True
        print("[flow.app] quit requested — finishing the dictation queue")
        threading.Thread(target=self._drain_and_quit, daemon=True).start()

    def _drain_and_quit(self) -> None:
        from PyObjCTools import AppHelper

        from . import llm_service

        try:
            # No-op unless recording. On a thread of its own: a microphone that
            # hangs, or holds the lock while it opens, must not stop the quit.
            recording = self._recording_active or self._stopping
            stop = threading.Thread(target=self._on_stop, args=(self.config.min_recording_s,),
                                    daemon=True)
            stop.start()
            if not recording:
                stop.join(_QUIT_STOP_S)
            self._drain(stopping=stop.is_alive if recording else lambda: False)
            # After the drain: the last dictation still needs its cleanup call.
            llm_service.stop()
        except Exception as e:
            print(f"[flow.app] quit: {e!r}")
        finally:
            AppHelper.callAfter(rumps.quit_application)

    def _keep_last(self, text: str) -> None:
        if self._undelivered.keep(text):
            self._clipboard_refused = False

    def _drain(self, stopping) -> None:
        """Dictations get _QUIT_WAIT_S to reach their field. After that they are
        only recognized, for _QUIT_MAX_S at most, and go to the clipboard.
        stopping() = the microphone still has the last one."""
        def waiting() -> int:  # in this order: a stopped recording is in the queue
            return int(stopping()) + self._unfinished

        def say_so() -> None:
            self._telling = False  # covered before its time: once more later
            self._hud.show(t("Довършвам последната диктовка и спирам…",
                             "Finishing the last dictation, then quitting…"))

        started = time.monotonic()
        while waiting() and time.monotonic() - started < _QUIT_WAIT_S:
            time.sleep(0.05)
        with self._unfinished_lock:
            self._abandoned = waiting() > 0
        if self._abandoned:
            say_so()
            # the worker may be stuck in a cleanup whose text we have already
            threading.Thread(target=self._worker, daemon=True).start()
        while True:
            with self._unfinished_lock:
                texts = [text for _, text in sorted(self._heard.items()) if text]
                lost = waiting() - len(texts)
            if lost <= 0 or time.monotonic() - started >= _QUIT_MAX_S:
                break
            time.sleep(0.05)
        until = time.monotonic() + _QUIT_NOTES_MAX_S
        saving = bool(texts) or self._clipboard_refused
        if saving:
            say_so()
            # on a thread of its own: a clipboard that hangs, here or in the
            # attempt under way, has the same time limit as the messages
            self._clipboard_refused = True
            copying = threading.Thread(target=self._keep_last, args=("\n".join(texts),),
                                       daemon=True)
            copying.start()
            copying.join(_QUIT_NOTES_MAX_S)
        # what was said about the earlier ones must be seen too
        while (self._deferred or self._clipboard_refused
               or time.monotonic() < self._kept_until) and time.monotonic() < until:
            self._tell_deferred()
            time.sleep(0.05)
        if not saving and lost <= 0:
            return
        copied = saving and not self._clipboard_refused
        print(f"[flow.app] quit: {len(texts)} dictation(s) {'' if copied else 'NOT '}"
              f"on the clipboard, not recognized: {lost}")
        if not copied:
            self._hud.show(t("Последната диктовка не се запази", "The last dictation was not saved"), "red")
        elif lost > 0:
            self._hud.show(t("Не всичко се запази — останалото е в клипборда, Cmd+V",
                             "Not everything was saved — the rest is on the clipboard, Cmd+V"), "red")
        elif len(texts) > 1 or self._undelivered.count > 1:
            self._hud.show(t("Последните диктовки са в клипборда — Cmd+V",
                             "The last dictations are on the clipboard — Cmd+V"), "orange")
        else:
            self._hud.show(t("Последната диктовка е в клипборда — Cmd+V",
                             "The last dictation is on the clipboard — Cmd+V"), "orange")
        time.sleep(_QUIT_NOTE_S)


def main() -> None:
    # first of all: a full disk under the log must not reach the dictation
    logfile.protect_streams()
    if not IS_MAC:
        # W2: the win32 shell owns its whole startup (single-instance guard
        # with a tkinter dialog — no osascript here — plus log redirection
        # for pythonw). The mac path below stays untouched.
        #
        # The top-of-module preamble already armed stdio + excepthook before
        # the heavy imports; this try/except is a second guard so a failure
        # inside win_shell.main() prints a clear marker and full traceback to
        # the log (now a real file) before re-raising. SystemExit passes
        # through untouched (single-instance guard uses sys.exit(0)).
        from .platform_win32 import shell as win_shell

        try:
            win_shell.main()
        except SystemExit:
            raise
        except BaseException:
            traceback.print_exc()
            print("[flow.app] FATAL in win_shell.main() — see traceback above")
            raise
        return

    from . import singleinstance

    if not singleinstance.acquire():
        print("[flow.app] Flow вече върви — втора инстанция не се стартира.")
        # config isn't loaded on this early-exit path; honor the persisted UI
        # language directly so the dialog matches the rest of the app.
        _dlg_cfg = FlowConfig()
        load_settings(_dlg_cfg)
        i18n.set_language(_dlg_cfg.ui_language)
        dlg_text = t("PrivaVox вече върви.", "PrivaVox is already running.")
        try:
            subprocess.Popen(
                ["osascript", "-e",
                 f'display dialog "{dlg_text}" buttons {{"OK"}} '
                 'default button "OK" with title "PrivaVox" with icon caution'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:
            print(f"[flow.app] duplicate-instance dialog failed: {e!r}")
        sys.exit(0)
    logfile.rotate(paths.log_path())
    print(f"[flow.app] Flow v{__version__} menu bar app starting")

    # Logout and `pkill` deliver SIGTERM, which reaches neither the menu's
    # quit item nor atexit — without this our Ollama child would outlive us.
    # Must be armed here: signal handlers only install on the main thread.
    def _on_sigterm(_sig, _frame):
        from . import llm_service

        print("[flow.app] SIGTERM — спирам")
        llm_service.stop()
        os._exit(0)

    signal.signal(signal.SIGTERM, _on_sigterm)

    # macOS 27 traps if the keyboard layout is read off the main thread, and
    # pynput's listener does exactly that on its own thread — taking the whole
    # app down at launch. Read it here, while we still ARE the main thread, and
    # let the listener reuse it. Must precede FlowApp(): its __init__ starts
    # _boot, which builds the push-to-talk listener.
    from .platform_darwin import keylayout_mac

    keylayout_mac.prime()

    FlowApp().run()


if __name__ == "__main__":
    main()
