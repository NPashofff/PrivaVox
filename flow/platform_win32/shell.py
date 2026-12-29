"""PrivaVox Windows shell: pystray system tray + the dictation pipeline UX.

The win32 counterpart of flow/app.py's FlowApp (rumps), launched by
flow.app.main() when sys.platform == "win32":

- system tray icon; live state in the tooltip/left-click HUD (Windows has no
  text in the tray, so the emoji state lives in the tooltip title)
- menu: status line, език на диктовката (auto/bg/en), клавиш за диктовка
  (ctrl_r/alt_r/f13 — live restart of the push-to-talk listener), AI модел
  (динамично от Ollama /api/tags), личен речник, лог, изход; every label is a
  callable, so a change of the UI language shows at once
- settings.json load/save (merge-write: language_mode, ollama_model, hotkey,
  stt_engine, stt_model — the last two are provisioned by
  Install-PrivaVox.ps1 and must survive every save; speaker_rhotacism, the
  opt-in accessibility flag, is loaded here and survives saves via the merge)
- the same boot sequence and dictation worker as the mac shell
- NO permissions flow: Windows has no TCC — SendInput and the keyboard hook
  just work; only the microphone consent prompt appears (on first stream
  open, which the boot preflight triggers deliberately)

IMPORTANT (W-followup): boot, recording, worker, results and quit
deliberately DUPLICATE flow/app.py's semantics (same method names) instead of
refactoring a shared core out of it: that module cannot be imported from here,
it runs as __main__. Change both together; when both shells are live, extract
the common pipeline-driver (docs/windows-port-plan.md, W2 notes).

Runs only on Windows in production, but imports cleanly on macOS (pystray
loads its darwin backend), which is what the mac test suite smoke-checks.
"""

from __future__ import annotations

import json
import math
import os
import queue
import subprocess
import sys
import textwrap
import threading
import time
import traceback

import numpy as np

from .. import __version__, logfile, paths
from ..config import FlowConfig
from ..dictionary import load_configured_dictionary
from ..i18n import t
from ..undelivered import Undelivered
from . import insert_win
from .hud_win import HUD

_STATE_ICON = {
    "warming": "⏳",
    "error": "⚠️",
    "ready": "🎙",
    "degraded": "⚠️",  # ready, but dictations are not cleaned up
    "recording": "🔴",
    "processing": "💭",
}

_COUNTDOWN_S = 10       # the pill counts these last seconds of a recording

# Quitting: a dictation on its way gets this long to be finished…
_QUIT_WAIT_S = 3.0
# …and this long if its speech is not even recognized yet: more than
# config.ollama_timeout_s, which the dictation before it may be waiting out
_QUIT_MAX_S = 40.0
_QUIT_NOTE_S = 1.5      # how long the last message stays before the app is gone

# _on_start holds _rec_lock while Windows opens the microphone, which may hang:
# the menu and quitting wait this long for the lock, not for ever.
_LOCK_WAIT_S = 2.0

_LLM_RETRY_MAX_S = 60.0
# How cleanup.clean_transcript's fallback_reason begins when the model gave no
# answer at all, as opposed to an answer that was rejected.
_LLM_NO_ANSWER = ("URLError", "Connection failed", "Timeout after", "HTTP ")
_OLLAMA_SILENT = ("Ollama не отговаря", "Ollama is not responding")


def _langs():
    # built fresh per call so t() reflects the active UI language (the labels
    # appear both in the menu and in the "Език: …" status HUD)
    return (("auto", t("Автоматично разпознаване", "Auto-detect")),
            ("bg", t("Само български", "Bulgarian only")),
            ("en", t("Само английски", "English only")))


# Curated push-to-talk keys for THIS platform (flow/hotkey.py knows more, but
# the menu offers only combinations that make sense on a Windows keyboard;
# right Alt is AltGr on BG/EU layouts — it types characters, hence the warning)
def _hotkeys():
    return (("ctrl_r", t("Дясна Ctrl", "Right Ctrl")),
            ("alt_r", t("Дясна Alt (внимание: AltGr)", "Right Alt (note: AltGr)")),
            ("f13", t("F13", "F13")))


# the two selectable UI languages, for the "Език на интерфейса" switcher
_UI_LANGS = (("bg", "Български"), ("en", "English"))


# how the key reads inside "задръж … и говори" status texts
def _hotkey_hints():
    return {"ctrl_r": t("десния Ctrl", "right Ctrl"),
            "alt_r": t("десния Alt", "right Alt"),
            "f13": t("F13", "F13")}


# Back-compat module constants: some tests iterate _HOTKEYS / read _HOTKEY_HINTS
# directly (headless, before set_language). They resolve to the default-BG
# labels/hints, matching the pre-i18n literals byte-for-byte.
_HOTKEYS = _hotkeys()
_HOTKEY_HINTS = _hotkey_hints()

_STT_ENGINES = ("auto", "mlx", "faster-whisper",
                "faster-whisper-cuda", "faster-whisper-cpu")

# mac sound name → winsound.MessageBeep type, so the duplicated worker code
# below stays line-comparable with flow/app.py (_play("Pop") etc.).
_SOUNDS = {
    "Tink": 0x00000040,   # MB_ICONASTERISK — record start
    "Pop": 0x00000000,    # MB_OK           — inserted
    "Glass": 0x00000040,  # MB_ICONASTERISK — ready
    "Ping": 0x00000030,   # MB_ICONEXCLAMATION — stopped at the time limit
    "Basso": 0x00000010,  # MB_ICONHAND     — error
}


def _play(sound: str) -> None:
    try:
        import winsound

        winsound.MessageBeep(_SOUNDS.get(sound, 0x00000000))
    except Exception:
        pass  # sounds are garnish — never let them break a dictation


def _norm_model(name: str) -> str:
    # Ollama resolves bare names to ":latest" — compare normalized
    return name if ":" in name else f"{name}:latest"


def _short(text: str, limit: int) -> str:
    """`text` cut between two words."""
    return textwrap.shorten(text, limit, placeholder="…")


def _setup_logging() -> None:
    """Redirect stdout/stderr to %LOCALAPPDATA%\\PrivaVox\\PrivaVox.log when run
    under pythonw.exe (the Install-PrivaVox.ps1 contract: the APP creates the
    log). Detected empirically on a real Windows box: under pythonw sys.stdout
    /sys.stderr are NOT None — they are valid-looking TextIOWrappers whose
    writes silently vanish (fstat passes, print() succeeds), so an
    `is not None` guard never redirects and the log is never written. The
    reliable signal is the interpreter's own name."""
    headless = os.path.basename(sys.executable).lower() == "pythonw.exe"
    if not headless and sys.stdout is not None and sys.stderr is not None:
        return  # console run (dev): keep printing there
    os.makedirs(paths.runtime_dir(), exist_ok=True)
    log = open(paths.log_path(), "a", buffering=1, encoding="utf-8", errors="replace")
    if headless or sys.stdout is None:
        sys.stdout = log
    if headless or sys.stderr is None:
        sys.stderr = log


# ---- settings (module-level so the mac suite can test them headlessly) ------

def _settings_path() -> str:
    """Absolute settings.json in the runtime dir — never CWD-relative. The app
    is started via `-m flow.app` with a WorkingDirectory set by the shortcut,
    but resolving settings against the runtime dir removes the dependency
    entirely (a wrong CWD otherwise silently loses the user's language/model
    picks)."""
    return os.path.join(paths.runtime_dir(), "settings.json")


def load_settings(config: FlowConfig, path: str = "settings.json") -> None:
    """Tolerant settings.json → config merge (unknown/invalid keys ignored).

    stt_engine / stt_model are the Install-PrivaVox.ps1 provisioning keys;
    language_mode / ollama_model are the user's own picks from the menu;
    speaker_rhotacism is the opt-in accessibility flag (bool, default off).
    """
    try:
        s = _read_settings(path)
    except FileNotFoundError:
        return
    except Exception as e:
        print(f"[flow.app] settings.json unreadable: {e!r}")
        return
    if s.get("language_mode") in ("auto", "en", "bg"):
        config.language_mode = s["language_mode"]
    if s.get("ui_language") in ("bg", "en"):
        config.ui_language = s["ui_language"]
    if isinstance(s.get("ollama_model"), str) and s["ollama_model"]:
        config.ollama_model = s["ollama_model"]
    if s.get("stt_engine") in _STT_ENGINES:
        config.stt_engine = s["stt_engine"]
    elif "stt_engine" in s:
        print(f"[flow.app] settings.json: unknown stt_engine {s['stt_engine']!r} ignored")
    if isinstance(s.get("stt_model"), str) and s["stt_model"]:
        config.stt_model = s["stt_model"]
    if isinstance(s.get("speaker_rhotacism"), bool):
        config.speaker_rhotacism = s["speaker_rhotacism"]
    if isinstance(s.get("manage_ollama"), bool):
        config.manage_ollama = s["manage_ollama"]
    if isinstance(s.get("log_dictations"), bool):
        config.log_dictations = s["log_dictations"]
    if "hotkey" in s:
        from ..hotkey import VALID_HOTKEYS

        if isinstance(s["hotkey"], str) and s["hotkey"] in VALID_HOTKEYS:
            config.hotkey = s["hotkey"]
        else:
            print(f"[flow.app] settings.json: unknown hotkey {s['hotkey']!r} ignored")


def _read_settings(path: str) -> dict:
    with open(path, encoding="utf-8-sig") as f:  # Notepad may add a BOM
        s = json.load(f)
    if not isinstance(s, dict):
        raise ValueError("not a JSON object")
    return s


def save_settings(config: FlowConfig, path: str = "settings.json") -> None:
    """Merge-write: existing keys survive (the installer owns stt_* and may
    add more later); we refresh the contract keys from config.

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
                  "hotkey": config.hotkey,
                  "stt_engine": config.stt_engine,
                  "stt_model": config.stt_model,
                  "manage_ollama": config.manage_ollama,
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


def _load_tray_image():
    """Tray icon, best first: the full-color app icon (assets/app-icon.png —
    the black menu-bar template glyph is invisible on a dark taskbar), then
    the glyph, then a drawn brand-color placeholder — never icon-less."""
    from PIL import Image, ImageDraw

    # Absolute paths, not CWD-relative: the app may be launched with a
    # different working directory than the runtime dir.
    rt = paths.runtime_dir()
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for candidate in (os.path.join(rt, "app-icon.png"),               # installer copy
                      os.path.join(repo, "assets", "app-icon.png"),   # repo dev run
                      os.path.join(rt, "menubar-icon.png"),           # older runtime dirs
                      os.path.join(repo, "assets", "menubar-icon.png")):
        if os.path.exists(candidate):
            try:
                print(f"[flow.app] tray icon: {candidate}")
                return Image.open(candidate)
            except Exception as e:
                print(f"[flow.app] tray icon {candidate!r} unreadable: {e!r}")
    print("[flow.app] tray icon: falling back to drawn placeholder")
    # solid brand colors (visible on dark AND light taskbars): purple
    # squircle + a minimal teal waveform
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((2, 2, 61, 61), radius=14, fill=(60, 52, 137, 255))
    for x0, y0, x1, y1 in ((16, 24, 23, 39), (28, 15, 35, 48), (40, 24, 47, 39)):
        d.rounded_rectangle((x0, y0, x1, y1), radius=3, fill=(93, 202, 165, 255))
    return img


def _label(bg: str, en: str):
    """Menu text for pystray that follows the UI language."""
    return lambda _item: t(bg, en)


class PrivaVoxApp:
    _status_text = ""
    # why dictations go in uncleaned (bg, en), None = cleanup works
    _llm_down: tuple[str, str] | None = None

    def __init__(self, config: FlowConfig | None = None) -> None:
        import pystray

        from .. import insert

        self.config = config or FlowConfig()
        load_settings(self.config, _settings_path())
        from .. import i18n
        i18n.set_language(self.config.ui_language)
        logfile.set_with_text(self.config.log_dictations)
        self._state = "warming"
        self._status_text = t("Зареждане на моделите…", "Loading models…")
        self._models: list[str] = []

        self._hud = HUD()
        # the previous dictation, where and when (time.monotonic) it went in
        self._last_inserted = ""
        self._last_target = None
        self._last_time = 0.0
        # recorder + focus-probe state; _rec_lock serializes hotkey callbacks
        # (dispatcher thread) against the parallel focus probe, the time limit
        # and the results of earlier dictations
        self._recorder = None
        self._rec_lock = threading.Lock()
        self._recording_active = False
        self._rec_gen = 0                # which recording a probe belongs to
        self._focus_verdict: tuple[str, str] = ("unknown", "not-probed")
        self._seconds_left: int | None = None  # countdown in the pill
        self._deferred: list[tuple] = []       # results to tell, see _report
        self._note_until = 0.0                 # the result on screen has until then
        self._unfinished = 0             # dictations still on their way in
        self._unfinished_lock = threading.Lock()
        # recognized text of the dictation in progress until it is inserted;
        # on quit _drain() takes it, together with the texts finished
        # meanwhile (_rescued). All under _unfinished_lock.
        self._unsaved = ""
        self._rescued: list[str] = []
        # texts that could not be inserted wait on the clipboard, all of them
        self._undelivered = Undelivered(lambda text: insert.set_clipboard(text),
                                        insert_win.clipboard_is_ours)
        self._undelivered.on_result = self._on_kept
        self._clipboard_refused = False  # one of them is still not there
        self._quitting = False
        self._llm_wake = threading.Event()
        self._llm_lock = threading.Lock()  # two threads must not start two servers
        self._worker_thread: threading.Thread | None = None
        # live push-to-talk listener + its callbacks (set once by _boot), so
        # the hotkey picker can stop/recreate the listener without a restart
        self._ptt = None
        self._ptt_callbacks: tuple | None = None
        # job = the arguments of _handle_job; None = quit
        self._jobs: queue.Queue[tuple | None] = queue.Queue()

        self._icon = pystray.Icon(
            "PrivaVox",
            icon=_load_tray_image(),
            title=t("PrivaVox — зареждане…", "PrivaVox — loading…"),
            menu=self._build_menu(pystray),
        )

    # ---- menu ---------------------------------------------------------------

    def _build_menu(self, pystray):
        # pystray validates an action's arity via co_argcount, which COUNTS
        # positional params that have defaults — so `lambda icon, item, k=key:`
        # reads as 3 args and pystray raises ValueError. Making the captured
        # value keyword-ONLY (after `*`) keeps it out of co_argcount (it lands
        # in co_kwonlyargcount) while still binding the loop variable.
        #
        # Every text is a callable: the menu is described once, and
        # update_menu() asks for the texts again.
        lang_items = [
            pystray.MenuItem(
                lambda item, k=key: dict(_langs())[k],
                lambda icon, item, *, k=key: self.set_language_mode(k),
                checked=lambda item, k=key: self.config.language_mode == k,
                radio=True,
            )
            for key, _ in _langs()
        ]
        hotkey_items = [
            pystray.MenuItem(
                lambda item, k=key: dict(_hotkeys())[k],
                lambda icon, item, *, k=key: self.set_hotkey(k),
                checked=lambda item, k=key: self._hotkey_name() == k,
                radio=True,
            )
            for key, _ in _hotkeys()
        ]
        ui_lang_items = [
            pystray.MenuItem(
                label,
                lambda icon, item, *, k=key: self.set_ui_language(k),
                checked=lambda item, k=key: self.config.ui_language == k,
                radio=True,
            )
            for key, label in _UI_LANGS
        ]
        return pystray.Menu(
            pystray.MenuItem(lambda item: self._status_text, None, enabled=False),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(_label("Език на диктовката", "Dictation language"),
                             pystray.Menu(*lang_items)),
            pystray.MenuItem(_label("Език на интерфейса / UI language", "UI language / Език на интерфейса"),
                             pystray.Menu(*ui_lang_items)),
            pystray.MenuItem(_label("Клавиш за диктовка", "Dictation key"),
                             pystray.Menu(*hotkey_items)),
            pystray.MenuItem(_label("AI модел", "AI model"), pystray.Menu(self._model_items)),
            pystray.MenuItem(_label("Спирай Ollama с PrivaVox", "Stop Ollama with PrivaVox"),
                             self._toggle_manage_ollama,
                             checked=lambda item: self.config.manage_ollama),
            pystray.MenuItem(_label("Отвори личния речник", "Open personal dictionary"),
                             self._open_dictionary),
            pystray.MenuItem(_label("Покажи лога", "Show log"), self._open_log),
            pystray.MenuItem(_label("Записвай текста в лога", "Write dictated text to the log"),
                             self._toggle_log_dictations,
                             checked=lambda item: self.config.log_dictations),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(_label("Спри PrivaVox", "Quit PrivaVox"), self._graceful_quit),
            # hidden default item: LEFT tray click flashes the status HUD —
            # the win32 stand-in for the mac Dock-icon click
            pystray.MenuItem(_label("Статус", "Status"), self._show_status_hud,
                             default=True, visible=False),
        )

    def _model_items(self):
        import pystray

        if not self._models:
            yield pystray.MenuItem(
                t("(списъкът идва от Ollama…)", "(list comes from Ollama…)"),
                None, enabled=False)
            return
        for name in self._models:
            yield pystray.MenuItem(
                name,
                lambda icon, item, *, n=name: self.set_ollama_model(n),
                checked=lambda item, n=name: _norm_model(self.config.ollama_model) == _norm_model(n),
                radio=True,
            )

    def _update_menu(self) -> None:
        # win32 pystray builds the HMENU once — dynamic text/checkmarks only
        # refresh via update_menu(); safe to call before run() too.
        try:
            self._icon.update_menu()
        except Exception as e:
            print(f"[flow.app] tray menu update failed: {e!r}")

    def _show_status_hud(self, _icon=None, _item=None) -> None:
        self._hud.show(self._status_text, hide_after=2.0)

    # ---- model / language switching (mirrors flow/app.py) --------------------

    def _toggle_manage_ollama(self, _icon=None, _item=None) -> None:
        self.set_manage_ollama(not self.config.manage_ollama)

    def set_manage_ollama(self, enabled: bool) -> None:
        """Toggle whether quitting PrivaVox also stops Ollama (mirrors
        flow/app.py set_manage_ollama).

        Turning it ON mid-session cannot retroactively adopt an Ollama we did
        not start, so it takes effect from the next launch; turning it OFF
        disowns the serve child we do have, leaving it running after quit.
        """
        from .. import llm_service

        self.config.manage_ollama = enabled
        self._update_menu()
        save_settings(self.config, _settings_path())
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

    def _toggle_log_dictations(self, _icon=None, _item=None) -> None:
        self.set_log_dictations(not self.config.log_dictations)

    def set_log_dictations(self, enabled: bool) -> None:
        self.config.log_dictations = enabled
        logfile.set_with_text(enabled)
        self._update_menu()
        save_settings(self.config, _settings_path())
        print(f"[flow.app] log_dictations -> {enabled}")
        self._hud.show(
            t("Логът вече пази и текста на диктовките", "The log now keeps the dictated text too")
            if enabled else
            t("Текстът на диктовките не влиза в лога", "Dictated text stays out of the log"),
            hide_after=2.0)

    def set_ollama_model(self, name: str) -> None:
        self.config.ollama_model = name
        self._update_menu()
        save_settings(self.config, _settings_path())
        print(f"[flow.app] ollama model -> {name}")
        self._hud.show(t(f"Модел: {name} — зареждане…", f"Model: {name} — loading…"),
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
                    self._report(None, t(f"Моделът не тръгна: {reason}",
                                         f"Model failed to start: {reason}"),
                                 "red", hide_after=3.0, keep=True, own_jobs=0)
                return
            print(f"[flow.app] model {name} warmed in {secs:.1f}s")
            if self.config.ollama_model != name:
                return
            self._llm_back()
            # before the end of the boot it is not "ready"
            text = t(f"Готово — модел {name}", f"Ready — model {name}")
            self._report(text if self._state == "ready" else None,
                         t(f"Модел готов ({secs:.1f} s)", f"Model ready ({secs:.1f} s)"),
                         "green", hide_after=1.5, own_jobs=0)

        threading.Thread(target=warm, daemon=True).start()

    def _load_llm(self) -> float:
        """Start Ollama if needed and load the chosen model. Raises on failure."""
        from .. import cleanup, llm_service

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
            return (f"моделът {model} липсва — избери друг или пусни Install-PrivaVox.bat",
                    f"model {model} is missing — pick another or run Install-PrivaVox.bat")
        return (_short(f"{model} не тръгна ({error})", 80),
                _short(f"{model} didn't start ({error})", 80))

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
            from .. import llm_service, local_http

            tags = local_http.get_json(f"{llm_service.base_url(self.config)}/api/tags", timeout=5)
            return sorted(m["name"] for m in tags.get("models") or [])
        except Exception as e:
            print(f"[flow.app] can't list Ollama models: {e!r}")
            return None

    def _fill_model_menu(self) -> list[str] | None:
        """Offer the models Ollama has; returns them, None = it is silent."""
        models = self._list_ollama_models()
        if models:
            self._models = models
            self._update_menu()
        return models

    def set_language_mode(self, key: str) -> None:
        label = dict(_langs())[key]
        self.config.language_mode = key
        self._update_menu()
        save_settings(self.config, _settings_path())
        print(f"[flow.app] language mode -> {key}")
        self._hud.show(t(f"Език: {label}", f"Language: {label}"), hide_after=1.2)

    # ---- UI-language switcher (new; mirrors set_language_mode) ----------------

    def set_ui_language(self, key: str) -> None:
        """Menu pick: switch the interface language, persist it, and refresh
        the menu + status so every t(...) label reflects the new language."""
        from .. import i18n

        self.config.ui_language = key
        i18n.set_language(key)
        save_settings(self.config, _settings_path())
        print(f"[flow.app] ui language -> {key}")
        self._refresh_status_text()
        self._update_menu()  # asks every label again
        self._hud.show(t(f"Език на интерфейса: {dict(_UI_LANGS)[key]}",
                         f"UI language: {dict(_UI_LANGS)[key]}"), hide_after=1.2)

    # ---- hotkey picker (mirrors flow/app.py set_hotkey) -----------------------

    def _hotkey_name(self) -> str:
        """config.hotkey with "auto" resolved to the platform default."""
        from .. import hotkey as hotkey_mod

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
        locked = self._rec_lock.acquire(timeout=_LOCK_WAIT_S)
        try:
            if not locked or self._recording_active:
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
            if locked:
                self._rec_lock.release()
        self._refresh_status_text()  # it names the key to hold
        self._update_menu()
        save_settings(self.config, _settings_path())
        print(f"[flow.app] hotkey -> {key}")
        if old is not None:
            self._start_ptt()  # same callbacks, fresh listener + thread
        # before _boot reaches the listener there is nothing to restart: the
        # first PushToTalk is built from config.hotkey, which is already set
        self._hud.show(t(f"Клавиш: {label}", f"Key: {label}"), hide_after=1.5)

    def _start_ptt(self) -> None:
        from .. import hotkey as hotkey_mod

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

    # ---- UI plumbing ----------------------------------------------------------

    def _set(self, state: str, text: str) -> None:
        self._state = state
        self._status_text = text
        print(f"[flow.app] {state}: {text}", flush=True)
        look = "degraded" if state == "ready" and self._llm_down is not None else state
        # tray tooltip carries the live state (127-char Win32 limit)
        try:
            self._icon.title = f"{_STATE_ICON.get(look, '🎙')} PrivaVox — {text}"[:120]
        except Exception:
            pass  # icon not created yet / shutting down
        self._update_menu()

    def _ready_text(self) -> str:
        if self._llm_down is not None:
            bg, en = self._llm_down
            return t(f"Готово, но без чистене: {bg}", f"Ready, but without cleanup: {en}")
        return t(f"Готово — задръж {self._hotkey_hint()} и говори",
                 f"Ready — hold {self._hotkey_hint()} and speak")

    def _refresh_status_text(self) -> None:
        """Re-render the idle status line after the UI language, the dictation
        key or the AI model's health changed. Transient states (recording/
        processing) are left to their next natural update."""
        if not self._rec_lock.acquire(timeout=_LOCK_WAIT_S):
            return  # a recording is starting: that is the next natural update
        try:
            if self._state != "ready" or self._recording_active:
                return
            text = self._ready_text()
            if text != self._status_text:
                self._set("ready", text)
        finally:
            self._rec_lock.release()

    def _report(self, text: str | None, pill: str | None, color: str = "white",
                hide_after: float = 2.5, keep: bool = False, own_jobs: int = 1) -> None:
        """How a background job ended: status line (None = leave it as it is)
        and pill (None = hide it).

        While a newer dictation is recorded or processed both belong to it: the
        message is dropped or, with keep=True, told once that one is over.
        own_jobs: how many of the unfinished dictations are the caller's.
        """
        # not free: a microphone is being opened, so a newer dictation begins
        locked = self._rec_lock.acquire(timeout=_LOCK_WAIT_S)
        try:
            busy = not locked or self._recording_active or self._unfinished > own_jobs
            if busy:
                print(f"[flow.app] not shown over a newer dictation: {text or pill}")
                if keep and own_jobs:  # by then the user has the newer one in mind
                    earlier = t("По-ранна диктовка: ", "Earlier dictation: ")
                    text, pill = earlier + text, earlier + pill
            if keep:
                self._deferred.append((text, pill, color, hide_after))
            elif not busy:
                self._show_report(text, pill, color, hide_after)
        finally:
            if locked:
                self._rec_lock.release()
        if keep and locked:
            self._tell_deferred(own_jobs)

    def _show_report(self, text, pill, color, hide_after) -> None:
        if text is not None:
            self._set("ready", text)
        if pill is None:
            self._note_until = 0.0
            self._hud.hide()
        else:
            self._note_until = time.monotonic() + hide_after
            self._hud.show(pill, color, hide_after=hide_after)

    def _tell_deferred(self, own_jobs: int = 0) -> None:
        """The messages that _report() has kept, one after the other. Called
        wherever a dictation ends (the mac shell asks from its UI timer instead)
        and when the result on screen has had its time."""
        if not self._rec_lock.acquire(timeout=_LOCK_WAIT_S):
            return  # a recording is starting; its end will tell
        try:
            if not self._deferred or self._recording_active or self._unfinished > own_jobs:
                return
            wait = self._note_until - time.monotonic()
            if wait <= 0:
                self._show_report(*self._deferred.pop(0))
                wait = max(0.0, self._note_until - time.monotonic())
            if self._deferred:
                # not once quitting: _let_notes_be_read() tells them then
                timer = threading.Timer(wait, lambda: self._quitting or self._tell_deferred())
                timer.daemon = True
                timer.start()
        finally:
            self._rec_lock.release()

    def _show_recording(self) -> None:
        """The pill of the recording in progress, with the countdown to the
        time limit."""
        doubtful, left = self._focus_verdict[0] == "soft-no-text", self._seconds_left
        text = t("● Записва…", "● Recording…")
        if left is not None:
            text += t(f" още {left} s", f" {left} s left")
        if doubtful:
            text += t(" ⚠ вероятно няма текстово поле", " ⚠ probably no text field")
        self._hud.show(text, "orange" if doubtful or left is not None else "red")

    def _open_dictionary(self, _icon=None, _item=None) -> None:
        self._open_path(os.path.abspath(self.config.dictionary_path))

    def _open_log(self, _icon=None, _item=None) -> None:
        self._open_path(paths.log_path())

    @staticmethod
    def _open_path(path: str) -> None:
        try:
            os.startfile(path)  # Windows: default handler (Notepad for .txt)
        except AttributeError:  # mac dev run of the win32 shell
            subprocess.Popen(["open", "-t", path])
        except Exception as e:
            print(f"[flow.app] can't open {path!r}: {e!r}")

    # ---- startup (flow/app.py minus the TCC permissions) ----------------------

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

    def _start_up(self) -> None:
        from .. import audio as audio_mod
        from .. import stt

        self._set("warming", t("Затопляне на Whisper…", "Warming up Whisper…"))
        try:
            stt.warm_up(self.config)
        except Exception as e:
            self._set("error", t(f"Whisper не тръгна: {e!r}", f"Whisper failed to start: {e!r}")[:80])
            return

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

        # Microphone: opening a short input stream triggers the Windows mic
        # consent prompt now instead of mid-first-dictation. Run with a
        # timeout — a hung device open must not brick the boot.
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

        self._worker_thread = threading.Thread(target=self._worker, daemon=True)
        self._worker_thread.start()

        self._set("ready", self._ready_text())
        if self._llm_down is not None:
            self._hud.show("⚠ " + self._ready_text(), "orange", hide_after=5.0)
        else:
            self._hud.show(t(f"PrivaVox е готов — задръж {self._hotkey_hint()} и говори",
                             f"PrivaVox is ready — hold {self._hotkey_hint()} and speak"),
                           hide_after=3.0)
        _play("Glass")

        insert_win.watch_keys()
        # callbacks live on self so the hotkey picker can rebuild the listener
        self._ptt_callbacks = (self._on_start, self._on_stop, self._on_cancel)
        self._start_ptt()

    # ---- recording: hotkey callbacks (dispatcher thread) and their helpers -----

    def _probe_focus(self, gen: int) -> None:
        # Runs in parallel with an already-recording mic. On Windows v1
        # flow/focus.py always answers ("unknown", …) — the verdict is a
        # no-op passenger, kept so the insert-time semantics (clipboard
        # safety net) stay identical to the mac shell.
        from .. import focus

        verdict, detail = focus.focused_text_target()
        with self._rec_lock:
            if gen != self._rec_gen or not self._recording_active:
                return  # that recording is already gone — verdict is moot
            self._focus_verdict = (verdict, detail)
            if verdict == "no-text":
                # unreachable off-mac in v1 (probe never says no-text)
                self._recording_active = False
                self._recorder.cancel()
                print(f"[flow.app] recording cancelled: no text field ({detail})")
                _play("Basso")
                self._set("ready", t("Няма избрано текстово поле — кликни в поле",
                                     "No text field selected — click into a field"))
                self._hud.show(t("⚠ Няма избрано текстово поле — кликни в поле и опитай пак",
                                 "⚠ No text field selected — click into a field and try again"),
                               "orange", hide_after=2.5)
            elif verdict == "soft-no-text":
                print(f"[flow.app] doubtful text target ({detail}) — recording continues")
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
        # Mic FIRST — recording begins the instant the key goes down;
        # the probe runs in parallel and cancels retroactively (mac note).
        with self._rec_lock:
            if self._quitting:
                return
            failed = False
            try:
                self._recorder.start()
            except Exception as e:
                failed = True
                self._recording_active = False
                self._set("error", t("Микрофонът отказа — виж Settings → Privacy → Microphone",
                                     "Microphone refused — see Settings → Privacy → Microphone"))
                self._hud.show(t("Микрофонът отказа достъп", "Microphone denied access"),
                               "red", hide_after=2.5)
                self._note_until = time.monotonic() + 2.5
                print(f"[flow.app] mic error: {e!r}")
            else:
                self._recording_active = True
                self._note_until = 0.0  # the new pill covers it
                self._rec_gen += 1
                gen = self._rec_gen
                self._focus_verdict = ("unknown", "probe-pending")
                self._seconds_left = None
                self._set("recording", t("Записва… (Esc отказва)", "Recording… (Esc cancels)"))
                self._show_recording()
        if failed:
            self._tell_deferred()  # results that gave way to this recording
            return
        _play("Tink")
        if self._llm_down is not None:
            self._llm_wake.set()  # needed soon: try again now
        threading.Thread(target=self._probe_focus, args=(gen,), daemon=True).start()
        threading.Thread(target=self._watch_limit, args=(gen,), daemon=True).start()

    def _on_stop(self, held_s: float, gen: int | None = None) -> None:
        """The key was released, or the time limit of recording `gen` is up."""
        from .. import insert

        with self._rec_lock:
            if not self._recording_active or gen not in (None, self._rec_gen):
                return
            try:
                audio = self._recorder.stop()
            finally:  # not before: quitting must know what a hung stop() holds
                self._recording_active = False
            # snapshot the parallel probe's verdict: the worker must NOT
            # re-probe at insert time (no second round-trip on the hot
            # path); a probe still pending simply means "unknown"
            verdict = self._focus_verdict
            too_short = held_s < self.config.min_recording_s
            if too_short:
                self._set("ready", self._ready_text())
                self._hud.hide()
            else:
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
                with self._unfinished_lock:
                    self._unfinished += 1
                self._jobs.put((audio, verdict, target))
        if too_short:
            self._tell_deferred()

    def _on_cancel(self) -> None:
        with self._rec_lock:
            if not self._recording_active:
                return
            self._recording_active = False
            self._recorder.cancel()
            self._set("ready", t("Отказано — готово за нова диктовка",
                                 "Cancelled — ready for a new dictation"))
            self._hud.show(t("✕ Отказано", "✕ Cancelled"), hide_after=1.0)
        self._tell_deferred()

    # ---- dictation worker (flow/app.py without live text; Ctrl+V wording) -----

    def _worker(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return  # graceful quit: _drain() waits for this
            try:
                self._handle_job(*job)
            except Exception as e:  # one bad job must not end all dictation
                print(f"[flow.app] pipeline error: {e!r}")
                _play("Basso")
                self._report(t("Грешка при обработка — виж лога", "Processing error — see the log"),
                             t("Грешка — виж лога", "Error — see the log"), "red", keep=True)
            finally:
                with self._unfinished_lock:
                    self._unfinished -= 1
                    self._unsaved = ""
            self._tell_deferred()

    def _handle_job(self, audio, probe, target=None) -> None:
        """One recording, in the order they were made.

        audio     what was said
        probe     focus verdict snapshotted at the end of the recording
        target    insert.front_target() at the end of the recording
        """
        from .. import stt
        from ..__main__ import run_pipeline

        llm_down = self._llm_down
        # on quit the rest are not cleaned: a stuck model would use up the time
        clean = llm_down is None and not self._quitting

        def transcribe(samples: np.ndarray) -> stt.SttResult:
            heard = stt.transcribe(samples, config=self.config, accurate=True)
            if not stt.is_hallucination(heard["text"]):
                with self._unfinished_lock:
                    self._unsaved = heard["text"]
            return heard

        result = run_pipeline(audio, self.config, clean=clean, transcribe=transcribe)
        with self._unfinished_lock:
            quitting = self._quitting  # read once: the text goes one way or the other
            if quitting and result.status == "ok":
                # "Спри PrivaVox" took the focus off the field: Ctrl+V would
                # go nowhere, so _drain() puts this on the clipboard too
                self._rescued.append(result.cleaned_text)
            self._unsaved = ""
        if quitting:
            return
        if llm_down is not None:
            result.used_fallback, result.fallback_reason = True, t(*llm_down)
        elif (result.fallback_reason or "").startswith(_LLM_NO_ANSWER):
            print(f"[flow.app] the AI model gave no answer: {result.fallback_reason}")
            result.fallback_reason = t(*_OLLAMA_SILENT)
            self._llm_lost()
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
            self._insert(result, probe, target)

    def _keep(self, text: str) -> bool:
        """Leave `text` on the clipboard for the user to paste, together with
        earlier ones. False: it refuses now, _on_kept() will tell."""
        kept = self._undelivered.keep(text)
        self._clipboard_refused = not kept
        return kept

    def _on_kept(self, kept: bool) -> None:
        """The clipboard took the text it had refused, or never did."""
        self._clipboard_refused = False
        if kept:
            self._report(t("Клипбордът прие текста — натисни Ctrl+V",
                           "The clipboard took the text — press Ctrl+V"),
                         t("Клипбордът прие текста — натисни Ctrl+V",
                           "The clipboard took the text — press Ctrl+V"),
                         "orange", hide_after=3.0, keep=True, own_jobs=0)
        else:
            self._report(t("Клипбордът не отговори — диктувай пак",
                           "Clipboard didn't respond — dictate again"),
                         t("⚠ Клипбордът не отговори, текстът се загуби — диктувай пак",
                           "⚠ Clipboard didn't respond, the text is lost — dictate again"),
                         "red", hide_after=4.0, keep=True, own_jobs=0)

    def _insert(self, result, probe, target) -> None:
        from .. import insert

        # The focus verdict must never block an insert. It was probed DURING
        # recording and travels with the job (on Windows v1 it is "unknown").
        verdict, field_detail = probe
        started = time.monotonic()
        text = result.cleaned_text
        if not insert_win.user_acted_since(self._last_time):
            # nobody has moved the caret: still right behind the last dictation
            text = insert.lead_in(self._last_inserted, self._last_target, self._last_time) + text
        if target is not None and insert.front_target() is None:
            # No window takes keys now, or it is ours (the tray menu is open):
            # Ctrl+V would go nowhere and the old clipboard would come back.
            status = "other-app"
        else:
            status = insert.paste_text(text, self.config, target=target)
        total = result.timings.get("total_s", 0)
        print(f"[flow.app] insert: {status} | field: {field_detail} | total {total:.2f}s")
        doubtful = verdict in ("no-text", "soft-no-text")
        if status == "pasted" and not doubtful:
            # what the next dictation may have to continue
            self._last_inserted, self._last_target = text, target
            self._last_time = started
            self._report_inserted(result, total)
            return
        # nothing (certain) was pasted: no success sound, nothing to continue
        self._last_inserted, self._last_target = "", None
        if not self._keep(result.cleaned_text):
            self._report(t("Клипбордът не отговори — опитвам пак", "Clipboard didn't respond — trying again"),
                         t("⚠ Клипбордът не отговори — пазя текста и опитвам пак",
                           "⚠ Clipboard didn't respond — keeping the text and trying again"),
                         "orange", hide_after=3.0, keep=True)
        elif status == "other-app":
            self._report(t("Прозорецът се смени — текстът е в клипборда (Ctrl+V)",
                           "The window changed — text is on the clipboard (Ctrl+V)"),
                         t("⚠ Прозорецът се смени — текстът е в клипборда, Ctrl+V",
                           "⚠ The window changed — text is on the clipboard, Ctrl+V"),
                         "orange", hide_after=3.0, keep=True)
        elif status != "pasted":
            self._report(t("Вмъкването не мина — текстът е в клипборда (Ctrl+V)",
                           "Insert failed — text is on the clipboard (Ctrl+V)"),
                         t("⚠ Вмъкването не мина — текстът е в клипборда, Ctrl+V",
                           "⚠ Insert failed — text is on the clipboard, Ctrl+V"),
                         "orange", hide_after=3.0, keep=True)
        else:
            # doubtful paste target: the text is on the clipboard too, as a
            # safety net. It was pasted, so the next one is not added to it.
            self._undelivered.clear()
            self._report(t("Няма поле? Текстът е и в клипборда (Ctrl+V)",
                           "No field? The text is also on the clipboard (Ctrl+V)"),
                         t("⚠ Няма поле? Текстът е и в клипборда — Ctrl+V",
                           "⚠ No field? The text is also on the clipboard — Ctrl+V"),
                         "orange", hide_after=3.0, keep=True)

    def _report_inserted(self, result, total: float) -> None:
        _play("Pop")
        if result.used_fallback:
            # the pill has room for "моделът липсва", not for its name and the
            # advice after the dash: those stay in the status line
            full = result.fallback_reason or ""
            reason = full.split(" — ")[0]
            reason = _short(reason.replace(f"{self.config.ollama_model} ", ""), 60)
            self._report(t(f"Вмъкнато без чистене: {full}", f"Inserted without cleanup: {full}"),
                         t(f"Вмъкнато без чистене ({reason})",
                           f"Inserted without cleanup ({reason})"), "orange")
        else:
            self._report(t(f"Вмъкнато ({total:.1f} s) — готово", f"Inserted ({total:.1f} s) — done"),
                         t("✓ Вмъкнато", "✓ Inserted"), "green", hide_after=1.2)

    # ---- quit ------------------------------------------------------------------

    def _graceful_quit(self, _icon=None, _item=None) -> None:
        """Single quit path (menu item). A dictation on its way is not lost, it
        goes to the clipboard. That is waited for on a thread of its own, so
        the tray stays alive meanwhile."""
        if self._quitting:
            return
        with self._unfinished_lock:  # not in the middle of _handle_job's decision
            self._quitting = True
        print("[flow.app] quit requested — finishing the dictation queue")
        threading.Thread(target=self._drain_and_quit, daemon=True).start()

    def _drain_and_quit(self) -> None:
        from .. import llm_service

        try:
            # No-op unless recording. On its own thread, because a hung
            # microphone would keep it for ever.
            recording = self._recording_active
            stop = threading.Thread(target=self._on_stop, args=(self.config.min_recording_s,),
                                    daemon=True)
            stop.start()
            stop.join(_LOCK_WAIT_S)
            self._jobs.put(None)  # worker finishes queued jobs, then exits
            self._drain(lost_recording=recording and stop.is_alive())
            # After the drain: the last dictation still needs its cleanup call.
            llm_service.stop()
        except Exception as e:
            print(f"[flow.app] quit: {e!r}")
        finally:
            self._hud.close()
            self._icon.stop()

    def _drain(self, lost_recording: bool = False) -> None:
        """Wait for the worker: _QUIT_WAIT_S, then only for speech that is not
        recognized yet. What is recognized by then goes to the clipboard."""
        worker, started, told = self._worker_thread, time.monotonic(), False
        while True:
            if worker is not None:
                worker.join(0.1)
            waited = time.monotonic() - started
            # before the texts: a worker that ends in between has left one more
            alive = worker is not None and worker.is_alive()
            with self._unfinished_lock:
                texts = self._rescued + ([self._unsaved] if self._unsaved else [])
                unheard = self._unfinished - bool(self._unsaved)
            if not alive or waited >= _QUIT_MAX_S:
                break
            if waited >= _QUIT_WAIT_S:
                if unheard <= 0:
                    break
                if not told:
                    told = True
                    self._hud.show(t("Довършвам последната диктовка и спирам…",
                                     "Finishing the last dictation, then quitting…"))
        unheard += lost_recording
        refused = self._clipboard_refused  # an earlier text that is still held
        if not texts and unheard <= 0 and not refused:
            self._let_notes_be_read()
            return
        # the clipboard first, then what went wrong, then the last word
        copied = self._keep("\n".join(texts))
        for _ in range(2):  # no background retry after this
            copied = copied or self._keep("")
        self._let_notes_be_read()
        # that took a while: the clipboard may be free, or have the text, by now
        copied = (copied or self._keep("")) and (bool(texts) or refused)
        print(f"[flow.app] quit: {len(texts)} dictation(s) {'on' if copied else 'NOT on'} "
              f"the clipboard, not recognized: {unheard}")
        if not copied:
            self._hud.show(t("Последната диктовка не се запази",
                             "The last dictation was not saved"), "red")
        elif unheard > 0:
            self._hud.show(t("Не всичко се запази — останалото е в клипборда, Ctrl+V",
                             "Not everything was saved — the rest is on the clipboard, Ctrl+V"), "red")
        else:
            self._hud.show(t("Последната диктовка е в клипборда — Ctrl+V",
                             "The last dictation is on the clipboard — Ctrl+V"), "orange")
        time.sleep(_QUIT_NOTE_S)

    def _let_notes_be_read(self) -> None:
        """An error or "the text is on the clipboard" must not vanish with the app."""
        hung = False
        for _ in range(len(self._deferred) + 1):
            time.sleep(max(0.0, min(self._note_until - time.monotonic(), _QUIT_NOTE_S)))
            self._note_until = 0.0
            if self._deferred and not hung:
                # the microphone may hold the lock for ever, and no recording
                # that these messages could cover starts any more
                hung = not self._rec_lock.acquire(timeout=_LOCK_WAIT_S)
                if not hung:
                    self._rec_lock.release()
            if self._deferred and hung:
                self._show_report(*self._deferred.pop(0))
            elif self._deferred:
                self._tell_deferred(self._unfinished)  # nobody waits for those now

    # ---- run ---------------------------------------------------------------------

    def run(self) -> None:
        def setup(icon) -> None:
            icon.visible = True
            threading.Thread(target=self._boot, daemon=True).start()

        self._icon.run(setup)


def _duplicate_instance_dialog() -> None:
    """tkinter stand-in for the mac osascript dialog (no osascript here)."""
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showwarning("PrivaVox",
                               t("PrivaVox вече върви.", "PrivaVox is already running."))
        root.destroy()
    except Exception as e:
        print(f"[flow.app] duplicate-instance dialog failed: {e!r}")


def main() -> None:
    from .. import singleinstance

    _setup_logging()
    # after the redirect, which brings new streams: a full disk under the log
    # must not reach the dictation
    logfile.protect_streams()
    if not singleinstance.acquire():
        print("[flow.app] PrivaVox вече върви — втора инстанция не се стартира.")
        _duplicate_instance_dialog()
        sys.exit(0)
    logfile.rotate(paths.log_path())
    print(f"[flow.app] PrivaVox v{__version__} tray app starting (win32 shell)")
    # Belt-and-suspenders: _setup_logging() above (and the flow.app preamble)
    # have redirected stdout/stderr to PrivaVox.log by now, so a crash while
    # constructing or running the tray app lands in the log with a full
    # traceback instead of dying silently under pythonw.
    try:
        PrivaVoxApp().run()
    except Exception:
        print("[flow.app] FATAL in PrivaVoxApp().run():")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
