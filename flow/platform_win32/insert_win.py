"""Windows insert: clipboard + synthesized Ctrl+V — phase W2.

Same public API and return contract as flow/platform_darwin/insert_mac.py:
paste_text, get_clipboard, set_clipboard, can_post_events, front_target,
same_target, text_before_caret. Only the Windows shell uses clipboard_is_ours,
watch_keys and user_acted_since.

Clipboard: raw Win32 via ctypes (user32/kernel32, CF_UNICODETEXT) — no
pywin32 dependency. Keystroke: pynput's keyboard.Controller, which uses
SendInput on Windows; like the mac CGEvent version we press the modifier
EXPLICITLY (Ctrl down → V down → V up → Ctrl up with small gaps) rather than
relying on whatever modifiers the user still holds. Note the push-to-talk key
is the RIGHT Ctrl and paste posts the LEFT one; the paste runs seconds after
the PTT release, and a re-held right Ctrl only adds Ctrl to Ctrl+V anyway.

There is no TCC equivalent on Windows: SendInput just works, so
can_post_events() is constantly True and the "clipboard-only" branch of
paste_text is kept only for contract parity (it is reachable only if a
future check lands).

The Win32 DLL handles are resolved at CALL time through _dlls() — the module
imports cleanly on macOS, where the unit tests monkeypatch _dlls (and the
tiny _read/_write memory helpers) to verify the exact Win32 call order.
"""

from __future__ import annotations

import ctypes
import os
import re
import threading
import time
from typing import NamedTuple

from ..config import DEFAULT, FlowConfig
from ..platform_impl import IS_WINDOWS

CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002

VK_V = 0x56
VK_CONTROL = 0x11

# OpenClipboard fails while another process holds the clipboard. Excel and
# clipboard managers can hold it for a good part of a second: keep trying for
# 1.5 s, because giving up loses the dictation.
_OPEN_RETRIES = 30
_OPEN_RETRY_DELAY_S = 0.05

# Formats whose handle is not plain global memory (GDI objects, owner-drawn
# and private data), so their bytes cannot be copied. Pictures still survive:
# Windows offers every bitmap as CF_DIB too.
_NOT_MEMORY = {2, 3, 9, 14,               # BITMAP, METAFILEPICT, PALETTE, ENHMETAFILE
               0x80, 0x82, 0x83, 0x8E,    # OWNERDISPLAY and the DSP* variants
               *range(0x200, 0x400)}      # CF_PRIVATEFIRST … CF_GDIOBJLAST
# OLE's own bookkeeping: refers to the program that copied, and a copy of the
# bytes sends Office looking for an object that is no longer offered.
_OLE_FORMATS = {"DataObject", "Ole Private Data", "Link Source", "ObjectLink",
                "OwnerLink", "Native", "Embed Source"}

# One paste at a time: the background retry of an undelivered text must not
# replace the clipboard between our write and the Ctrl+V.
_clipboard_lock = threading.RLock()
# The clipboard's sequence number while it holds text we left for the user.
_left_sequence: int | None = None

_WM_KEYDOWN, _WM_SYSKEYDOWN = 0x0100, 0x0104
_LLKHF_INJECTED = 0x10
# Keys that change nothing in a field: Shift/Ctrl/Alt/Win (the dictation key is
# one of them), the locks, input language, PrintScreen, F13, sound and media.
_IDLE_KEYS = {*range(0x10, 0x13), 0x14, *range(0x15, 0x1B), 0x2C, 0x5B, 0x5C, 0x7C,
              0x90, 0x91, *range(0xA0, 0xA6), *range(0xAD, 0xB4)}
_MOUSE_BUTTONS = (0x01, 0x02, 0x04, 0x05, 0x06)
_CLICK_POLL_S = 0.03
_CLICK_WATCH_S = 120.0  # after the last front_target(); both users ask sooner

_last_act = 0.0  # time.monotonic() of the user's last key press or click
_watch_lock = threading.Lock()
_watch_until = 0.0
_click_watcher: threading.Thread | None = None


def _dlls():
    """user32/kernel32 with pointer-safe signatures (resolved per call so the
    module imports on macOS; tests monkeypatch this)."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # Explicit 64-bit-safe types: the ctypes default int return would truncate
    # HANDLE/HGLOBAL pointers on 64-bit Windows.
    user32.GetClipboardData.restype = ctypes.c_void_p
    user32.GetClipboardData.argtypes = [ctypes.c_uint]
    user32.SetClipboardData.restype = ctypes.c_void_p
    user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    user32.OpenClipboard.argtypes = [ctypes.c_void_p]
    user32.EnumClipboardFormats.restype = ctypes.c_uint
    user32.EnumClipboardFormats.argtypes = [ctypes.c_uint]
    user32.GetClipboardFormatNameW.argtypes = [
        ctypes.c_uint, ctypes.c_wchar_p, ctypes.c_int]
    user32.GetClipboardSequenceNumber.restype = ctypes.c_uint
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    user32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
    user32.GetAsyncKeyState.restype = ctypes.c_short
    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalSize.restype = ctypes.c_size_t
    kernel32.GlobalSize.argtypes = [ctypes.c_void_p]
    kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
    return user32, kernel32


def _read_wide_string(ptr: int) -> str:
    """NUL-terminated UTF-16 string at ptr (separate helper: mockable)."""
    return ctypes.wstring_at(ptr)


def _read_bytes(ptr: int, size: int) -> bytes:
    """Copy of a GlobalLock'ed block (separate helper: mockable)."""
    return ctypes.string_at(ptr, size)


def _copy_into(ptr: int, buf, size: int) -> None:
    """memmove into a GlobalLock'ed block (separate helper: mockable)."""
    ctypes.memmove(ptr, buf, size)


def _open_clipboard(user32) -> bool:
    for attempt in range(_OPEN_RETRIES):
        if user32.OpenClipboard(None):
            return True
        if attempt < _OPEN_RETRIES - 1:
            time.sleep(_OPEN_RETRY_DELAY_S)
    return False


def get_clipboard() -> str:
    """Current clipboard text ('' if empty, non-text, or clipboard busy)."""
    user32, kernel32 = _dlls()
    if not _open_clipboard(user32):
        return ""
    try:
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return ""  # empty clipboard or no text flavor — same as mac ''
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            return ""
        try:
            return _read_wide_string(ptr)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def _put(user32, kernel32, fmt: int, buf, size: int) -> None:
    """Hand one format to the open clipboard. Raises RuntimeError on failure."""
    handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, size)
    if not handle:
        raise RuntimeError("GlobalAlloc не успя (клипборд)")
    try:
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            raise RuntimeError("GlobalLock не успя (клипборд)")
        try:
            _copy_into(ptr, buf, size)
        finally:
            kernel32.GlobalUnlock(handle)
        if not user32.SetClipboardData(fmt, handle):
            raise RuntimeError("SetClipboardData не успя")
        handle = None  # ownership passed to the system — must NOT be freed
    finally:
        if handle is not None:
            kernel32.GlobalFree(handle)  # only on failure before handover


def set_clipboard(text: str) -> None:
    """Put text on the clipboard (CF_UNICODETEXT). Raises on failure, like
    the mac pbcopy version (subprocess check=True)."""
    global _left_sequence
    user32, kernel32 = _dlls()
    with _clipboard_lock:
        if not _open_clipboard(user32):
            raise RuntimeError("клипбордът е зает от друго приложение (OpenClipboard)")
        try:
            user32.EmptyClipboard()
            buf = ctypes.create_unicode_buffer(text)  # includes the trailing NUL
            _put(user32, kernel32, CF_UNICODETEXT, buf, ctypes.sizeof(buf))
        finally:
            user32.CloseClipboard()
            # on a failure too: what was there is gone, by our hand
            _left_sequence = user32.GetClipboardSequenceNumber()


def clipboard_is_ours() -> bool:
    """Does the clipboard still hold the text we left there for the user?"""
    with _clipboard_lock:
        return (_left_sequence is not None
                and _dlls()[0].GetClipboardSequenceNumber() == _left_sequence)


def _can_copy(user32, fmt: int) -> bool:
    if fmt in _NOT_MEMORY:
        return False
    name = ctypes.create_unicode_buffer(128)
    user32.GetClipboardFormatNameW(fmt, name, len(name))  # "" for standard formats
    return name.value not in _OLE_FORMATS


def _save_clipboard() -> list[tuple[int, bytes]] | None:
    """Everything on the clipboard that can be copied — text, formatted text,
    pictures, files — in its original order. None: it could not be opened."""
    user32, kernel32 = _dlls()
    if not _open_clipboard(user32):
        return None
    saved: list[tuple[int, bytes]] = []
    try:
        fmt = user32.EnumClipboardFormats(0)
        while fmt:
            if _can_copy(user32, fmt):
                handle = user32.GetClipboardData(fmt)
                ptr = kernel32.GlobalLock(handle) if handle else None
                if ptr:
                    try:
                        saved.append((fmt, _read_bytes(ptr, kernel32.GlobalSize(handle))))
                    except (OSError, MemoryError) as e:
                        print(f"[flow] клипборд: формат {fmt} не се запази: {e!r}")
                    finally:
                        kernel32.GlobalUnlock(handle)
            fmt = user32.EnumClipboardFormats(fmt)
        return saved
    finally:
        user32.CloseClipboard()


def _restore_clipboard(saved: list[tuple[int, bytes]], sequence: int) -> bool:
    """Put `saved` back, unless somebody copied something since `sequence`.
    Best-effort: the dictation is already in its field."""
    user32, kernel32 = _dlls()
    if not _open_clipboard(user32):
        return False
    try:
        if user32.GetClipboardSequenceNumber() != sequence:
            return False
        user32.EmptyClipboard()
        for fmt, data in saved:
            try:
                if data:
                    _put(user32, kernel32, fmt, data, len(data))
            except (RuntimeError, OSError) as e:
                print(f"[flow] клипборд: формат {fmt} не се върна: {e!r}")
        return True
    finally:
        user32.CloseClipboard()


def can_post_events() -> bool:
    """True: Windows has no TCC — SendInput needs no permission grant."""
    return True


# ---- where the user is, and whether they touched anything --------------------

class Place(NamedTuple):
    window: int
    title: str
    seen: float  # time.monotonic()


def front_target() -> Place | None:
    """The window the user is in now, or None when it cannot be told: no
    foreground window, or it is one of ours (the pill, a dialog)."""
    user32, _ = _dlls()
    window = user32.GetForegroundWindow()
    if not window:
        return None
    pid = ctypes.c_ulong(0)
    user32.GetWindowThreadProcessId(window, ctypes.byref(pid))
    if pid.value == os.getpid():
        return None
    # For another program's window this reads what Windows itself has stored,
    # so a hung program does not hang us.
    title = ctypes.create_unicode_buffer(512)
    user32.GetWindowTextW(window, title, len(title))
    _watch_clicks()
    return Place(window, title.value, time.monotonic())


def _title_words(title: str) -> list[str]:
    """`title` without what changes by itself: "(3)" unread messages, "●" or
    "*" for unsaved changes."""
    return re.findall(r"\w+", re.sub(r"\(\d+\)", " ", title))


def same_target(a: Place | None, b: Place | None) -> bool:
    """Is `b` still the place `a` was? Unknown counts as yes.

    Chats and browser tabs share one window; another one shows as another
    title. A title may also change by itself, so that alone does not count:
    the user must have pressed a key or clicked since `a`."""
    if a is None or b is None:
        return True
    if a.window != b.window:
        return False
    return _title_words(a.title) == _title_words(b.title) or not user_acted_since(a.seen)


def user_acted_since(moment: float) -> bool:
    """Did the user press a key or click after `moment` (time.monotonic())?
    True is certain. False may also mean "not seen": Windows hides what
    happens in the windows of programs run as administrator. The Esc that
    cancels a recording does not count (hotkey._win32_filter swallows it)."""
    return _last_act > moment


def _note_key(msg: int, data) -> bool:
    """Runs inside the keyboard hook; remembers only the time, not the key."""
    global _last_act, _left_sequence
    if (msg in (_WM_KEYDOWN, _WM_SYSKEYDOWN) and data.vkCode not in _IDLE_KEYS
            and not data.flags & _LLKHF_INJECTED):  # our own Ctrl+V is injected
        _last_act = time.monotonic()
        if data.vkCode == VK_V and _dlls()[0].GetAsyncKeyState(VK_CONTROL) & 0x8000:
            _left_sequence = None  # pasted: the next undelivered text stands alone
    return False  # nothing more for pynput to do; the key goes on as usual


def watch_keys() -> None:
    """Start noticing key presses, once, for the life of the process."""
    if not IS_WINDOWS:  # dev run of the win32 shell
        return
    from pynput.keyboard import Listener

    Listener(win32_event_filter=_note_key).start()  # a daemon thread


def _clicked(user32) -> bool:
    """Is a mouse button down, or was it since the previous call?"""
    return any([user32.GetAsyncKeyState(button) & 0x8001 for button in _MOUSE_BUTTONS])


def _watch_clicks() -> None:
    """Notice clicks for the next _CLICK_WATCH_S. Polled, because a mouse hook
    would run Python on every move of the pointer."""
    global _watch_until, _click_watcher
    with _watch_lock:
        _watch_until = time.monotonic() + _CLICK_WATCH_S
        if _click_watcher is None:
            user32 = _dlls()[0]
            _clicked(user32)  # forget the clicks before now
            _click_watcher = threading.Thread(
                target=_poll_clicks, args=(user32,), name="flow-clicks", daemon=True)
            _click_watcher.start()


def _poll_clicks(user32) -> None:
    global _last_act, _click_watcher
    while True:
        time.sleep(_CLICK_POLL_S)
        with _watch_lock:
            if time.monotonic() > _watch_until:
                _click_watcher = None
                return
        if _clicked(user32):
            _last_act = time.monotonic()


def text_before_caret() -> str | None:
    """None: Windows has no cheap way to read another program's field."""
    return None


def _post_ctrl_v(key_event_delay_s: float) -> None:
    """Synthesize Ctrl+V (SendInput via pynput) with explicit modifier."""
    from pynput.keyboard import Controller, Key, KeyCode

    kb = Controller()
    # By key code, not "v": on a Bulgarian layout no key types a Latin v, and
    # pynput then sends the character itself, which no program takes for Ctrl+V.
    v = KeyCode.from_vk(VK_V)
    # Explicit press/release sequencing (mirrors the mac CGEvent flag care):
    # we own the whole chord instead of composing with held physical keys.
    kb.press(Key.ctrl_l)
    time.sleep(key_event_delay_s)
    kb.press(v)
    time.sleep(key_event_delay_s)
    kb.release(v)
    time.sleep(key_event_delay_s)
    kb.release(Key.ctrl_l)


def paste_text(text: str, config: FlowConfig = DEFAULT, target: Place | None = None) -> str:
    """Insert `text` into the focused app.

    target: front_target() from when the user dictated; None skips the check.

    Returns a status string (the mac contract, verbatim):
      "pasted"          — Ctrl+V posted, previous clipboard restored
      "clipboard-only"  — events can't be posted; text left on clipboard
      "clipboard-error" — the clipboard is blocked or refused the text; nothing pasted
      "other-app"       — the user is in another window (chat, tab) now; text
                          left on clipboard, nothing pasted
      "empty"           — nothing to insert
    """
    if not text:
        return "empty"

    with _clipboard_lock:
        return _paste(text, config, target)


def _paste(text: str, config: FlowConfig, target: Place | None) -> str:
    global _left_sequence
    # An earlier text that could not be inserted is still there: the next such
    # text is added to it (flow/undelivered.py), so our own writes here must
    # not change the answer of clipboard_is_ours().
    was_ours = clipboard_is_ours()
    previous = _save_clipboard()
    if previous is None and was_ours:
        # Pasting would wipe the earlier text for good; the shell keeps both.
        print("[flow] клипбордът е зает, а пази по-ранен текст")
        return "clipboard-error"
    try:
        set_clipboard(text)
    except (RuntimeError, OSError) as e:
        print(f"[flow] клипбордът не прие текста: {e!r}")
        return "clipboard-error"
    finally:
        if not was_ours:
            _left_sequence = None
    user32 = _dlls()[0]
    sequence = user32.GetClipboardSequenceNumber()

    # From here on an early return leaves the dictated text on the clipboard.
    if not can_post_events():  # pragma: no cover - constant True on Windows
        print("[flow] Не мога да пратя Ctrl+V — текстът е в клипборда, натисни Ctrl+V")
        return "clipboard-only"
    # After the clipboard, which may have taken seconds, right before the key.
    if not same_target(target, front_target()):
        return "other-app"

    _post_ctrl_v(config.key_event_delay_s)

    # Give the focused app time to read the clipboard before restoring it.
    time.sleep(config.clipboard_restore_delay_s)
    # If the earlier text cannot be put back, `text` still counts as ours: the
    # next undelivered one then brings the earlier along instead of losing it.
    if previous is not None and _restore_clipboard(previous, sequence) and was_ours:
        _left_sequence = user32.GetClipboardSequenceNumber()
    return "pasted"
