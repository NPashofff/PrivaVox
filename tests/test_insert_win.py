"""W2: insert_win contract tests — every Win32 call mocked (runs on macOS).

flow/platform_win32/insert_win.py resolves user32/kernel32 through _dlls()
at call time, so these tests swap in recording fakes and verify the EXACT
Win32 choreography: open/close pairing, CF_UNICODETEXT, EmptyClipboard before
SetClipboardData, GlobalAlloc sizing, handle ownership handover, and the
paste_text status contract shared with the mac implementation.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
import types

import pytest

from flow.config import FlowConfig
from flow.platform_win32 import insert_win
from flow.undelivered import Undelivered

CF_UNICODETEXT = insert_win.CF_UNICODETEXT


class FakeUser32:
    def __init__(self, log, *, open_results=None, clipboard_handle=7001,
                 set_result=1):
        self.log = log
        self._open_results = list(open_results) if open_results is not None else [1]
        self.clipboard_handle = clipboard_handle
        self.set_result = set_result
        self.set_calls: list[tuple[int, object]] = []

    def OpenClipboard(self, owner):
        result = self._open_results.pop(0) if self._open_results else 1
        self.log.append(("OpenClipboard", owner, result))
        return result

    def CloseClipboard(self):
        self.log.append(("CloseClipboard",))
        return 1

    def GetClipboardData(self, fmt):
        self.log.append(("GetClipboardData", fmt))
        return self.clipboard_handle

    def EmptyClipboard(self):
        self.log.append(("EmptyClipboard",))
        return 1

    def SetClipboardData(self, fmt, handle):
        self.log.append(("SetClipboardData", fmt, handle))
        self.set_calls.append((fmt, handle))
        return self.set_result

    def GetClipboardSequenceNumber(self):
        return 1


class FakeKernel32:
    def __init__(self, log, *, lock_ptr=0xBEEF, alloc_handle=4242):
        self.log = log
        self.lock_ptr = lock_ptr
        self.alloc_handle = alloc_handle
        self.alloc_sizes: list[int] = []

    def GlobalLock(self, handle):
        self.log.append(("GlobalLock", handle))
        return self.lock_ptr

    def GlobalUnlock(self, handle):
        self.log.append(("GlobalUnlock", handle))
        return 1

    def GlobalAlloc(self, flags, size):
        self.log.append(("GlobalAlloc", flags, size))
        self.alloc_sizes.append(size)
        return self.alloc_handle

    def GlobalFree(self, handle):
        self.log.append(("GlobalFree", handle))
        return None


@pytest.fixture()
def win(monkeypatch):
    """Install fakes; returns (log, user32, kernel32) with hooks patched."""
    log: list[tuple] = []
    user32 = FakeUser32(log)
    kernel32 = FakeKernel32(log)
    monkeypatch.setattr(insert_win, "_dlls", lambda: (user32, kernel32))
    monkeypatch.setattr(insert_win, "_read_wide_string", lambda ptr: "предишен текст")
    monkeypatch.setattr(insert_win, "_left_sequence", None)
    copied: list[tuple] = []
    monkeypatch.setattr(insert_win, "_copy_into",
                        lambda ptr, buf, size: copied.append((ptr, size)))
    return log, user32, kernel32, copied


# --------------------------------------------------------------------------
# get_clipboard
# --------------------------------------------------------------------------

def test_get_clipboard_order_and_value(win):
    log, user32, kernel32, _ = win
    assert insert_win.get_clipboard() == "предишен текст"
    names = [entry[0] for entry in log]
    assert names == ["OpenClipboard", "GetClipboardData", "GlobalLock",
                     "GlobalUnlock", "CloseClipboard"]
    assert ("GetClipboardData", CF_UNICODETEXT) in log
    assert ("GlobalLock", user32.clipboard_handle) in log


def test_get_clipboard_empty_when_no_text_flavor(win):
    log, user32, _, _ = win
    user32.clipboard_handle = 0  # no CF_UNICODETEXT on the clipboard
    assert insert_win.get_clipboard() == ""
    assert [e[0] for e in log] == ["OpenClipboard", "GetClipboardData", "CloseClipboard"]


def test_get_clipboard_empty_when_clipboard_busy(win, monkeypatch):
    log, user32, _, _ = win
    monkeypatch.setattr(insert_win, "_OPEN_RETRY_DELAY_S", 0.0)
    user32._open_results = [0] * insert_win._OPEN_RETRIES  # always busy
    assert insert_win.get_clipboard() == ""
    # retried, then gave up WITHOUT CloseClipboard (nothing was opened)
    assert [e[0] for e in log].count("OpenClipboard") == insert_win._OPEN_RETRIES
    assert "CloseClipboard" not in [e[0] for e in log]


def test_open_clipboard_retries_transient_busy(win, monkeypatch):
    log, user32, _, _ = win
    monkeypatch.setattr(insert_win, "_OPEN_RETRY_DELAY_S", 0.0)
    user32._open_results = [0, 0, 1]  # busy, busy, open
    assert insert_win.get_clipboard() == "предишен текст"
    assert [e[0] for e in log].count("OpenClipboard") == 3


# --------------------------------------------------------------------------
# set_clipboard
# --------------------------------------------------------------------------

def test_set_clipboard_order_sizing_and_handover(win):
    log, user32, kernel32, copied = win
    text = "здравей 123"
    insert_win.set_clipboard(text)
    names = [e[0] for e in log]
    assert names == ["OpenClipboard", "EmptyClipboard", "GlobalAlloc",
                     "GlobalLock", "GlobalUnlock", "SetClipboardData",
                     "CloseClipboard"]
    # UTF-16 sizing: (len + trailing NUL) * sizeof(wchar); wchar is 2 bytes on
    # Windows but platform-dependent under ctypes — assert in wchar units.
    assert kernel32.alloc_sizes == [(len(text) + 1) * ctypes.sizeof(ctypes.c_wchar)]
    assert copied and copied[0][0] == kernel32.lock_ptr
    assert user32.set_calls == [(CF_UNICODETEXT, kernel32.alloc_handle)]
    assert "GlobalFree" not in names  # ownership passed to the system


def test_set_clipboard_frees_handle_when_set_fails(win):
    log, user32, kernel32, _ = win
    user32.set_result = 0  # SetClipboardData failure
    with pytest.raises(RuntimeError):
        insert_win.set_clipboard("x")
    names = [e[0] for e in log]
    assert ("GlobalFree", kernel32.alloc_handle) in log
    assert names[-1] == "CloseClipboard"  # clipboard never left open


def test_set_clipboard_raises_when_busy(win, monkeypatch):
    log, user32, _, _ = win
    monkeypatch.setattr(insert_win, "_OPEN_RETRY_DELAY_S", 0.0)
    user32._open_results = [0] * insert_win._OPEN_RETRIES
    with pytest.raises(RuntimeError):
        insert_win.set_clipboard("x")


# --------------------------------------------------------------------------
# paste_text: the cross-platform status contract
# --------------------------------------------------------------------------

CF_DIB = 8
CF_BITMAP = 2
CF_HDROP = 15
HTML = 49400        # registered formats get numbers from 0xC000 up
OLE_DATA = 49161

NAMES = {HTML: "HTML Format", OLE_DATA: "DataObject"}


def wide(text: str) -> bytes:
    """`text` the way set_clipboard hands it over (trailing NUL included)."""
    return bytes(ctypes.create_unicode_buffer(text))


class FakeWindows:
    """One clipboard and one foreground window, behind both DLLs."""

    def __init__(self, formats: dict[int, bytes]):
        self.formats = dict(formats)
        self.sequence = 10
        self.busy = 0                 # this many OpenClipboard calls fail
        self.is_open = False
        self.refuse_text = False
        self.window = 555
        self.window_pid = 1
        self.title = "Иван - Чат"
        self.buttons: set[int] = set()  # pressed since the last look
        self.held: set[int] = set()
        self.memory: dict[int, bytes] = {}
        self.pasted: list[bytes | None] = []  # what each Ctrl+V found

    # user32
    def OpenClipboard(self, _owner):
        if self.busy:
            self.busy -= 1
            return 0
        assert not self.is_open, "clipboard opened twice"
        self.is_open = True
        return 1

    def CloseClipboard(self):
        self.is_open = False
        return 1

    def EnumClipboardFormats(self, fmt):
        assert self.is_open
        order = [0, *self.formats, 0]
        return order[order.index(fmt) + 1]

    def GetClipboardFormatNameW(self, fmt, buf, _size):
        buf.value = NAMES.get(fmt, "")
        return len(buf.value)

    def GetClipboardData(self, fmt):
        assert self.is_open and fmt != CF_BITMAP, "a GDI handle is not memory"
        if fmt not in self.formats:
            return 0
        self.memory[fmt] = self.formats[fmt]
        return fmt

    def EmptyClipboard(self):
        self.formats = {}
        self.sequence += 1
        return 1

    def SetClipboardData(self, fmt, handle):
        if self.refuse_text and fmt == CF_UNICODETEXT:
            return 0
        self.formats[fmt] = self.memory[handle]
        self.sequence += 1
        return 1

    def GetClipboardSequenceNumber(self):
        return self.sequence

    def GetForegroundWindow(self):
        return self.window

    def GetWindowThreadProcessId(self, _window, pid):
        pid._obj.value = self.window_pid
        return 1

    def GetWindowTextW(self, _window, buf, _size):
        buf.value = self.title
        return len(self.title)

    def GetAsyncKeyState(self, button):
        if button in self.held:
            return -0x8000            # a SHORT with the high bit
        if button not in self.buttons:
            return 0
        self.buttons.remove(button)
        return 1

    # kernel32
    def GlobalAlloc(self, _flags, size):
        handle = 100_000 + len(self.memory)
        self.memory[handle] = b"\0" * size
        return handle

    def GlobalLock(self, handle):
        return handle

    def GlobalUnlock(self, _handle):
        return 1

    def GlobalFree(self, handle):
        del self.memory[handle]

    def GlobalSize(self, handle):
        return len(self.memory[handle])

    # somebody else copies something
    def copy(self, formats: dict[int, bytes]):
        self.formats = dict(formats)
        self.sequence += 1


@pytest.fixture()
def desk(monkeypatch):
    desk = FakeWindows({CF_UNICODETEXT: wide("старият клипборд")})
    monkeypatch.setattr(insert_win, "_dlls", lambda: (desk, desk))
    monkeypatch.setattr(insert_win, "_read_bytes", lambda ptr, size: desk.memory[ptr][:size])
    monkeypatch.setattr(
        insert_win, "_copy_into",
        lambda ptr, buf, size: desk.memory.__setitem__(ptr, bytes(buf)[:size]))
    monkeypatch.setattr(insert_win, "_post_ctrl_v",
                        lambda delay: desk.pasted.append(desk.formats.get(CF_UNICODETEXT)))
    monkeypatch.setattr(insert_win, "_OPEN_RETRY_DELAY_S", 0.0)
    monkeypatch.setattr(insert_win, "_left_sequence", None)
    monkeypatch.setattr(insert_win, "_last_act", 0.0)
    monkeypatch.setattr(insert_win, "_watch_clicks", lambda: None)
    return desk


CONFIG = FlowConfig(clipboard_restore_delay_s=0.0, key_event_delay_s=0.0)


def test_paste_text_happy_path(desk):
    assert insert_win.paste_text("новият текст", CONFIG) == "pasted"
    assert desk.pasted == [wide("новият текст")]
    assert desk.formats == {CF_UNICODETEXT: wide("старият клипборд")}
    assert not desk.is_open


def test_paste_text_empty(desk):
    assert insert_win.paste_text("", CONFIG) == "empty"
    assert desk.sequence == 10 and desk.pasted == []  # clipboard untouched


def test_paste_text_restore_is_best_effort(desk, monkeypatch):
    def paste_then_busy(_delay):
        desk.busy = 10_000

    monkeypatch.setattr(insert_win, "_post_ctrl_v", paste_then_busy)
    assert insert_win.paste_text("текст", CONFIG) == "pasted"  # not raised


@pytest.mark.parametrize("copied", [
    {CF_DIB: b"picture bytes"},
    {CF_HDROP: b"C:\\photo.png"},
    {HTML: b"<b>bold</b>", CF_UNICODETEXT: wide("bold")},
    {},
])
def test_paste_brings_back_whatever_was_copied(desk, copied):
    desk.formats = dict(copied)
    assert insert_win.paste_text("текст", CONFIG) == "pasted"
    assert desk.formats == copied
    assert list(desk.formats) == list(copied)  # programs take the first they know


def test_paste_skips_formats_that_are_not_plain_memory(desk):
    # CF_BITMAP is a GDI handle, "DataObject" belongs to the program that copied
    desk.formats = {CF_BITMAP: b"handle", OLE_DATA: b"window", CF_DIB: b"picture bytes"}
    assert insert_win.paste_text("текст", CONFIG) == "pasted"
    assert desk.formats == {CF_DIB: b"picture bytes"}


def test_paste_keeps_what_was_copied_in_the_meantime(desk, monkeypatch):
    fresh = {CF_UNICODETEXT: wide("току-що копирано")}
    monkeypatch.setattr(insert_win, "_post_ctrl_v", lambda _delay: desk.copy(fresh))
    assert insert_win.paste_text("текст", CONFIG) == "pasted"
    assert desk.formats == fresh


def test_paste_waits_out_a_busy_clipboard(desk):
    # ~1 s of real time at the real delay
    desk.busy = 20
    assert insert_win.paste_text("текст", CONFIG) == "pasted"
    assert desk.pasted == [wide("текст")]


def test_open_clipboard_keeps_trying_for_over_a_second():
    # read from the module, not the fixture: the real delay
    assert 1.0 <= insert_win._OPEN_RETRIES * insert_win._OPEN_RETRY_DELAY_S <= 2.0


def test_paste_reports_a_clipboard_that_stays_busy(desk):
    desk.busy = 10_000
    assert insert_win.paste_text("текст", CONFIG) == "clipboard-error"
    assert desk.pasted == []


def test_paste_reports_a_clipboard_that_refuses_the_text(desk):
    desk.refuse_text = True
    assert insert_win.paste_text("текст", CONFIG) == "clipboard-error"
    assert desk.pasted == [] and not desk.is_open


# --------------------------------------------------------------------------
# where the user is
# --------------------------------------------------------------------------

def test_paste_into_another_window_leaves_the_text_on_the_clipboard(desk):
    target = insert_win.front_target()
    desk.window = 777
    assert insert_win.paste_text("лично", CONFIG, target=target) == "other-app"
    assert desk.pasted == []
    assert desk.formats == {CF_UNICODETEXT: wide("лично")}


def test_paste_into_the_same_window(desk):
    target = insert_win.front_target()
    assert insert_win.paste_text("текст", CONFIG, target=target) == "pasted"


def test_front_target_unknown(desk):
    desk.window_pid = os.getpid()      # our own pill or dialog
    assert insert_win.front_target() is None
    desk.window, desk.window_pid = None, 1
    assert insert_win.front_target() is None
    # unknown never blocks a paste
    assert insert_win.paste_text("текст", CONFIG, target=None) == "pasted"


def test_same_target(desk):
    here = insert_win.front_target()
    assert insert_win.same_target(here, insert_win.front_target())
    assert insert_win.same_target(None, here) and insert_win.same_target(here, None)
    desk.window = 777
    assert not insert_win.same_target(here, insert_win.front_target())


def key(vk, *, injected=False, msg=0x0100):
    data = types.SimpleNamespace(vkCode=vk, flags=0x10 if injected else 0)
    assert insert_win._note_key(msg, data) is False  # pynput needs nothing more


def test_another_chat_in_the_same_window_is_another_place(desk):
    target = insert_win.front_target()
    desk.title = "Мария - Чат"
    assert insert_win.paste_text("а", CONFIG, target=target) == "pasted"  # by itself
    key(0x0D)
    assert insert_win.paste_text("лично", CONFIG, target=target) == "other-app"
    assert len(desk.pasted) == 1


@pytest.mark.parametrize("title", ["(3) Иван - Чат", "● Иван - Чат", "*Иван - Чат (12)"])
def test_counters_and_unsaved_marks_are_not_another_place(desk, title):
    target = insert_win.front_target()
    desk.title = title
    key(0x41)
    assert insert_win.paste_text("текст", CONFIG, target=target) == "pasted"


# --------------------------------------------------------------------------
# did the user touch anything
# --------------------------------------------------------------------------

def test_only_the_users_own_keys_count(desk):
    before = time.monotonic()
    key(0x56, injected=True)                       # our own Ctrl+V
    for quiet in (0xA3, 0xA5, 0xA0, 0x5B, 0x7C, 0x14, 0xAF):  # dictation keys, Shift, …
        key(quiet)
    key(0x0D, msg=0x0101)                          # a release
    assert not insert_win.user_acted_since(before)
    key(0x0D)
    assert insert_win.user_acted_since(before)


def test_keys_are_watched_through_pynput(monkeypatch):
    made = []

    class Listener:
        def __init__(self, **options):
            made.append(options)

        def start(self):
            made.append("started")

    fake = types.ModuleType("pynput.keyboard")
    fake.Listener = Listener
    monkeypatch.setitem(sys.modules, "pynput.keyboard", fake)
    insert_win.watch_keys()
    assert made == []            # not in a dev run on the Mac
    monkeypatch.setattr(insert_win, "IS_WINDOWS", True)
    insert_win.watch_keys()
    assert made[0]["win32_event_filter"] is insert_win._note_key and made[1] == "started"


def test_clicks_are_noticed_only_after_we_looked(monkeypatch):
    desk = FakeWindows({})
    monkeypatch.setattr(insert_win, "_dlls", lambda: (desk, desk))
    monkeypatch.setattr(insert_win, "_last_act", 0.0)
    monkeypatch.setattr(insert_win, "_CLICK_POLL_S", 0.005)
    monkeypatch.setattr(insert_win, "_CLICK_WATCH_S", 0.5)
    desk.buttons = {0x01}        # an old click, not looked at yet
    place = insert_win.front_target()
    watcher = insert_win._click_watcher
    time.sleep(0.05)
    assert not insert_win.user_acted_since(place.seen)
    desk.buttons = {0x02}
    time.sleep(0.05)
    assert insert_win.user_acted_since(place.seen)
    insert_win.front_target()    # the same thread goes on
    assert insert_win._click_watcher is watcher
    watcher.join(3.0)            # and ends when nobody asks any more
    assert not watcher.is_alive() and insert_win._click_watcher is None


# --------------------------------------------------------------------------
# texts left for the user (the real flow/undelivered.py)
# --------------------------------------------------------------------------

def undelivered():
    return Undelivered(insert_win.set_clipboard, insert_win.clipboard_is_ours)


def miss(desk, kept, text, target):
    """A dictation whose window is gone, as the shell handles it."""
    assert insert_win.paste_text(text, CONFIG, target=target) == "other-app"
    assert kept.keep(text)


def test_undelivered_texts_do_not_overwrite_each_other(desk):
    kept, target = undelivered(), insert_win.front_target()
    desk.window = 777
    miss(desk, kept, "Първа.", target)
    miss(desk, kept, "Втора.", target)
    assert desk.formats == {CF_UNICODETEXT: wide("Първа.\nВтора.")}


def test_a_paste_in_between_keeps_the_undelivered_text(desk):
    kept, target = undelivered(), insert_win.front_target()
    desk.window = 777
    miss(desk, kept, "Първа.", target)
    assert insert_win.paste_text("друго", CONFIG, target=insert_win.front_target()) == "pasted"
    miss(desk, kept, "Втора.", target)
    assert desk.formats == {CF_UNICODETEXT: wide("Първа.\nВтора.")}


def test_a_clipboard_blocked_before_a_paste_keeps_the_undelivered_text(desk):
    kept, target = undelivered(), insert_win.front_target()
    desk.window = 777
    miss(desk, kept, "Първа.", target)
    desk.busy = insert_win._OPEN_RETRIES     # while the old contents are saved
    assert insert_win.paste_text("Втора.", CONFIG) == "clipboard-error"
    assert desk.pasted == [] and desk.formats == {CF_UNICODETEXT: wide("Първа.")}
    assert kept.keep("Втора.")
    assert desk.formats == {CF_UNICODETEXT: wide("Първа.\nВтора.")}


def test_a_clipboard_blocked_after_a_paste_keeps_the_undelivered_text(desk, monkeypatch):
    kept, target = undelivered(), insert_win.front_target()
    desk.window = 777
    miss(desk, kept, "Първа.", target)
    monkeypatch.setattr(insert_win, "_post_ctrl_v",
                        lambda _delay: setattr(desk, "busy", insert_win._OPEN_RETRIES))
    assert insert_win.paste_text("Втора.", CONFIG) == "pasted"
    assert desk.formats == {CF_UNICODETEXT: wide("Втора.")}
    miss(desk, kept, "Трета.", target)
    assert desk.formats == {CF_UNICODETEXT: wide("Първа.\nТрета.")}


def test_what_the_user_copied_is_not_joined(desk):
    kept, target = undelivered(), insert_win.front_target()
    desk.window = 777
    miss(desk, kept, "Първа.", target)
    desk.copy({CF_UNICODETEXT: wide("нещо друго")})   # done with the first one
    miss(desk, kept, "Втора.", target)
    assert desk.formats == {CF_UNICODETEXT: wide("Втора.")}


def test_a_text_the_user_has_pasted_is_not_joined(desk):
    kept, target = undelivered(), insert_win.front_target()
    desk.window = 777
    miss(desk, kept, "Първа.", target)
    key(0x56)                    # just the letter
    assert insert_win.clipboard_is_ours()
    desk.held = {insert_win.VK_CONTROL}
    key(0x56)
    miss(desk, kept, "Втора.", target)
    assert desk.formats == {CF_UNICODETEXT: wide("Втора.")}


def test_a_refused_text_does_not_lose_the_earlier_one(desk):
    kept, target = undelivered(), insert_win.front_target()
    desk.window = 777
    miss(desk, kept, "Първа.", target)
    desk.refuse_text = True      # after EmptyClipboard: the first one is gone
    assert insert_win.paste_text("Втора.", CONFIG, target=target) == "clipboard-error"
    assert not kept.keep("Втора.")
    desk.refuse_text = False
    assert kept.keep("")
    assert desk.formats == {CF_UNICODETEXT: wide("Първа.\nВтора.")}


def test_the_background_retry_waits_for_a_paste(desk, monkeypatch):
    def paste(_delay):
        other = threading.Thread(target=insert_win.set_clipboard, args=("задържан",))
        other.start()
        other.join(0.1)
        assert other.is_alive()
        desk.pasted.append(desk.formats[CF_UNICODETEXT])
        others.append(other)

    others = []
    monkeypatch.setattr(insert_win, "_post_ctrl_v", paste)
    assert insert_win.paste_text("текст", CONFIG) == "pasted"
    others[0].join(3.0)
    assert desk.pasted == [wide("текст")]
    assert desk.formats == {CF_UNICODETEXT: wide("задържан")}


def test_text_before_caret_is_unknown():
    assert insert_win.text_before_caret() is None


# --------------------------------------------------------------------------
# the keystroke
# --------------------------------------------------------------------------

def test_ctrl_v_goes_by_key_code_not_by_character(monkeypatch):
    """A Bulgarian layout has no key for "v"; pynput would send the character."""
    events: list[tuple] = []

    class KeyCode:
        @staticmethod
        def from_vk(vk):
            return ("vk", vk)

    class Controller:
        def press(self, key):
            events.append(("press", key))

        def release(self, key):
            events.append(("release", key))

    fake = types.ModuleType("pynput.keyboard")
    fake.Controller, fake.KeyCode = Controller, KeyCode
    fake.Key = types.SimpleNamespace(ctrl_l="ctrl_l")
    monkeypatch.setitem(sys.modules, "pynput.keyboard", fake)
    insert_win._post_ctrl_v(0.0)
    assert events == [("press", "ctrl_l"), ("press", ("vk", 0x56)),
                      ("release", ("vk", 0x56)), ("release", "ctrl_l")]


def test_can_post_events_is_true_on_windows_contract():
    # No TCC on Windows: never a "clipboard-only" degradation by permission.
    assert insert_win.can_post_events() is True
