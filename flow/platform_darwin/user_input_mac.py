"""When did the user last press a key or click? Only times, never which key."""

from __future__ import annotations

import threading
import time

import Quartz

KVK_ANSI_V = 9  # the "V" key by its place, whatever the layout prints on it
# A tool that gives the Mac the Ctrl shortcuts of Windows may turn Ctrl+V into
# Cmd+V only behind our event tap; Remote Desktop pastes with Ctrl+V itself.
_PASTE_FLAGS = Quartz.kCGEventFlagMaskCommand | Quartz.kCGEventFlagMaskControl
KVK_ESCAPE = 53
KVK_F13 = 105    # a possible push-to-talk key; the others are pure modifiers

# Written on every key event we post (insert_mac.post_key), so that the user's
# own keys can be told from ours.
OWN_EVENT_TAG = 0x50565850


class KeyWatch:
    """The user's key presses.

    CGEventSourceSecondsSinceLastEventType would count the keys we type
    ourselves, so a listen-only event tap (what the hotkey listener uses too,
    same permission) skips the events with our tag.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = False
        self._tap = None
        self._key_at: float | None = None  # None = not watching
        self._esc_at = 0.0
        self._paste_at = 0.0  # the user's own Cmd+V or Ctrl+V

    def start(self) -> None:
        """Watch from now on, for the life of the process. Safe to repeat."""
        with self._lock:
            if self._running:
                return
            self._running = True
        threading.Thread(target=self._run, name="flow-keywatch", daemon=True).start()

    def _run(self) -> None:
        try:
            self._tap = Quartz.CGEventTapCreate(
                Quartz.kCGSessionEventTap, Quartz.kCGHeadInsertEventTap,
                Quartz.kCGEventTapOptionListenOnly,
                Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown), self._on_event, None)
            if self._tap is None:
                print("[flow] клавишите не се следят (няма права) — "
                      "написаното на живо няма да се заменя")
                return
            source = Quartz.CFMachPortCreateRunLoopSource(None, self._tap, 0)
            Quartz.CFRunLoopAddSource(
                Quartz.CFRunLoopGetCurrent(), source, Quartz.kCFRunLoopCommonModes)
            Quartz.CGEventTapEnable(self._tap, True)
            self._key_at = time.monotonic()  # whatever came before was not seen
            Quartz.CFRunLoopRun()
        finally:
            self._key_at = None
            self._running = False

    def _on_event(self, _proxy, kind, event, _refcon):
        now = time.monotonic()
        if kind in (Quartz.kCGEventTapDisabledByTimeout, Quartz.kCGEventTapDisabledByUserInput):
            self._key_at = now  # keys may have been missed
            Quartz.CGEventTapEnable(self._tap, True)
            return event
        tag = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGEventSourceUserData)
        if tag != OWN_EVENT_TAG:
            code = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
            if code == KVK_ESCAPE:
                self._esc_at = now
            elif code != KVK_F13:
                self._key_at = now
            if code == KVK_ANSI_V and Quartz.CGEventGetFlags(event) & _PASTE_FLAGS:
                self._paste_at = now
        return event

    def seconds_since(self, esc: bool = True) -> float:
        """0 when nobody is watching: a key may have been pressed just now.
        esc=False: an Esc does not count."""
        key_at = self._key_at
        if key_at is None:
            return 0.0
        return time.monotonic() - (max(key_at, self._esc_at) if esc else key_at)

    def pasted_since(self, moment: float) -> bool:
        """Has the user pressed Cmd+V or Ctrl+V after `moment` (time.monotonic())?"""
        return self._paste_at > moment


keys = KeyWatch()


def seconds_since_click() -> float:
    return min(
        Quartz.CGEventSourceSecondsSinceLastEventType(
            Quartz.kCGEventSourceStateHIDSystemState, kind)
        for kind in (Quartz.kCGEventLeftMouseDown, Quartz.kCGEventRightMouseDown))


def seconds_since_input(esc: bool = True) -> float:
    """Seconds since the user's own last key press or click."""
    return min(seconds_since_click(), keys.seconds_since(esc))
