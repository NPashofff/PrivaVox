"""Push-to-talk hotkey handling via pynput.

Hold the configured key (default: right Option) to record, release to
process. Press Esc while recording to cancel. Debouncing of accidental
taps is done by the caller comparing the held duration against
config.min_recording_s (the listener reports how long the key was held).

macOS note: a keyboard listener needs Input Monitoring (and in practice
Accessibility) permission for the hosting process, e.g. your terminal app.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Any, Callable

from pynput import keyboard

from .config import DEFAULT, FlowConfig
from .platform_impl import IS_MAC

_KEY_ALIASES: dict[str, keyboard.Key] = {
    "alt_r": keyboard.Key.alt_r,      # right Option (mac) / right Alt=AltGr (win)
    "alt_l": keyboard.Key.alt_l,
    "cmd_r": keyboard.Key.cmd_r,
    "ctrl_r": keyboard.Key.ctrl_r,    # the Windows default (right Alt is AltGr on BG layouts)
    "f13": keyboard.Key.f13,
}


# Every accepted config.hotkey value (what the shells' settings loaders and
# the hotkey-picker menus validate against).
VALID_HOTKEYS: frozenset[str] = frozenset(_KEY_ALIASES) | {"auto"}


def resolve_hotkey_name(name: str) -> str:
    """Canonical key name: "auto" becomes the platform default alias."""
    if name == "auto":
        # Platform default: right Option on macOS (identical to the pre-W2
        # fixed default), right Ctrl on Windows — see FlowConfig.hotkey.
        return "alt_r" if IS_MAC else "ctrl_r"
    if name not in _KEY_ALIASES:
        raise ValueError(
            f"Unsupported hotkey {name!r}; 'auto' or one of {sorted(_KEY_ALIASES)}"
        )
    return name


def resolve_hotkey(name: str) -> keyboard.Key:
    return _KEY_ALIASES[resolve_hotkey_name(name)]


# macOS reports these through flag changes, not through key down / key up.
_MODIFIERS = frozenset(_KEY_ALIASES) - {"f13"}

_WM_KEYDOWN, _WM_SYSKEYDOWN = 0x0100, 0x0104
_VK_ESCAPE = 0x1B


class PushToTalk:
    """Listener wiring: hold hotkey -> on_start; release -> on_stop(held_s); Esc -> on_cancel.

    While run_forever() is active the callbacks run in order on one thread of
    their own: opening the microphone may take long, and Windows drops a
    keyboard hook that does not answer in time.
    """

    def __init__(
        self,
        on_start: Callable[[], None],
        on_stop: Callable[[float], None],
        on_cancel: Callable[[], None],
        config: FlowConfig = DEFAULT,
    ) -> None:
        self._on_start = on_start
        self._on_stop = on_stop
        self._on_cancel = on_cancel
        self._hotkey = resolve_hotkey(config.hotkey)
        # With both Options held, macOS reports the release of one as another
        # press of it: the shared "Option is down" flag is still set. Modifiers
        # do not auto-repeat there, so a second press can only be the release.
        self._second_press_is_release = (
            IS_MAC and resolve_hotkey_name(config.hotkey) in _MODIFIERS)
        self._down = False       # the key itself; outlives an Esc
        self._swallow_esc = False
        self._pressed_at: float | None = None
        self._listener: keyboard.Listener | None = None
        self._events: queue.SimpleQueue | None = None

    @property
    def recording(self) -> bool:
        return self._pressed_at is not None

    def _emit(self, callback: Callable[..., None], *args: float) -> None:
        if self._events is None:
            callback(*args)
        else:
            self._events.put((callback, args))

    @staticmethod
    def _dispatch(events: queue.SimpleQueue) -> None:
        while (event := events.get()) is not None:
            callback, args = event
            try:
                callback(*args)
            except Exception as e:  # the next dictation must still work
                print(f"[flow.hotkey] {getattr(callback, '__name__', callback)} failed: {e!r}")

    def _handle_press(self, key: keyboard.Key | keyboard.KeyCode | None) -> None:
        if key == self._hotkey and self._down and self._second_press_is_release:
            self._handle_release(key)
        elif key == self._hotkey and self._pressed_at is None:
            self._down = True
            self._pressed_at = time.monotonic()
            self._emit(self._on_start)
        elif key == keyboard.Key.esc:
            self._cancel()

    def _handle_release(self, key: keyboard.Key | keyboard.KeyCode | None) -> None:
        if key != self._hotkey:
            return
        self._down = False
        if self._pressed_at is not None:
            held = time.monotonic() - self._pressed_at
            self._pressed_at = None
            self._emit(self._on_stop, held)

    def _cancel(self) -> None:
        if self._pressed_at is not None:
            self._pressed_at = None
            self._emit(self._on_cancel)

    def _win32_filter(self, msg: int, data: Any) -> None:
        """Windows, inside the keyboard hook: keep an Esc that cancels a
        recording from the system, where right Ctrl+Esc opens Start.

        A suppressed event never reaches _handle_press, so it cancels here.
        Repeats of the held Esc and its release are swallowed too.
        """
        if data.vkCode != _VK_ESCAPE:
            return
        down = msg in (_WM_KEYDOWN, _WM_SYSKEYDOWN)
        if down and self.recording:
            self._swallow_esc = True
            self._cancel()
        if not self._swallow_esc:
            return
        self._swallow_esc = down
        self._listener.suppress_event()  # raises

    def run_forever(self) -> None:
        """Block the calling thread on the listener (Ctrl-C to exit)."""
        self._events = events = queue.SimpleQueue()
        dispatcher = threading.Thread(
            target=self._dispatch, args=(events,), name="flow-hotkey", daemon=True)
        dispatcher.start()
        # win32_event_filter is ignored on macOS, where Esc goes on as usual
        self._listener = keyboard.Listener(
            on_press=self._handle_press, on_release=self._handle_release,
            win32_event_filter=self._win32_filter)
        try:
            with self._listener as listener:
                listener.join()
        finally:
            self._cancel()  # nobody is left to hear the release
            events.put(None)
            dispatcher.join(2.0)

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
