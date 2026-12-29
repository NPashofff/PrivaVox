"""Push-to-talk key handling (flow/hotkey.py) without a real keyboard hook."""

from __future__ import annotations

import sys
import threading
import time
from types import SimpleNamespace

import pytest
from pynput import keyboard
from pynput.keyboard import Key

from flow import hotkey
from flow.config import FlowConfig

DOWN, UP, SYSDOWN = 0x0100, 0x0101, 0x0104


@pytest.fixture
def log():
    return []


def make(log, key="alt_r"):
    return hotkey.PushToTalk(lambda: log.append("start"), lambda held: log.append("stop"),
                             lambda: log.append("cancel"), FlowConfig(hotkey=key))


# --- both Options held (macOS) ----------------------------------------------

def test_mac_release_reported_as_a_second_press_ends_the_recording(monkeypatch, log):
    monkeypatch.setattr(hotkey, "IS_MAC", True)
    ptt = make(log)
    ptt._handle_press(Key.alt_r)
    ptt._handle_press(Key.alt_l)
    ptt._handle_press(Key.alt_r)    # released while the left one is held
    ptt._handle_release(Key.alt_l)
    assert log == ["start", "stop"] and not ptt.recording


def test_mac_the_same_after_esc_does_not_start_a_new_recording(monkeypatch, log):
    monkeypatch.setattr(hotkey, "IS_MAC", True)
    ptt = make(log)
    ptt._handle_press(Key.alt_r)
    ptt._handle_press(Key.esc)
    ptt._handle_press(Key.alt_r)
    assert log == ["start", "cancel"]
    ptt._handle_press(Key.alt_r)
    assert log == ["start", "cancel", "start"]


@pytest.mark.parametrize("mac, key", [(True, "f13"), (False, "ctrl_r"), (False, "alt_r")])
def test_key_repeat_does_not_end_the_recording(monkeypatch, log, mac, key):
    monkeypatch.setattr(hotkey, "IS_MAC", mac)
    ptt = make(log, key)
    for _ in range(5):
        ptt._handle_press(getattr(Key, key))
    assert log == ["start"]
    ptt._handle_release(getattr(Key, key))
    assert log == ["start", "stop"]


# --- the listener: Esc on Windows, callbacks on their own thread --------------

class Suppressed(Exception):
    pass


class FakeListener:
    """What pynput's Windows backend does with an event: the filter sees it
    first, and one that it suppresses reaches neither the system nor on_press."""

    script = staticmethod(lambda listener: None)

    def __init__(self, on_press, on_release, win32_event_filter):
        self.on_press, self.on_release = on_press, on_release
        self.filter = win32_event_filter
        self.system = []            # what the rest of Windows gets to see

    def suppress_event(self):
        raise Suppressed

    def event(self, msg, key):
        try:
            self.filter(msg, SimpleNamespace(vkCode=0x1B if key == Key.esc else 0xA3))
        except Suppressed:
            return
        self.system.append((msg, key))
        (self.on_release if msg == UP else self.on_press)(key)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        pass

    def join(self):
        type(self).script(self)


def run(monkeypatch, ptt, script):
    monkeypatch.setattr(FakeListener, "script", staticmethod(script))
    monkeypatch.setattr(keyboard, "Listener", FakeListener)
    ptt.run_forever()
    return ptt._listener.system


def test_windows_never_sees_the_esc_that_cancels(monkeypatch, log):
    monkeypatch.setattr(hotkey, "IS_MAC", False)

    def script(listener):
        listener.event(DOWN, Key.ctrl_r)
        for msg in (DOWN, DOWN, DOWN, UP):   # held long enough to repeat
            listener.event(msg, Key.esc)
        listener.event(UP, Key.ctrl_r)

    system = run(monkeypatch, make(log, "ctrl_r"), script)
    assert log == ["start", "cancel"]
    assert system == [(DOWN, Key.ctrl_r), (UP, Key.ctrl_r)]


def test_windows_esc_with_alt_as_the_hotkey(monkeypatch, log):
    monkeypatch.setattr(hotkey, "IS_MAC", False)

    def script(listener):
        listener.event(SYSDOWN, Key.alt_r)
        listener.event(SYSDOWN, Key.esc)

    assert run(monkeypatch, make(log), script) == [(SYSDOWN, Key.alt_r)]
    assert log == ["start", "cancel"]


def test_windows_esc_outside_a_recording_is_left_alone(monkeypatch, log):
    monkeypatch.setattr(hotkey, "IS_MAC", False)

    def script(listener):
        listener.event(DOWN, Key.esc)
        listener.event(UP, Key.esc)

    assert run(monkeypatch, make(log, "ctrl_r"), script) == [(DOWN, Key.esc), (UP, Key.esc)]
    assert log == []


@pytest.mark.skipif(sys.platform != "darwin", reason="mac only")
def test_mac_listener_stays_a_passive_one():
    listener = keyboard.Listener(on_press=lambda k: None, win32_event_filter=lambda m, d: None)
    assert listener._options == {} and not listener.suppress


def test_slow_callbacks_do_not_hold_up_the_hook(monkeypatch):
    calls, opened = [], threading.Event()

    def on_start():
        opened.wait(2.0)
        calls.append(("start", threading.current_thread()))

    ptt = hotkey.PushToTalk(on_start, lambda held: calls.append(("stop", held)),
                            lambda: calls.append(("cancel", None)), FlowConfig(hotkey="ctrl_r"))

    def script(listener):
        t0 = time.monotonic()
        listener.on_press(Key.ctrl_r)
        time.sleep(0.05)
        listener.on_release(Key.ctrl_r)
        assert time.monotonic() - t0 < 1.0 and not calls
        time.sleep(0.3)
        opened.set()

    run(monkeypatch, ptt, script)
    (_, thread), (name, held) = calls
    assert thread is not threading.current_thread()
    assert not thread.is_alive()             # ends with the listener
    assert name == "stop" and 0.04 < held < 0.25   # the key's time, not the callback's


def test_a_failing_callback_does_not_end_the_dispatcher(monkeypatch, log):
    def broken():
        log.append("start")
        raise RuntimeError("no microphone")

    ptt = hotkey.PushToTalk(broken, lambda held: log.append("stop"), lambda: None,
                            FlowConfig(hotkey="ctrl_r"))

    def script(listener):
        for _ in range(2):
            listener.on_press(Key.ctrl_r)
            listener.on_release(Key.ctrl_r)

    run(monkeypatch, ptt, script)
    assert log == ["start", "stop"] * 2


def test_a_recording_does_not_outlive_its_listener(monkeypatch, log):
    ptt = make(log, "ctrl_r")

    def script(listener):
        listener.on_press(Key.ctrl_r)
        raise OSError("the hook is gone")

    with pytest.raises(OSError):
        run(monkeypatch, ptt, script)
    assert log == ["start", "cancel"]
