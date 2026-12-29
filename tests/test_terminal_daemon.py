"""`python -m flow` without the models, the keyboard or the microphone."""

from __future__ import annotations

import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from flow import __main__ as main
from flow import audio, hotkey, insert, singleinstance
from flow.config import FlowConfig

DICTATED = "Измислена тайна"


class FakeRecorder:
    def __init__(self, _config):
        self.recording, self.captured_s, self.cancelled = False, 0.0, 0
        FakeRecorder.last = self

    def start(self):
        self.recording, self.captured_s = True, 0.0

    def stop(self):
        self.recording = False
        return np.full(int(self.captured_s * 100), 0.1, np.float32)

    def cancel(self):
        self.cancelled += 1
        self.stop()


@pytest.fixture
def daemon(monkeypatch):
    """Runs the daemon with `script(on_start, on_stop, on_cancel, recorder)` in
    place of the key; returns the lengths of what was processed."""
    processed = []

    def pipeline(sound, _config):
        processed.append(sound.size / 100)
        return main.PipelineResult(status="ok", language="bg", raw_text=DICTATED,
                                   cleaned_text=DICTATED)

    monkeypatch.setattr(singleinstance, "acquire", lambda: True)
    monkeypatch.setattr(main, "_print_startup", lambda *_: None)
    monkeypatch.setattr(main, "run_pipeline", pipeline)
    monkeypatch.setattr(insert, "paste_text", lambda *_a, **_k: "pasted")
    monkeypatch.setattr(audio, "Recorder", FakeRecorder)
    monkeypatch.setattr(main, "IS_MAC", False)

    def run(script, dry_run=False):
        class PTT:
            def __init__(self, *callbacks_and_config):
                self.callbacks = callbacks_and_config[:3]

            def run_forever(self):
                script(*self.callbacks, FakeRecorder.last)
                deadline = time.monotonic() + 2
                while not processed and time.monotonic() < deadline:
                    time.sleep(0.01)
                time.sleep(0.05)

        monkeypatch.setattr(hotkey, "PushToTalk", PTT)
        assert main._daemon(FlowConfig(max_recording_s=60.0), dry_run) == 0
        return processed

    return run


def wait_until(check):
    deadline = time.monotonic() + 2
    while not check():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_the_recording_ends_by_itself_at_the_limit(daemon, capsys):
    def script(on_start, on_stop, _on_cancel, recorder):
        on_start()
        recorder.captured_s = 52.0
        time.sleep(0.25)
        assert recorder.recording
        recorder.captured_s = 60.0
        wait_until(lambda: not recorder.recording)
        on_stop(70.0)                    # the key, released later

    assert daemon(script) == [60.0]
    assert "8s left" in capsys.readouterr().out


def test_release_and_esc_still_end_it(daemon):
    def script(on_start, on_stop, on_cancel, recorder):
        on_start()
        on_cancel()
        on_cancel()
        on_start()
        recorder.captured_s = 3.0
        on_stop(3.0)
        assert recorder.cancelled == 1

    assert daemon(script) == [3.0]


def dictate(on_start, on_stop, _on_cancel, recorder):
    on_start()
    recorder.captured_s = 3.0
    on_stop(3.0)


@pytest.mark.parametrize("tty, dry_run, shown", [(True, False, True), (False, True, True),
                                                 (False, False, False)])
def test_dictated_text_goes_to_the_screen_not_to_a_file(daemon, capsys, monkeypatch,
                                                        tty, dry_run, shown):
    monkeypatch.setattr(sys.stdout, "isatty", lambda: tty)
    daemon(dictate, dry_run)
    assert (DICTATED in capsys.readouterr().out) is shown


def test_mac_reads_the_keyboard_layout_before_the_listener(daemon, monkeypatch):
    order = []
    keylayout = SimpleNamespace(
        prime=lambda: order.append(("prime", threading.current_thread() is threading.main_thread())))
    monkeypatch.setitem(sys.modules, "flow.platform_darwin.keylayout_mac", keylayout)
    monkeypatch.setattr("flow.platform_darwin.keylayout_mac", keylayout, raising=False)
    monkeypatch.setattr(main, "IS_MAC", True)

    def script(*callbacks_and_recorder):
        order.append("listener")
        dictate(*callbacks_and_recorder)

    daemon(script)
    assert order == [("prime", True), "listener"]
