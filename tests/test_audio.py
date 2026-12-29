"""Microphone recording and the silence gate — no real microphone or PortAudio."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from flow import __main__ as main
from flow import audio, server
from flow.config import FlowConfig

RATE = 16_000
THRESHOLD = FlowConfig().energy_threshold


# --- silence gate -----------------------------------------------------------

def hiss(seconds, level):
    return np.random.default_rng(0).normal(0, level, int(seconds * RATE)).astype(np.float32)


def words(seconds, level):
    """Bursts of 0.2 s with gaps of 0.1 s, `level` on average."""
    t = np.arange(int(seconds * RATE)) / RATE
    x = np.sin(2 * np.pi * 180 * t) * (t % 0.3 < 0.2)
    return (x * level / audio.rms(x)).astype(np.float32)


def clicks(count, level=0.5):
    x = np.zeros(count * RATE // 2, np.float32)
    for i in range(count):
        x[i * RATE // 2 + 100:][:300] = level    # 19 ms each
    return x


def gate(sound):
    """The decision of the app and of the sidecar."""
    calls = []

    def transcribe(*_a, **_k):
        calls.append(1)
        return {"text": "Добре.", "language": "bg", "detected_language": "bg",
                "detect_time_s": 0.0, "decode_time_s": 0.0}

    app = main.run_pipeline(sound, FlowConfig(), clean=False, transcribe=transcribe)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(server.stt, "transcribe", transcribe)
        sidecar = server.run_transcription(sound, None, FlowConfig())
    assert (app.status == "silence") == (sidecar["gated"] == "silence")
    return "silence" if app.status == "silence" else "speech"


def test_quiet_speech_survives_a_long_pause():
    sound = np.concatenate([words(6, 0.009), hiss(20, 0.0005)])
    assert audio.rms(sound) < THRESHOLD         # what used to decide
    assert gate(sound) == "speech"


@pytest.mark.parametrize("clip", ["bg_01_date_number.wav", "en_03_rambling.wav"])
def test_quiet_real_speech_survives_a_long_pause(clip):
    import wave

    with wave.open(str(Path(__file__).parent.parent / "test_audio" / clip)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16)[::w.getnchannels()] / 32768
        rate = w.getframerate()
    x = (x * 0.009 / audio.rms(x)).astype(np.float32)
    assert not audio.is_silence(np.concatenate([x, np.zeros(3 * x.size, np.float32)]),
                                THRESHOLD, rate)


@pytest.mark.parametrize("sound", [
    np.zeros(2 * RATE, np.float32),
    hiss(60, 0.0045),
    clicks(1),
    clicks(20),                                 # typing
    np.concatenate([hiss(5, 0.003), clicks(4), hiss(5, 0.003)]),
], ids=["digital-silence", "hiss", "click", "typing", "hiss-and-clicks"])
def test_noise_is_still_silence(sound):
    assert gate(sound) == "silence"


def test_a_single_short_word_is_speech():
    assert gate(np.concatenate([hiss(0.2, 0.001), words(0.2, 0.05), hiss(0.2, 0.001)])) == "speech"


# --- recorder ----------------------------------------------------------------

class PortAudio:
    """Fake sounddevice: the device list is only read by _initialize()."""

    def __init__(self):
        self.plugged = "built-in"
        self.log = []
        self.open = 0
        self._initialized = 1
        self.known = self.plugged
        self.streams = []
        self.CallbackStop = StopIteration
        pa = self

        class InputStream:
            def __init__(self, callback, finished_callback, **_):
                if not pa._initialized:
                    raise RuntimeError("PortAudio not initialized")
                if pa.known != pa.plugged:
                    raise RuntimeError(f"no such device: {pa.known}")
                pa.open += 1
                self.device, self.finished = pa.known, finished_callback
                pa.streams.append(self)

            def start(self):
                self.finished()          # so that stop() has nothing to wait for

            def close(self):
                pa.open -= 1

        self.InputStream = InputStream

    def _terminate(self):
        assert self.open == 0, "PortAudio restarted under an open stream"
        self._initialized -= 1
        self.log.append("refresh")

    def _initialize(self):
        self._initialized += 1
        self.known = self.plugged


@pytest.fixture
def pa(monkeypatch):
    fake = PortAudio()
    monkeypatch.setattr(audio, "sd", fake)
    monkeypatch.setattr(audio, "_streams", 0)
    monkeypatch.setattr(audio, "_refresh_timer", None)
    monkeypatch.setattr(audio, "_REFRESH_IDLE_S", 0.05)
    yield fake
    audio._finish_refresh()     # no timer may outlive the fake


def wait_for_refresh():
    for t in threading.enumerate():
        if getattr(t, "function", None) is audio._refresh_when_idle:
            t.join(2)


def test_mac_uses_the_microphone_that_is_there_now(pa, monkeypatch):
    monkeypatch.setattr(audio, "IS_MAC", True)
    r = audio.Recorder()
    for device in ("headphones", "built-in"):
        pa.plugged = device
        r.start()
        assert pa.streams[-1].device == device
        r.stop()


@pytest.mark.parametrize("mac", [True, False])
def test_a_vanished_microphone_is_replaced_at_once(pa, monkeypatch, mac):
    monkeypatch.setattr(audio, "IS_MAC", mac)
    pa.plugged = "built-in after the headphones left"
    r = audio.Recorder()
    r.start()
    assert r.recording and pa.streams[-1].device == pa.plugged
    r.stop()
    wait_for_refresh()
    assert pa.open == audio._streams == 0


def test_windows_refreshes_after_a_recording_not_before(pa, monkeypatch):
    monkeypatch.setattr(audio, "IS_MAC", False)
    r = audio.Recorder()
    r.start()
    assert pa.log == []
    r.stop()
    wait_for_refresh()
    assert pa.log == ["refresh"]


def test_windows_dictation_right_after_another_does_not_wait(pa, monkeypatch):
    monkeypatch.setattr(audio, "IS_MAC", False)
    monkeypatch.setattr(audio, "_REFRESH_IDLE_S", 0.3)
    refreshing = threading.Event()
    monkeypatch.setattr(pa, "_terminate", refreshing.set)
    r = audio.Recorder()
    for _ in range(3):
        r.start()
        r.stop()
        assert not refreshing.wait(0.05)
    r.start()
    assert not refreshing.wait(0.5)      # dropped, not just late
    r.stop()
    assert refreshing.wait(2)


def test_a_refresh_that_was_about_to_begin_gives_way(pa, monkeypatch):
    """The timer has fired and waits for the lock while a whole recording passes."""
    monkeypatch.setattr(audio, "IS_MAC", False)
    monkeypatch.setattr(audio, "_REFRESH_IDLE_S", 0.2)
    r = audio.Recorder()
    r.start()
    r.stop()
    late = audio._refresh_timer
    with audio._pa_lock:
        assert not late.finished.wait(0.5)      # set only after the refresh
        monkeypatch.setattr(audio, "_REFRESH_IDLE_S", 60)
        audio._drop_refresh()                   # what the next start() does
    r.start()
    r.stop()
    late.join(2)
    assert not late.is_alive() and pa.log == []
    assert audio._refresh_timer is not None     # the new recording has its own


@pytest.mark.parametrize("mac", [True, False])
def test_never_refreshed_while_another_stream_is_open(pa, monkeypatch, mac):
    monkeypatch.setattr(audio, "IS_MAC", mac)
    preflight, r = audio.Recorder(), audio.Recorder()
    preflight.start()
    pa.log.clear()
    r.start()
    preflight.cancel()
    wait_for_refresh()                   # r is still recording
    assert pa.log == []
    r.stop()
    wait_for_refresh()
    assert pa.log == ([] if mac else ["refresh"])


def test_no_refresh_begins_while_quitting(pa, monkeypatch):
    monkeypatch.setattr(audio, "IS_MAC", False)
    r = audio.Recorder()
    r.start()
    r.stop()
    timer = audio._refresh_timer
    assert timer.daemon
    audio._finish_refresh()
    timer.join(2)
    assert not timer.is_alive() and pa.log == []


def test_a_microphone_that_never_opens_is_reported_and_leaves_nothing_open(pa, monkeypatch):
    def refuse(self):
        raise RuntimeError("refused")

    monkeypatch.setattr(pa.InputStream, "start", refuse)
    r = audio.Recorder()
    with pytest.raises(RuntimeError, match="refused"):
        r.start()
    assert not r.recording and pa.open == audio._streams == 0
    assert pa._initialized == 1


@pytest.mark.parametrize("mac", [True, False])
def test_a_failed_refresh_is_made_up_for_later(pa, monkeypatch, mac):
    monkeypatch.setattr(audio, "IS_MAC", mac)
    initialize = pa._initialize
    pa._initialize = lambda: (_ for _ in ()).throw(RuntimeError("busy"))
    with audio._pa_lock:
        audio._refresh_devices()
    assert pa._initialized == 0
    pa._initialize = initialize
    r = audio.Recorder()
    r.start()
    assert r.recording and pa._initialized == 1


def test_captured_seconds(pa):
    r = audio.Recorder(FlowConfig(max_recording_s=1.0))
    assert r.captured_s == 0.0
    r.start()
    block = np.ones((RATE // 4, 1), np.float32)
    r._callback(block, block.size, None, None)
    assert r.captured_s == 0.25
    for _ in range(5):
        r._callback(block, block.size, None, None)
    assert r.captured_s == 1.0           # reaches the limit, so it can be compared with it
    assert r.stop().size == RATE and r.captured_s == 0.0
