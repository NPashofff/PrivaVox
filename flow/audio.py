"""Microphone recording (sounddevice) and energy helpers."""

from __future__ import annotations

import atexit
import threading
import time

import numpy as np
import sounddevice as sd

from .config import DEFAULT, FlowConfig
from .platform_impl import IS_MAC


def rms(audio: np.ndarray) -> float:
    """Root-mean-square energy of a float32 audio buffer (full scale = 1.0)."""
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


_FRAME_S = 0.03
_MIN_RUN = 3        # frames; a click or a key stroke fills one or two
_MIN_SPEECH = 5     # frames (0.15 s): shorter than the shortest word


def frame_levels(audio: np.ndarray, rate: int = DEFAULT.sample_rate) -> np.ndarray:
    """RMS of every whole 30 ms frame."""
    size = int(_FRAME_S * rate)
    n = audio.size // size
    return np.sqrt(np.mean(np.square(audio[: n * size].reshape(n, size)), axis=1))


def has_speech(loud: np.ndarray) -> bool:
    """Do the frames marked loud add up to a word, not counting clicks?"""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], loud.astype(np.int8), [0]))))
    runs = edges[1::2] - edges[::2]
    return int(runs[runs >= _MIN_RUN].sum()) >= _MIN_SPEECH


def is_silence(audio: np.ndarray, threshold: float = DEFAULT.energy_threshold,
               rate: int = DEFAULT.sample_rate) -> bool:
    """True if no part of the buffer is loud enough to be speech.

    Not the overall RMS: a long pause would pull a quiet dictation below the
    threshold.
    """
    return not has_speech(frame_levels(audio, rate) >= threshold)


# --- PortAudio's device list --------------------------------------------------
#
# PortAudio reads the devices once, when it is initialized: headphones that
# come or go later are noticed only after a restart of the library, and that
# kills every open stream. So it happens only while none is open or opening.
#
# It takes ~1 ms on macOS, so there it precedes every recording. Windows asks
# every audio system in turn, and a recording would have to wait for that: there
# it follows the recordings, once the microphone has been idle for a while.

_REFRESH_IDLE_S = 5.0  # longer than the pause between two dictations in a row

_pa_lock = threading.Lock()
_streams = 0  # open or being opened, by any Recorder
_refresh_timer: threading.Timer | None = None  # only while _streams == 0


def _refresh_devices() -> None:
    """Call with _pa_lock held and no streams."""
    try:
        if sd._initialized:  # not after a failed attempt
            sd._terminate()
        sd._initialize()
    except Exception as e:
        print(f"[flow.audio] could not refresh the devices: {e!r}")


def _drop_refresh() -> None:
    """Call with _pa_lock held."""
    global _refresh_timer
    if _refresh_timer is not None:
        _refresh_timer.cancel()
        _refresh_timer = None


def _claim_stream(refresh: bool) -> None:
    global _streams
    with _pa_lock:
        _drop_refresh()
        if refresh and _streams == 0:
            _refresh_devices()
        _streams += 1


def _release_stream() -> None:
    global _streams, _refresh_timer
    with _pa_lock:
        _streams -= 1
        if _streams == 0 and not IS_MAC:
            _refresh_timer = threading.Timer(_REFRESH_IDLE_S, _refresh_when_idle)
            _refresh_timer.daemon = True  # quitting does not wait for it
            _refresh_timer.start()


def _refresh_when_idle() -> None:
    global _refresh_timer
    with _pa_lock:
        # cancel() is too late for a timer that already waits for the lock
        if threading.current_thread() is _refresh_timer:
            _refresh_timer = None
            _refresh_devices()


@atexit.register  # runs before sounddevice's own handler, which ends PortAudio
def _finish_refresh() -> None:
    if _pa_lock.acquire(timeout=2.0):  # a hung driver must not block quitting
        _drop_refresh()
        _pa_lock.release()


# Recorder.stop(): how long to wait for the stream to stop ITSELF before
# falling back to an outside stop.
_STOP_WAIT_S = 1.0


class Recorder:
    """Push-to-talk microphone recorder.

    start() opens a 16 kHz mono float32 InputStream and buffers audio;
    stop() closes the stream and returns everything captured as a 1-D
    numpy array. The buffer is capped at max_recording_s (extra audio is
    dropped, not an error). Opening the stream is the point where macOS
    asks for / enforces Microphone permission.
    """

    def __init__(self, config: FlowConfig = DEFAULT) -> None:
        self.config = config
        self._stream: sd.InputStream | None = None
        self._chunks: list[np.ndarray] = []
        self._samples = 0
        self._max_samples = int(config.max_recording_s * config.sample_rate)
        self._truncated = False
        self._overflows = 0
        self.start_delay_s = 0.0
        self._stop_req = threading.Event()
        self._finished = threading.Event()
        self._lock = threading.Lock()

    @property
    def recording(self) -> bool:
        return self._stream is not None

    @property
    def truncated(self) -> bool:
        """True if the last recording hit the max-duration cap."""
        return self._truncated

    @property
    def captured_s(self) -> float:
        """Seconds captured so far in this recording; 0.0 when idle."""
        with self._lock:
            return self._samples / float(self.config.sample_rate)

    @property
    def overflows(self) -> int:
        """Callbacks that reported a status flag (input overflow = PortAudio
        DROPPED audio between callbacks). Non-zero = the transcript will have
        eaten syllables no ASR can restore — that's a capture problem, not a
        Whisper problem, and it must be visible in the log."""
        return self._overflows

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:  # CallbackFlags: input_overflow etc. — count, never ignore
            self._overflows += 1
        if self._stop_req.is_set():
            raise sd.CallbackStop  # see stop(): the stream ends itself
        with self._lock:
            if self._samples >= self._max_samples:
                self._truncated = True
                return
            chunk = indata[:, 0].copy()  # mono channel, own the memory
            self._chunks.append(chunk)
            self._samples += len(chunk)

    def start(self) -> None:
        if self._stream is not None:
            return
        with self._lock:
            self._chunks = []
            self._samples = 0
            self._truncated = False
        self._overflows = 0
        t0 = time.perf_counter()
        for last_try in (False, True):
            # on Windows only after a failure, see _REFRESH_IDLE_S
            _claim_stream(refresh=IS_MAC or last_try)
            try:
                self._stream = self._open()
                break
            except Exception as e:
                _release_stream()
                if last_try:
                    raise
                print(f"[flow.audio] microphone did not open, trying again: {e!r}")
        # Speech before the stream is live is lost (CoreAudio spin-up) — the
        # push-to-talk user starts speaking the instant they press the key,
        # so a slow open clips the first syllable. Measured, logged per take.
        self.start_delay_s = time.perf_counter() - t0

    def _open(self) -> sd.InputStream:
        # Fresh per stream: a late callback of an old stream must not see
        # (or trip) the new one's flags.
        self._stop_req = threading.Event()
        self._finished = finished = threading.Event()
        stream = sd.InputStream(
            samplerate=self.config.sample_rate,
            channels=self.config.channels,
            dtype="float32",
            callback=self._callback,
            finished_callback=finished.set,
        )
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        return stream

    def snapshot(self) -> np.ndarray:
        """Copy of the audio captured so far; the recording goes on."""
        with self._lock:
            chunks = list(self._chunks)
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks)[: self._max_samples]

    def stop(self) -> np.ndarray:
        """Stop recording and return the captured audio (may be empty)."""
        stream, self._stream = self._stream, None
        if stream is not None:
            # NEVER stream.stop() from here while audio is flowing.
            # PortAudio/CoreAudio DEADLOCK (macOS 27; reproduced standalone:
            # a plain start/stop loop hung on the 33rd cycle): an outside
            # stop takes the AudioUnit mutex and then wants the HAL one,
            # while the HAL IO thread — holding the HAL mutex — is inside
            # PortAudio's startStopCallback wanting the AudioUnit one. Both
            # hang forever and the app sits on "Записва…" until killed.
            # Instead the callback stops the stream from the IO thread itself
            # (CallbackStop → no cross-thread lock order at all; 150 cycles
            # clean), and we only close it once it reports "finished".
            self._stop_req.set()
            if not self._finished.wait(_STOP_WAIT_S):
                # No callback ran (IO never started / device vanished):
                # close() below stops from outside — the risky path, but
                # there is no IO thread racing us if nothing is flowing.
                print("[flow.audio] stream did not finish on its own — closing from outside")
            try:
                stream.close()
            finally:
                _release_stream()
        with self._lock:
            chunks, self._chunks = self._chunks, []
            self._samples = 0
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(chunks)
        return audio[: self._max_samples]

    def cancel(self) -> None:
        """Stop recording and discard everything captured."""
        self.stop()


def duration_s(audio: np.ndarray, sample_rate: int = DEFAULT.sample_rate) -> float:
    return audio.size / float(sample_rate)
