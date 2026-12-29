"""Transcribe a long dictation in parts while the user is still speaking.

The accurate Whisper model needs ~2 s for 17 s of speech, all of it spent
after the key is released. Here every stretch that ends in a clear pause is
decoded as soon as the pause is heard, so only the rest is left for the end.

Whisper hears better with context, so parts are long (_MIN_PART_S) and end
only where the speaker stopped AND the text reads as a finished sentence.
Whisper closes every recording with a full stop, also in mid-sentence, so the
seconds around each cut are decoded once more to see what belongs there.
Dictations without a long enough part are decoded whole, exactly as before.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import stt
from .audio import _FRAME_S, frame_levels, has_speech
from .config import FlowConfig

_MIN_PART_S = 6.0       # shorter parts lose too much context
_PAUSE_S = 0.5          # silence that may end a part
_MIN_REST_S = 1.5       # a shorter rest is decoded together with the last part
_JOIN_BEFORE_S = 4.0    # the stretch around a cut that is checked…
_JOIN_AFTER_S = 3.0     # …for the punctuation between two parts
_SIGN_OFF_BEFORE_S = 15.0  # speech to hear a closing "Благодаря" after
_POLL_S = 0.2
_PAUSE_LEVEL = 0.12     # of the speech level; the microphone hiss stays below


def _loud(audio: np.ndarray, rate: int, floor: float, speech: np.ndarray) -> np.ndarray:
    """Per frame of `audio`: is it louder than a pause within `speech`?"""
    reference = frame_levels(speech, rate)
    if not reference.size:
        return np.zeros(0, dtype=bool)
    return frame_levels(audio, rate) >= max(floor, _PAUSE_LEVEL * float(np.percentile(reference, 90)))


def find_pause(audio: np.ndarray, rate: int, after_s: float, floor: float) -> int | None:
    """Sample index in the middle of the first _PAUSE_S of quiet that begins
    `after_s` or later, or None."""
    if audio.size < (after_s + _PAUSE_S) * rate:
        return None
    loud = _loud(audio, rate, floor, audio)
    need = int(round(_PAUSE_S / _FRAME_S))
    run = 0
    for i in range(int(after_s / _FRAME_S), loud.size):
        run = 0 if loud[i] else run + 1
        if run == need:
            return (i + 1 - need // 2) * int(_FRAME_S * rate)
    return None


def ends_sentence(text: str) -> bool:
    text = text.rstrip(" \"'“”»)")
    return text.endswith((".", "!", "?")) and not text.endswith("..")


def join(left: str, right: str, around: str) -> str:
    """`left` + `right` with the punctuation that `around`, a transcript of the
    seconds around the cut, has between them. Unchanged if it can't be found."""
    lw, rw, aw = left.split(), right.split(), around.split()
    if lw and rw and ends_sentence(left):
        keys = [stt._normalize(w) for w in aw]
        pair = [stt._normalize(lw[-1]), stt._normalize(rw[0])]
        spots = [i for i in range(len(keys) - 1) if keys[i:i + 2] == pair]
        if len(spots) == 1 and not ends_sentence(aw[spots[0]]):
            lw[-1] = lw[-1].rstrip(".!?") + ("," if aw[spots[0]].endswith(",") else "")
            rw[0] = aw[spots[0] + 1][:1] + rw[0][1:]
    return " ".join(lw + rw)


def _sign_offs(words: list[str]) -> int:
    """Index where the sign-offs that end `words` begin; len(words) if none."""
    start = len(words)
    while True:
        longer = (i for i in range(start) if stt.is_sign_off(" ".join(words[i:start])))
        first = next(longer, None)
        if first is None:
            return start
        start = first


@dataclass
class _Part:
    start: int
    end: int
    result: stt.SttResult
    around_end: str | None = None   # transcript of the seconds around `end`


class AheadTranscriber:
    """One recording: start() → stop() → finish(audio)."""

    def __init__(self, config: FlowConfig, snapshot: Callable[[], np.ndarray]) -> None:
        self._config = config
        self._snapshot = snapshot
        self._parts: list[_Part] = []
        self._broken = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="flow-ahead", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """Signal only — called from the hotkey thread."""
        self._stop.set()

    def _transcribe(self, audio: np.ndarray) -> stt.SttResult:
        # "auto": the first part decides the language of the whole dictation
        language = self._parts[0].result["language"] if self._parts else None
        return stt.transcribe(audio, language=language, config=self._config, accurate=True)

    def _has_speech(self, audio: np.ndarray, whole: np.ndarray) -> bool:
        return has_speech(
            _loud(audio, self._config.sample_rate, self._config.energy_threshold, whole))

    def _check_join(self, audio: np.ndarray) -> None:
        part, rate = self._parts[-1], self._config.sample_rate
        around = audio[max(0, part.end - int(_JOIN_BEFORE_S * rate)):
                       part.end + int(_JOIN_AFTER_S * rate)]
        # punctuation only — the fast model is good enough
        part.around_end = stt.transcribe(
            around, language=part.result["language"], config=self._config)["text"]

    def _spoken_sign_off(self, audio: np.ndarray) -> str:
        """The "Благодаря" / "Thank you" that ends the recording, or "".

        On its own Whisper says that for any noise. Right after the end of the
        last part it says so only when it was spoken, so listen to it there.
        """
        part, rate = self._parts[-1], self._config.sample_rate
        rest = audio[part.end:]
        loud = np.flatnonzero(_loud(rest, rate, self._config.energy_threshold, audio))
        frame, pad = int(_FRAME_S * rate), int(_PAUSE_S * rate)
        # without the long pause, after which Whisper would start afresh
        rest = rest[max(0, loud[0] * frame - pad):(loud[-1] + 1) * frame + pad]
        before = audio[max(part.start, part.end - int(_SIGN_OFF_BEFORE_S * rate)):part.end]
        part.around_end = self._transcribe(np.concatenate([before, rest]))["text"]
        if stt.is_hallucination(part.around_end):
            return ""  # the speech was not heard, so this proves nothing
        # the part may end with a sign-off of its own: that one is not new
        said = part.result["text"].split()
        own = stt._normalize(" ".join(said[_sign_offs(said):]))
        words = part.around_end.split()
        for i in range(1, len(words)):
            before, ending = " ".join(words[:i]), " ".join(words[i:])
            if stt.is_sign_off(ending) and stt._normalize(before).endswith(own):
                return ending
        return ""

    def _run(self) -> None:
        try:
            after_s = _MIN_PART_S
            while not self._stop.wait(_POLL_S):
                after_s = self.step(self._snapshot(), after_s)
        except Exception as e:
            self._broken = True
            print(f"[flow.ahead] спрян за този запис: {e!r}")

    def step(self, audio: np.ndarray, after_s: float) -> float:
        """Decode the next part if one is ready. Returns from which second of
        the undecoded audio the next pause counts."""
        rate = self._config.sample_rate
        start = self._parts[-1].end if self._parts else 0
        rest = audio[start:]
        if self._parts and self._parts[-1].around_end is None and rest.size >= _JOIN_AFTER_S * rate:
            self._check_join(audio)
        cut = find_pause(rest, rate, after_s, self._config.energy_threshold)
        if cut is None:
            return after_s
        if not self._has_speech(rest[:cut], audio):
            return cut / rate + _PAUSE_S
        result = self._transcribe(rest[:cut])
        if stt.is_hallucination(result["text"]) or not ends_sentence(result["text"]):
            return cut / rate + _PAUSE_S  # try again at a later pause
        self._parts.append(_Part(start, start + cut, result))
        return _MIN_PART_S

    def finish(self, audio: np.ndarray) -> stt.SttResult:
        """Transcript of the whole recording (worker thread, after stop())."""
        try:
            return self._finish(audio)
        except Exception as e:
            print(f"[flow.ahead] частите не се сглобиха, разпознавам целия запис: {e!r}")
            self._parts = []
            return self._transcribe(audio)

    def _finish(self, audio: np.ndarray) -> stt.SttResult:
        t0 = time.monotonic()
        if self._thread.ident is not None:
            self._thread.join()
        parts = self._parts
        if self._broken or not parts:
            self._parts = []
            return self._transcribe(audio)
        rate = self._config.sample_rate
        ready, first = len(parts), parts[0].result
        rest = audio[parts[-1].end:]
        tail = ""
        if self._has_speech(rest, audio):
            if rest.size < _MIN_REST_S * rate:
                rest = audio[parts.pop().start:]
            tail = self._transcribe(rest)["text"]
            if parts and stt.is_hallucination(tail):
                tail = self._spoken_sign_off(audio) if stt.is_sign_off(tail) else ""
            if parts and parts[-1].around_end is None:
                self._check_join(audio)
        else:
            rest = rest[:0]
        text = ""
        around = ""
        for part in parts:
            text = join(text, part.result["text"], around)
            around = part.around_end or ""
        if tail:
            text = join(text, tail, around)
        print(f"[flow.ahead] {ready} част(и) готови преди края, "
              f"оставаха {rest.size / rate:.1f} s")
        return stt.SttResult(
            text=text,
            language=first["language"],
            detected_language=first["detected_language"],
            detect_time_s=0.0,
            decode_time_s=time.monotonic() - t0,
        )
