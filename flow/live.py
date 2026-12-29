"""Live text while dictating: partial transcripts during the recording.

While the push-to-talk key is held, LiveSession re-transcribes the audio
captured so far (~0.5 s per pass on Apple Silicon, for up to 30 s of speech)
and publishes the result. In a longer recording the beginning is transcribed
for the last time once there is enough after it, and only the rest again and
again: the final pass has to wait for the one in flight. Where the text goes
is FlowConfig.live_mode:

  "off"        nothing until release (the pre-0.1.29 behavior)
  "hud"        preview in the on-screen pill; the field gets only the final,
               cleaned text
  "field"      words are typed into the focused field as they are confirmed;
               on release they are replaced by the cleaned text
  "field-raw"  same, but there is no cleanup and no replacement: on release
               only the missing tail is added

Field modes are strictly APPEND-ONLY while the key is held. Whisper keeps
revising its last words, so a word is typed only once consecutive passes agree
on it (Agreement). Deleting is left for after the release: Option+Backspace
is "delete word", and the push-to-talk key usually IS Option.

Platform-independent: recording, decoding, typing and the HUD are injected.
"""

from __future__ import annotations

import difflib
import threading
import time
from typing import Callable, Protocol

import numpy as np

from .config import FlowConfig

LIVE_MODES = ("off", "hud", "field", "field-raw")
FIELD_MODES = ("field", "field-raw")

_POLL_S = 0.25          # pause between two partial decodes
_MIN_AUDIO_S = 1.0      # Whisper hallucinates on shorter clips
_MIN_NEW_AUDIO_S = 0.3  # not worth a decode below this much new audio
_MAX_PASS_S = 25.0      # longer audio is cut; Whisper takes 30 s in one go
_CONTEXT_S = 8.0        # at least this much is left on both sides of a cut
_GAP_S = 0.3            # a cut falls in the quietest stretch of this length
_NEXT_CUT_S = 2.0       # this far behind a cut that did not work the next is tried
_GAP_WORDS = 8          # more words missing in the field are not passed over
# align_end(), where a word that is missing or different costs 1:
_RESPELLED = 0.5         # a different one that begins alike
_JUMP, _SKIP = 4.0, 0.1  # skipping a stretch of the newer text, each word in it


def quietest(audio: np.ndarray, rate: int) -> int:
    """Sample index in the middle of the quietest _GAP_S of `audio`."""
    from .audio import _FRAME_S, frame_levels

    frames = int(round(_GAP_S / _FRAME_S))
    levels = np.convolve(frame_levels(audio, rate), np.ones(frames), "valid")
    return int((np.argmin(levels) + frames / 2) * _FRAME_S * rate)


def _norm(word: str) -> str:
    return "".join(c for c in word.lower() if c.isalnum())


def align_end(done: list[str], words: list[str]) -> int:
    """Index in `words` where the text after `done` begins."""
    return align(done, words)[0]


def align(done: list[str], words: list[str]) -> tuple[int, int]:
    """Index in `words` where the text after `done` begins, and the longest
    stretch of `words` before it that `done` does not have.

    `words` is a newer transcript of the same speech, so it may spell a few of
    the already-typed words differently, or split/merge them.

    This is the end of the cheapest word-by-word alignment (edit distance) of
    `done` with a beginning of `words`. Every word left without a counterpart
    costs something, so "и" or "да" is taken for the one at about the same
    place and not for one much further on: skipping a stretch of `words` pays
    only when several words in a row agree behind it.
    """
    a, b = [_norm(w) for w in done], [_norm(w) for w in words]
    same = 0
    while same < min(len(a), len(b)) and a[same] == b[same]:
        same += 1
    a, b = a[same:], b[same:]
    if not a or not b:
        return same, 0
    whole, start = np.array(b), np.array([w[:2] for w in b])
    at = np.arange(len(b) + 1)

    def skipped(cost, each):  # cost after skipping words up to here, and from where
        level = cost - each * at
        least = np.minimum.accumulate(level)
        return least + each * at, np.maximum.accumulate(np.where(level == least, at, 0))

    def skipping(cost, gap):
        few, few_from = skipped(cost, 1)
        many, many_from = skipped(cost, _SKIP)
        since = np.where(many + _JUMP < few, many_from, few_from)
        return np.minimum(few, many + _JUMP), np.maximum(gap[since], at - since)

    # cost[j]: of aligning the words of `a` so far with b[:j]; gap[j]: its longest skip
    cost, gap = skipping(np.append(0.0, np.full(len(b), np.inf)), 0 * at)
    for word in a:
        other = np.where(whole == word, 0.0, np.where(start == word[:2], _RESPELLED, 1.0))
        onward = np.append(np.inf, cost[:-1] + other)
        gap = np.where(onward <= cost + 1, np.append(0, gap[:-1]), gap)
        cost, gap = skipping(np.minimum(cost + 1, onward), gap)
    # of equal ones the last: words more likely changed than disappeared
    end = len(b) - int(np.argmin(cost[::-1]))
    return same + end, int(gap[end])


def left_out(expected: list[str], words: list[str]) -> list[str]:
    """The words of `expected` before the one with which `words`, a newer
    transcript of the same speech, begins; [] unless that is clear."""
    a, b = [_norm(w) for w in expected], [_norm(w) for w in words]
    first = difflib.SequenceMatcher(None, a, b, False).get_matching_blocks()[0]
    return expected[:first.a] if first.b == 0 and first.size > 1 else []


class Agreement:
    """Confirms words that `passes` consecutive transcripts agree on.

    The last `holdback` words are never confirmed: they sit at the edge of the
    audio, where the word may still be only half-spoken.
    """

    def __init__(self, passes: int = 2, holdback: int = 2) -> None:
        self._passes = passes
        self._holdback = holdback
        self._history: list[list[str]] = []
        self.committed: list[str] = []

    def feed(self, words: list[str]) -> list[str]:
        """Add a transcript; returns the newly confirmed words."""
        self._history = (self._history + [words])[-self._passes:]
        if len(self._history) < self._passes:
            return []
        agreed = 0
        for column in zip(*self._history):
            if len(set(column)) != 1:
                break
            agreed += 1
        agreed = min(agreed, len(words) - self._holdback)
        new = words[align_end(self.committed, words):max(agreed, 0)]
        self.committed += new
        return new


class FieldBackend(Protocol):
    """What FieldTyper needs from the platform (flow/platform_darwin/field_mac.py)."""

    def front_pid(self) -> int: ...
    def type(self, text: str) -> bool: ...
    def paste(self, text: str) -> bool: ...
    def backspace(self, count: int) -> None: ...
    def seconds_since_input(self, esc: bool = True) -> float: ...
    def caret_follows(self, text: str) -> bool | None: ...


class FieldTyper:
    """Types into the focused field and remembers exactly what it typed.

    Text is deleted only while everything says the caret is still right behind
    what we typed. Any doubt → nothing is deleted and the caller falls back to
    the clipboard: leftover raw text is an annoyance, eating the user's own
    text is not acceptable.
    """

    _PASTE_FROM = 40  # longer pieces are pasted at once instead of typed
    # Deleting a long dictation takes seconds, in which the user may go on to
    # something else: at most this many characters are deleted without a look.
    _DELETE_STEP = 20
    _AFTER_DELETE_S = 0.03

    def __init__(self, backend: FieldBackend) -> None:
        self._backend = backend
        self._lock = threading.Lock()
        self._pid = backend.front_pid()
        self._first_at = 0.0
        self.typed = ""
        self.lost = False  # focus left the app, or events can't be posted

    def _insert(self, text: str) -> bool:
        if not text:
            return True
        long = len(text) >= self._PASTE_FROM
        return self._backend.paste(text) if long else self._backend.type(text)

    def append(self, text: str) -> bool:
        with self._lock:
            return self._append(text)

    def _append(self, text: str) -> bool:
        if not text:
            return not self.lost
        if self.lost or self._backend.front_pid() != self._pid:
            self.lost = True
            return False
        if not self.typed:
            self._first_at = time.monotonic()
        if not self._insert(text):
            self.lost = True
            return False
        self.typed += text
        return True

    def _undisturbed(self, esc: bool = True) -> bool:
        """Has the user left the app, the mouse and the keyboard alone since we
        began typing? Otherwise the caret may be anywhere, or behind text of
        their own. esc=False: an Esc does not count."""
        if self.lost or self._backend.front_pid() != self._pid:
            return False
        return self._backend.seconds_since_input(esc) >= time.monotonic() - self._first_at

    def append_last(self, text: str) -> bool:
        """append() after the release. The user may have pressed Enter or
        started writing meanwhile: then a lone tail would land in their text."""
        with self._lock:
            if text and not self._undisturbed():
                return False
            return self._append(text)

    def replace_with(self, text: str, esc: bool = True) -> bool:
        """Turn what was typed into `text`, touching only what differs."""
        with self._lock:
            if text == self.typed:
                return True
            keep = 0
            for a, b in zip(self.typed, text):
                if a != b:
                    break
                keep += 1
            if not self._undisturbed(esc):
                return False
            if len(self.typed) > keep:
                # None = the app doesn't expose its text; the other check must do
                if self._backend.caret_follows(self.typed) is False:
                    return False
                while len(self.typed) > keep:
                    if not self._undisturbed(esc):
                        return False
                    count = min(self._DELETE_STEP, len(self.typed) - keep)
                    self._backend.backspace(count)
                    self.typed = self.typed[:-count]
                time.sleep(self._AFTER_DELETE_S)
                if not self._undisturbed(esc):
                    return False
            if not self._insert(text[keep:]):
                self.lost = True
                return False
            self.typed = text
            return True


class LiveSession:
    """One recording's worth of live text. start() → stop() → join().

    snapshot()        audio captured so far
    transcribe(audio) text, or "" when there is nothing worth showing
    show(confirmed, tentative)  preview; None = no preview
    can_type()        True: type now; False: not yet (words stay queued);
                      None: this target must not be typed into → preview
    lead_in()         text to put before the first typed word (a space after
                      the previous dictation)
    """

    def __init__(
        self,
        config: FlowConfig,
        snapshot: Callable[[], np.ndarray],
        transcribe: Callable[[np.ndarray], str],
        show: Callable[[str, str], None],
        typer: FieldTyper | None = None,
        can_type: Callable[[], bool | None] = lambda: True,
        lead_in: Callable[[], str] = lambda: "",
    ) -> None:
        self.mode = config.live_mode
        self._config = config
        self._snapshot = snapshot
        self._transcribe = transcribe
        self._show = show
        self._typer = typer
        self._can_type = can_type
        self._lead_in = lead_in
        self._agreement = Agreement(config.live_agreement_passes)
        self._typed_words = 0
        self._start = 0                # sample from which the passes begin…
        self._before: list[str] = []   # …and the words before it
        self._heard: list[str] = []    # what the last pass heard after it
        self._uncut: tuple | None = None  # those three before the last cut
        self._no_cut_before = 0
        self.gap = False               # finish(): the field lacks many words
        self._stop = threading.Event()
        self._emit_lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="flow-live", daemon=True)

    @property
    def typed(self) -> str:
        return self._typer.typed if self._typer is not None else ""

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """Signal only — called from the hotkey thread. No preview is shown
        after this returns (it would overwrite "Обработва…")."""
        self._stop.set()
        with self._emit_lock:
            pass

    def join(self, timeout: float = 5.0) -> None:
        """Wait for the pass in flight, so nothing is typed from here on."""
        if self._thread.ident is not None:
            self._thread.join(timeout)

    # ---- finishing (worker thread, after join) -----------------------------

    def finish(self, raw_text: str, final_text: str) -> bool:
        """Bring the field to its final content. False = the field could not
        be updated and `final_text` has to reach the user another way."""
        assert self._typer is not None and self._typer.typed
        lead = self._typer.typed[: len(self._typer.typed) - len(self._typer.typed.lstrip())]
        if self.mode == "field":
            return self._typer.replace_with(lead + final_text)
        words = raw_text.split()
        done = self._agreement.committed[: self._typed_words]
        end, missing = align(done, words)
        self.gap = missing > _GAP_WORDS
        if self.gap:
            return False  # only the end could be added, not what is missing before it
        rest = words[end:]
        if rest and self._typer.typed.endswith((".", "!", "?")):
            # the last pass may have dropped a full stop that is already typed
            rest[0] = rest[0][:1].upper() + rest[0][1:]
        return self._typer.append_last("".join(" " + w for w in rest))

    def undo(self) -> bool:
        """Remove everything typed (Esc, or the recording was only noise)."""
        # the Esc that cancelled the dictation is not the user editing the text
        return self._typer is None or self._typer.replace_with("", esc=False)

    # ---- live loop ----------------------------------------------------------

    def _run(self) -> None:
        from .audio import is_silence

        rate = self._config.sample_rate
        seen = 0
        settled = False
        cut_at = 0
        while not self._stop.wait(_POLL_S):
            try:
                self._type_confirmed()  # words queued behind an earlier dictation
                audio = self._snapshot()
                new = audio[seen:]
                if audio.size < _MIN_AUDIO_S * rate or new.size < _MIN_NEW_AUDIO_S * rate:
                    continue
                if settled and is_silence(new, self._config.energy_threshold):
                    continue  # a pause: another pass would say the same
                self._cut(audio)
                rest = audio[self._start:]
                if is_silence(rest, self._config.energy_threshold):
                    continue
                if self._stop.is_set():
                    return
                text = self._transcribe(rest)
                previous, seen = seen, audio.size
                if not text:
                    if self._start != cut_at and self._heard and self._uncut:
                        # Words were heard there before the cut, so it fell in
                        # a bad place: go back and look for another one.
                        self._no_cut_before = self._start + int(_NEXT_CUT_S * rate)
                        self._start, self._before, self._heard = self._uncut
                        self._uncut, settled = None, False
                    continue
                heard = text.split()
                if self._start != cut_at:
                    # Whisper may drop a word next to a cut. It was already
                    # shown, or even typed, so it stays.
                    self._before += left_out(self._heard, heard)
                    cut_at = self._start
                self._heard = heard
                words = self._before + heard
                self._agreement.feed(words)
                settled = previous > 0 and is_silence(new, self._config.energy_threshold)
                self._type_confirmed()
                self._preview(words)
            except Exception as e:
                # the live text is a convenience; the dictation itself goes on
                print(f"[flow.live] спрян за този запис: {e!r}")
                return

    def _cut(self, audio: np.ndarray) -> None:
        """Move the beginning of the next passes forward when they would get
        too long. The words before it are heard here for the last time and stay
        in front of every later transcript, so for the rest of the class it is
        still one transcript of the whole recording."""
        from .audio import is_silence

        rate, longest = self._config.sample_rate, int(_MAX_PASS_S * self._config.sample_rate)
        context = int(_CONTEXT_S * rate)
        while audio.size - self._start > longest and not self._stop.is_set():
            rest = audio[self._start:]
            first, last = max(context, self._no_cut_before - self._start), min(longest, rest.size - context)
            if last - first < rate:  # every place has been tried
                if rest.size < 2 * longest:
                    return
                first = context
            cut = first + quietest(rest[first:last], rate)
            uncut = (self._start, list(self._before), self._heard)
            if not is_silence(rest[:cut], self._config.energy_threshold):
                words = self._transcribe(rest[:cut]).split()
                if not words and rest.size < 2 * longest:
                    return  # speech that it makes out only with what follows
                end = align_end(words, self._heard)
                # it may leave out a whole stretch that the last pass has heard
                self._before += self._heard[:end] if end > len(words) + 3 else words
                self._heard = self._heard[end:]
            self._start += cut
            # not for ever: a cut in 50 s of audio stays
            self._uncut = uncut if rest.size < 2 * longest else None

    def _type_confirmed(self) -> None:
        if self._typer is None or self._stop.is_set() or self._can_type() is not True:
            return
        words = self._agreement.committed[self._typed_words:]
        if not words:
            return
        lead = " " if self._typer.typed else self._lead_in()
        if self._typer.append(lead + " ".join(words)):
            self._typed_words += len(words)

    def _preview(self, words: list[str]) -> None:
        if self._typer is not None and self._can_type() is not None and not self._typer.lost:
            return  # the field itself is the preview
        split = align_end(self._agreement.committed, words)
        with self._emit_lock:
            if not self._stop.is_set():
                self._show(" ".join(words[:split]), " ".join(words[split:]))
