"""Dictations that could not be inserted: the clipboard holds all of them.

Two dictations in a row may both miss their field. Copying the second one over
the first would lose the first, so they are joined, as long as the clipboard
still holds what we put there and the user has not had the time to deal with it
(settled()). When the clipboard itself refuses (another app keeps it busy), the
text waits in memory and is retried in the background.

Platform-independent: both shells use it with their own clipboard functions.
"""

from __future__ import annotations

import threading
import time
from typing import Callable


class Undelivered:
    """set_clipboard(text)  puts text on the clipboard; raises when it refuses
    is_ours()            does the clipboard still hold the last text we put there?
    on_result(ok)        a text that keep() could not place is on the clipboard
                         now (True), or was given up (False); called from the
                         retry thread
    """

    _EVERY_S = 2.0
    _FOR_S = 60.0

    def __init__(self, set_clipboard: Callable[[str], None],
                 is_ours: Callable[[], bool]) -> None:
        self.on_result: Callable[[bool], None] | None = None
        self._set_clipboard = set_clipboard
        self._is_ours = is_ours
        self._lock = threading.Lock()
        self._placed: list[str] = []  # on the clipboard, unless the user copied since
        self._held: list[str] = []    # refused so far
        self._deadline = 0.0
        self._thread: threading.Thread | None = None

    @property
    def count(self) -> int:
        """How many texts we have put on the clipboard together."""
        return len(self._placed)

    def keep(self, text: str, put: Callable[[str], None] | None = None) -> bool:
        """True = on the clipboard, after the earlier undelivered texts.
        False = the clipboard refused; the text is held and retried.
        keep("") only tries again now with whatever is held.

        put: used this time in place of set_clipboard.
        """
        with self._lock:
            if text:
                self._held.append(text)
            if self._place(put or self._set_clipboard):
                return True
            self._deadline = time.monotonic() + self._FOR_S
            if self._thread is None:
                self._thread = threading.Thread(target=self._retry, daemon=True,
                                                name="flow-undelivered")
                self._thread.start()
            return False

    def settled(self) -> None:
        """The user knows of what is on the clipboard and has gone on: the next
        text takes its place. Never waits for a clipboard that hangs."""
        if self._lock.acquire(blocking=False):
            self._placed = []
            self._lock.release()

    def clear(self) -> None:
        """Forget everything; the clipboard itself is left alone."""
        with self._lock:
            self._placed, self._held = [], []

    def _place(self, put: Callable[[str], None]) -> bool:
        if not self._held:
            return True
        try:
            texts = (self._placed if self._placed and self._is_ours() else []) + self._held
            put("\n".join(texts))
        except Exception as e:
            print(f"[flow.undelivered] клипбордът отказа: {e!r}")
            return False
        self._placed, self._held = texts, []
        return True

    def _retry(self) -> None:
        while True:
            time.sleep(self._EVERY_S)
            with self._lock:
                if not self._held:  # placed by a later keep(), or cleared
                    self._thread = None
                    return
                ok = self._place(self._set_clipboard)
                if not ok and time.monotonic() < self._deadline:
                    continue
                self._held = []
                self._thread = None
            if self.on_result is not None:
                self.on_result(ok)
            return
