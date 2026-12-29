"""macOS backend for flow.live.FieldTyper: typing, deleting, caret safety."""

from __future__ import annotations

import dataclasses
import time

from ..config import DEFAULT, FlowConfig
from ..insert import squash
from . import insert_mac, user_input_mac

KVK_DELETE = 51  # Backspace
_KEY_GAP_S = 0.002
_AX_TIMEOUT_S = 0.5
_CHECK_CHARS = 24
# The app may still be working through the keys we have just typed.
_SETTLE_S = 0.4
_SETTLE_POLL_S = 0.05


class MacField:
    """The field the user is in when this is created, or, if that is not a text
    field, the one where typing begins."""

    def __init__(self, config: FlowConfig = DEFAULT) -> None:
        self._config = config
        # type_chunk_delay_s is tuned for Remote Desktop, which never gets here
        self._typing = dataclasses.replace(config, type_chunk_delay_s=_KEY_GAP_S)
        user_input_mac.keys.start()
        self._target = insert_mac.front_target()

    def front_pid(self) -> int:
        return insert_mac._frontmost_pid()

    def _still_there(self) -> bool:
        now = insert_mac.front_target()
        if not insert_mac.same_target(self._target, now):
            return False
        if self._target is None or (
                self._target.field is None and now is not None and now.field is not None):
            self._target = now  # from here on a click into another field counts
        return True

    def type(self, text: str) -> bool:
        if not self._still_there():
            return False
        return insert_mac.type_text(text, self._typing) == "typed"

    def paste(self, text: str) -> bool:
        # a piece of the dictation is of no use on the clipboard
        return self._still_there() and insert_mac.paste_text(text, self._config, self._target, leave=False) == "pasted"

    def backspace(self, count: int) -> None:
        for _ in range(count):
            for key_down in (True, False):
                # Explicitly no modifiers: the key may be held again for the
                # next dictation, and Option+Backspace deletes a whole word.
                insert_mac.post_key(KVK_DELETE, key_down, 0)
            time.sleep(_KEY_GAP_S)

    def seconds_since_input(self, esc: bool = True) -> float:
        """Seconds since the user's own last key press or click. esc=False: an
        Esc does not count."""
        return user_input_mac.seconds_since_input(esc)

    def caret_follows(self, text: str) -> bool | None:
        """Is the caret right behind the end of `text`? None = can't tell."""
        deadline = time.monotonic() + _SETTLE_S
        while True:
            verdict = self._caret_follows(squash(text)[-_CHECK_CHARS:])
            if verdict is not False or time.monotonic() >= deadline:
                return verdict
            time.sleep(_SETTLE_POLL_S)

    def _caret_follows(self, tail: str) -> bool | None:
        # with room for the whitespace that squash() drops
        context = insert_mac.caret_context(_CHECK_CHARS * 8, _AX_TIMEOUT_S)
        if context is not None and squash(context[0]):
            before, selected = context
            # with a selection (an inline suggestion) the first Backspace
            # would delete that instead of our text
            return not selected and squash(before).endswith(tail)
        contained = self._field_contains(tail)
        if context is None or contained is None:
            return contained
        return False  # the field has text, but the caret is at its start

    def _field_contains(self, tail: str) -> bool | None:
        """Is `tail` anywhere in the focused field? None = can't tell."""
        try:
            element = insert_mac.focused_element(_AX_TIMEOUT_S)
            if element is None:
                return None
            value = insert_mac._ax_get(element, "AXValue", _AX_TIMEOUT_S)
        except Exception:
            return None
        if not isinstance(value, str) or not value.strip():
            return None
        return tail in squash(value)
