"""Insert text into the focused app: clipboard + a synthesized paste keystroke.

Platform implementations behind a stable public API (paste_text,
get_clipboard, set_clipboard, can_post_events, front_target, same_target,
text_before_caret, seconds_since_input):

  - macOS:   flow/platform_darwin/insert_mac.py — NSPasteboard/pbcopy + Quartz
             CGEvent Cmd-V, gated on the Accessibility permission.
  - Windows: flow/platform_win32/insert_win.py — ctypes clipboard + Ctrl+V
             via pynput/SendInput (no TCC gate; can_post_events() is True).
"""

from __future__ import annotations

import time
import unicodedata

from .platform_impl import IS_MAC

if IS_MAC:
    from .platform_darwin.insert_mac import (  # noqa: F401
        KVK_ANSI_V,
        _post_cmd_v,
        can_post_events,
        front_target,
        get_clipboard,
        paste_remote,
        paste_text,
        same_target,
        seconds_since_input,
        set_clipboard,
        text_before_caret,
        type_text,
    )
else:
    from .platform_win32.insert_win import (  # noqa: F401
        can_post_events,
        front_target,
        get_clipboard,
        paste_text,
        same_target,
        set_clipboard,
        text_before_caret,
    )

    def seconds_since_input(esc: bool = True) -> float | None:  # noqa: ARG001
        """None = unknown here; the win32 shell asks insert_win itself."""
        return None

    def type_text(text: str, config=None) -> str:  # noqa: ARG001
        """Direct-typing insertion is a mac-side remote-session feature for
        now; the win32 shell never produces a "remote" verdict (flow/focus.py
        is AX-based). Fall back to the clipboard contract."""
        return "clipboard-only"

    def paste_remote(text: str, config=None) -> str:  # noqa: ARG001
        """Remote-session paste is a mac-side feature (win32 dictates locally)."""
        set_clipboard(text)
        return "clipboard-only"

_LEAD_IN_WINDOW_S = 60.0  # without a readable field: still the same train of thought


def _visible(text: str) -> str:
    """`text` without the zero-width characters web editors put around it."""
    return "".join(c for c in text if unicodedata.category(c) != "Cf")


def squash(text: str) -> str:
    """`text` without any whitespace, for comparing with what a field reports:
    terminals and web editors give wrapped lines and non-breaking spaces where
    plain spaces were typed."""
    return "".join(_visible(text).split())


def lead_in(last_text: str, last_target, last_time: float) -> str:
    """What to put before a new dictation so that it does not glue to the
    previous one ("…точка.Искам"): a space, but only right behind that text.

    last_target is front_target() and last_time is time.monotonic() of the
    moment `last_text` was inserted.
    """
    if not last_text or last_text[-1].isspace():
        return ""
    before = text_before_caret()
    if before is None:
        # Enter or a click may have led to an empty line or another field; the
        # Esc that cancels a dictation does not.
        age, untouched = time.monotonic() - last_time, seconds_since_input(esc=False)
        return " " if (0 <= age <= _LEAD_IN_WINDOW_S
                       and (untouched is None or untouched >= age)
                       and same_target(last_target, front_target())) else ""
    # The text itself says whether we are behind the previous dictation; the
    # window's title or the app's opinion of its fields may have changed since.
    if not _visible(before) or _visible(before)[-1].isspace():
        return ""
    ours, there = squash(last_text), squash(before)
    n = min(len(ours), len(there))
    return " " if n and ours[-n:] == there[-n:] else ""


__all__ = ["paste_text", "paste_remote", "get_clipboard", "set_clipboard",
           "can_post_events", "type_text", "front_target", "same_target",
           "text_before_caret", "seconds_since_input", "lead_in", "squash"]
