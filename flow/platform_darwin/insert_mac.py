"""macOS insert: clipboard + synthesized Cmd-V (moved from flow/insert.py, W1).

Strategy: save the current clipboard with everything on it (text, pictures,
files), put the new text there, synthesize Cmd-V with a Quartz CGEvent, then
restore the previous clipboard after a short delay.

If the process has no Accessibility permission (CGEvent posting would be
silently ignored), we do NOT fake success: the text is left on the
clipboard and the user is told to press Cmd-V themselves.
"""

from __future__ import annotations

import functools
import os
import re
import subprocess
import threading
import time
from typing import Any, Callable, NamedTuple

import objc
import Quartz

from ..config import DEFAULT, FlowConfig
from ..focus import _TEXT_ROLES
from .user_input_mac import KVK_ANSI_V, OWN_EVENT_TAG, seconds_since_input  # noqa: F401


# pbcopy/pbpaste interpret their bytes per the process LOCALE (LC_CTYPE), not
# UTF-8 unconditionally. If the app is launched in a non-UTF-8 locale (C/POSIX,
# or a bogus value like LANG=bg), pbcopy stores UTF-8 bytes AS MacRoman →
# Cyrillic becomes mojibake ("Проба" → "–ü—Ä–æ–±–∞"). Force a UTF-8 locale and
# pass/read explicit UTF-8 bytes so insertion is encoding-safe in ANY env.
_UTF8_ENV = {**os.environ, "LC_ALL": "en_US.UTF-8", "LC_CTYPE": "en_US.UTF-8"}


# 10 s, not 5: a Remote Desktop / "Windows App" session redirects the clipboard
# over the network, so pbpaste/pbcopy can be slow. Reading the old clipboard is
# best-effort — a timeout there must NEVER crash the dictation (it did: pbpaste
# TimeoutExpired propagated to the worker as "Грешка при обработка").
_CLIP_TIMEOUT = 10


# One at a time: the background retry of an undelivered text (flow/undelivered.py)
# must not get between the text of a dictation and its Cmd-V.
_clipboard_in_use = threading.RLock()


def _alone_on_clipboard(fn):
    @functools.wraps(fn)
    def locked(*args, **kwargs):
        with _clipboard_in_use:
            return fn(*args, **kwargs)
    return locked


@_alone_on_clipboard
def get_clipboard() -> str:
    """Current clipboard text via pbpaste ('' if empty, non-text, or slow)."""
    try:
        proc = subprocess.run(["pbpaste"], capture_output=True, env=_UTF8_ENV,
                              timeout=_CLIP_TIMEOUT)
        return proc.stdout.decode("utf-8", "replace") if proc.returncode == 0 else ""
    except Exception:  # TimeoutExpired / OSError — old clipboard is best-effort
        return ""


@_alone_on_clipboard
def set_clipboard(text: str) -> None:
    subprocess.run(["pbcopy"], input=text.encode("utf-8"), env=_UTF8_ENV,
                   timeout=_CLIP_TIMEOUT, check=True)


# ---- the whole clipboard (paste_text) ----------------------------------------
# pbcopy/pbpaste know only plain text, so saving and restoring a copied picture
# or file needs NSPasteboard itself. Its calls have no timeout, and another app
# may have only PROMISED its data (Excel, a Remote Desktop client fetching over
# the network): asking for it blocks until that app answers. Hence _within: the
# call runs on a helper thread that is abandoned when it takes too long. A
# blocked read does not block later pasteboard calls, and gets nothing once the
# clipboard has been replaced.
_PB_TIMEOUT_S = 2.0
_PB_TEXT = "public.utf8-plain-text"
# macOS adds this one to rich text by itself and converts it on demand, which it
# does not want to do for a background thread.
_PB_DERIVED = "public.utf16-external-plain-text"
# nspasteboard.org conventions: clipboard managers skip what is marked so. The
# dictated text is there for a moment only, and it is private.
_PB_MARKS = ("org.nspasteboard.TransientType", "org.nspasteboard.ConcealedType")
_PB_ASK, _PB_DENY = 1, 3  # NSPasteboardAccessBehavior

# One item of the clipboard: its (type, data) pairs, richest first.
_Item = list[tuple[str, Any]]


def _within(seconds: float, fn: Callable[[], Any]) -> Any:
    """fn() on a helper thread; TimeoutError when it is not done in time."""
    outcome: dict[str, Any] = {}

    def run() -> None:
        try:
            with objc.autorelease_pool():
                outcome["value"] = fn()
        except BaseException as e:  # reported to the caller below
            outcome["error"] = e

    thread = threading.Thread(target=run, name="flow-pasteboard", daemon=True)
    thread.start()
    thread.join(seconds)
    if "error" in outcome:
        raise outcome["error"]
    if "value" not in outcome:
        raise TimeoutError("pasteboard")
    return outcome["value"]


def _pasteboard():
    import AppKit

    return AppKit.NSPasteboard.generalPasteboard()


def _save_clipboard() -> list[_Item]:
    """Everything on the clipboard. Best-effort: what does not arrive in time
    is left out, because a dictation must not wait for a slow app."""
    saved: list[_Item] = []

    def read() -> bool:
        pb = _pasteboard()
        if (pb.respondsToSelector_("accessBehavior")
                and pb.accessBehavior() in (_PB_ASK, _PB_DENY)):
            return False  # macOS would ask the user at every dictation
        for item in pb.pasteboardItems() or []:
            kept: _Item = []
            saved.append(kept)
            kinds = list(item.types())
            for kind in kinds:
                if kind == _PB_DERIVED and _PB_TEXT in kinds:
                    continue
                data = item.dataForType_(kind)
                if data is not None:
                    kept.append((str(kind), data))
        return True

    try:
        if not _within(_PB_TIMEOUT_S, read):
            old = get_clipboard()
            return [[(_PB_TEXT, old.encode("utf-8"))]] if old else []
    except Exception as e:
        print(f"[flow] старият клипборд е запазен само отчасти: {e!r}")
    # a copy: an abandoned read may still be adding to the lists
    return [list(kept) for kept in list(saved) if kept]


def _write_clipboard(items: list[_Item]) -> int:
    """Replace the clipboard. Returns its new change count."""
    import AppKit

    pb = _pasteboard()
    count = int(pb.clearContents())
    objects = []
    for kept in items:
        obj = AppKit.NSPasteboardItem.alloc().init()
        for kind, data in kept:
            obj.setData_forType_(data, kind)
        objects.append(obj)
    if objects and not pb.writeObjects_(objects):
        raise RuntimeError("NSPasteboard writeObjects")
    return count


def _put_for_paste(text: str) -> int:
    """Put the dictated text on the clipboard, marked as passing through.
    Returns the change count that says "still ours" (-1 = unknown). Raises
    when the clipboard does not take the text at all."""
    item: _Item = [(_PB_TEXT, text.encode("utf-8")), *((mark, b"") for mark in _PB_MARKS)]
    try:
        return _within(_PB_TIMEOUT_S, lambda: _write_clipboard([item]))
    except Exception as e:
        print(f"[flow] NSPasteboard не отговори, пробвам с pbcopy: {e!r}")
        set_clipboard(text)
        return -1


def _restore_clipboard(saved: list[_Item], ours: int) -> None:
    """Put the saved clipboard back, unless somebody copied something since."""
    def write() -> None:
        if int(_pasteboard().changeCount()) == ours:
            _write_clipboard(saved)

    try:
        _within(_PB_TIMEOUT_S, write)
    except Exception as e:  # restoring the old clipboard is best-effort
        print(f"[flow] старият клипборд не беше върнат: {e!r}")


def can_post_events() -> bool:
    """True if macOS will deliver CGEvents we post (Accessibility permission)."""
    try:
        preflight = getattr(Quartz, "CGPreflightPostEventAccess", None)
        if preflight is not None:
            return bool(preflight())
        from ApplicationServices import AXIsProcessTrusted  # fallback, older pyobjc
        return bool(AXIsProcessTrusted())
    except Exception:
        return False


KVK_COMMAND = 55   # left ⌘
KVK_CONTROL = 59   # left ⌃ (Control)


def post_key(keycode: int, key_down: bool, flags: int, char: str = "") -> None:
    """Post one key event. The flags are always explicit: a still-held
    push-to-talk key must not turn it into a shortcut."""
    event = Quartz.CGEventCreateKeyboardEvent(None, keycode, key_down)
    Quartz.CGEventSetFlags(event, flags)
    Quartz.CGEventSetIntegerValueField(event, Quartz.kCGEventSourceUserData, OWN_EVENT_TAG)
    if char:
        units = len(char.encode("utf-16-le")) // 2  # 1, or 2 for astral chars
        Quartz.CGEventKeyboardSetUnicodeString(event, units, char)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


def _post_ctrl_v(key_event_delay_s: float) -> None:
    """Synthesize a full Ctrl+V chord: ⌃ down → V down → V up → ⌃ up.

    For REMOTE sessions: the remote Windows pastes with Ctrl+V, and the RDP
    client forwards ⌃ + the V scancode straight through (⌃ is not swapped like
    ⌘, and paste is bound to the physical V position regardless of the remote
    layout's "ж"). So sending the remote's OWN paste shortcut sidesteps the
    "⌘V → remote Paste" redirect entirely — which never fired for our synthetic
    events anyway.
    """
    ctrl = Quartz.kCGEventFlagMaskControl
    steps = (
        (KVK_CONTROL, True, ctrl),   # ⌃ down
        (KVK_ANSI_V, True, ctrl),    # V down (with ⌃ held)
        (KVK_ANSI_V, False, ctrl),   # V up
        (KVK_CONTROL, False, 0),     # ⌃ up
    )
    for keycode, key_down, flags in steps:
        post_key(keycode, key_down, flags)
        time.sleep(key_event_delay_s)


def _post_cmd_v(key_event_delay_s: float) -> None:
    """Synthesize a full ⌘V chord: ⌘ down → V down → V up → ⌘ up.

    Posting V with only the Command FLAG (and no ⌘ key event) works for local
    apps, but a Remote Desktop client tracks the modifier via real key events
    and, seeing no ⌘ held, forwards a bare "V" scancode → "ж" on a Bulgarian
    remote layout. Pressing ⌘ as an explicit key makes the client recognize
    ⌘V and apply its "redirect ⌘V → remote Paste" mapping. Explicit flags keep
    a still-held push-to-talk key from turning this into ⌘⌥V.
    """
    cmd = Quartz.kCGEventFlagMaskCommand
    steps = (
        (KVK_COMMAND, True, cmd),   # ⌘ down
        (KVK_ANSI_V, True, cmd),    # V down (with ⌘ held)
        (KVK_ANSI_V, False, cmd),   # V up
        (KVK_COMMAND, False, 0),    # ⌘ up
    )
    for keycode, key_down, flags in steps:
        post_key(keycode, key_down, flags)
        time.sleep(key_event_delay_s)


# CGEventKeyboardSetUnicodeString carries at most 20 UTF-16 code units per
# keyboard event — longer strings must be streamed in chunks.
_TYPE_CHUNK_UTF16 = 20


def _utf16_chunks(text: str, limit: int = _TYPE_CHUNK_UTF16) -> list[str]:
    """Split text into pieces of ≤`limit` UTF-16 code units without splitting
    a surrogate pair (astral chars like emoji occupy two units)."""
    chunks: list[str] = []
    cur, cur_units = [], 0
    for ch in text:
        units = len(ch.encode("utf-16-le")) // 2  # 1, or 2 for astral chars
        if cur and cur_units + units > limit:
            chunks.append("".join(cur))
            cur, cur_units = [], 0
        cur.append(ch)
        cur_units += units
    if cur:
        chunks.append("".join(cur))
    return chunks


def type_text(text: str, config: FlowConfig = DEFAULT) -> str:
    """Insert `text` by TYPING it as synthetic Unicode keystrokes (the Wispr
    Flow / openless technique). Unlike clipboard+Cmd-V this crosses Remote
    Desktop / VNC boundaries: keystrokes are forwarded to the remote session
    as Unicode input, no clipboard sync required.

    ONE CHARACTER PER EVENT: macOS itself accepts up to 20 UTF-16 units per
    keyboard event, but RDP clients translate each event to a protocol input
    carrying a SINGLE unicode char — a 20-char event arrives remotely as just
    its first character (verified live: only "А" appeared). Per-char streaming
    is what pynput/Wispr do, and it works both locally and through RDP.

    Returns "typed" on success, "clipboard-only" when events can't be posted
    (no Accessibility) — the caller decides what to stage on the clipboard.
    """
    if not text:
        return "empty"
    if not can_post_events():
        return "clipboard-only"
    for ch in text:  # str iteration yields code points → surrogate pairs stay whole
        for key_down in (True, False):
            post_key(0, key_down, 0, ch)
        time.sleep(config.type_chunk_delay_s)
    return "typed"


@_alone_on_clipboard
def paste_remote(text: str, config: FlowConfig = DEFAULT) -> str:
    """Stage `text` for a Remote Desktop session; the user pastes with a
    PHYSICAL Ctrl+V.

    Copy only — DON'T synthesize a paste. Proven live: "Windows App" forwards
    our synthetic ⌘V / Ctrl+V as a bare key (ж / v / V), never as a shortcut,
    so auto-paste only prepends garbage. A physical Ctrl+V, however, is
    redirected to the remote Paste and inserts the (already-synced) text.

    The catch is the SYNC. Read out of Windows App 11.4 itself: it has NO
    pasteboard timer. It looks at the Mac pasteboard in exactly two places —
      • window RESIGNS key: if the remote clipboard has news and the Mac
        pasteboard is unchanged, it writes the remote content onto the Mac
        pasteboard; if the Mac pasteboard HAS changed it logs "updated by
        another application" and leaves that remote news PENDING;
      • window BECOMES key: if changeCount differs from the one it last saw,
        it announces the Mac pasteboard to the remote.
    So the only sequence the client is built for is the human one: switch
    away → copy elsewhere → switch back. We reproduce exactly that: deactivate
    the client, let it finish its resign work, copy the text ONLY THEN, and
    reactivate. Copying BEFORE the deactivation (what this did until 0.1.27)
    walks the client into the "updated by another application" branch — fine
    on a fresh session, but once something was copied on the remote side the
    next Ctrl+V pasted that remote content (old text, even a picture) instead
    of the dictation.

    Returns "clipboard-only" (staged), "clipboard-error" (clipboard hung) or
    "empty". Never restores the old clipboard: the remote fetch is lazy and
    may happen minutes later.
    """
    if not text:
        return "empty"
    cc0 = _pb_change_count()
    try:
        _stage_remote(text, config)
    except Exception as e:
        # A stuck/redirected clipboard (RDP) can hang pbcopy — surface it
        # instead of reporting a green "ready for Ctrl+V" that would paste
        # the previous dictation.
        print(f"[flow] клипбордът не отговори (pbcopy, remote): {e!r}")
        return "clipboard-error"
    cc1 = _pb_change_count()
    time.sleep(config.remote_clipboard_settle_s)
    # VERIFY the staged text survived: the client's resign work is async (it
    # goes through an XPC helper), so a late remote→Mac write can still land
    # on top of ours. A clobbered pasteboard is exactly "Ctrl+V pastes the
    # old content", so cycle once more.
    verified = get_clipboard() == text
    if not verified and config.remote_reactivate_nudge:
        try:
            _stage_remote(text, config)
        except Exception:
            return "clipboard-error"
        time.sleep(config.remote_clipboard_settle_s)
        verified = get_clipboard() == text
    cc2 = _pb_change_count()
    print(f"[flow] remote clipboard: changeCount {cc0}→{cc1}→{cc2} verified={verified}")
    if not verified:
        # Last write wins — at least the Mac side ends up holding the text.
        try:
            set_clipboard(text)
        except Exception:
            return "clipboard-error"
    return "clipboard-only"


def _stage_remote(text: str, config: FlowConfig) -> None:
    """Put `text` on the pasteboard — inside a focus cycle of the RDP client
    when the nudge is enabled, so the copy happens while the client is
    deactivated. Raises if the copy itself fails."""
    if not config.remote_reactivate_nudge:
        set_clipboard(text)
        return
    outcome: dict[str, object] = {}

    def stage() -> None:
        try:
            set_clipboard(text)
            outcome["ok"] = True
        except Exception as e:  # reported after the client has its focus back
            outcome["err"] = e

    _nudge_frontmost_reactivate(stage)
    if "err" in outcome:
        raise outcome["err"]  # type: ignore[misc]
    if "ok" not in outcome:
        set_clipboard(text)  # the cycle bailed out before staging


_NUDGE_POLL_S = 0.05
# After the client is deactivated: give its resign handler at least this long
# to start (it is dispatched async and writes through an XPC helper) …
_NUDGE_RESIGN_MIN_S = 0.2
# … then require the pasteboard to stay untouched this long before we copy …
_NUDGE_QUIET_S = 0.15
# … but never wait longer than this in total.
_NUDGE_RESIGN_MAX_S = 1.0
# Stay deactivated this long after the copy, so the pasteboard server has
# committed it before the client compares changeCount on activation.
_NUDGE_DWELL_S = 0.15


def _pb_change_count() -> int:
    """NSPasteboard change counter — bumps on EVERY write, ours or anyone
    else's. Logged so an external clipboard writer is visible."""
    try:
        import AppKit

        return int(AppKit.NSPasteboard.generalPasteboard().changeCount())
    except Exception:
        return -1


def _frontmost_pid() -> int:
    import AppKit

    front = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    return int(front.processIdentifier()) if front is not None else -1


def _frontmost_bundle() -> str:
    import AppKit

    front = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    return str(front.bundleIdentifier() or "") if front is not None else ""


def _wait_frontmost(pid: int, want_front: bool, timeout_s: float) -> bool:
    """Poll until `pid` is (want_front=True) / is no longer (False) the
    frontmost app. True on success, False on timeout."""
    deadline = time.monotonic() + timeout_s
    while True:
        if (_frontmost_pid() == pid) == want_front:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(_NUDGE_POLL_S)


def _wait_pasteboard_quiet() -> int:
    """Wait for the deactivated client to finish touching the Mac pasteboard
    (it may write the remote clipboard onto it). Returns how many foreign
    writes were seen — logged, because each one is a remote→Mac sync that
    would have clobbered a text staged too early."""
    start = time.monotonic()
    last = _pb_change_count()
    last_change = start
    writes = 0
    while True:
        time.sleep(0.03)
        now = time.monotonic()
        cc = _pb_change_count()
        if cc != last:
            last, last_change, writes = cc, now, writes + 1
        elapsed = now - start
        if elapsed >= _NUDGE_RESIGN_MAX_S:
            return writes
        if elapsed >= _NUDGE_RESIGN_MIN_S and now - last_change >= _NUDGE_QUIET_S:
            return writes


def _hand_focus_back(front) -> None:
    """Reactivate `front` so that its window BECOMES KEY again.

    Measured on macOS 27 with a probe app: a bare
    front.activateWithOptions_() from here makes the app active
    (NSApplicationDidBecomeActive, frontmostApplication flips back — so every
    check we log says "reactivated") but its window never gets
    NSWindowDidBecomeKey. Windows App announces the Mac clipboard ONLY from
    that notification, which is why the whole cycle looked perfect in the log
    and still synced nothing. The cooperative hand-over (yield activation,
    then activate *from* us) restores the key window within ~10 ms."""
    import AppKit

    def go() -> None:
        try:
            app = AppKit.NSApplication.sharedApplication()
            app.yieldActivationToApplication_(front)
            front.activateFromApplication_options_(
                AppKit.NSRunningApplication.currentApplication(), 0)
        except Exception:  # macOS < 14: no cooperative activation API
            front.activateWithOptions_(AppKit.NSApplicationActivateIgnoringOtherApps)

    try:
        from PyObjCTools import AppHelper

        AppHelper.callAfter(go)  # NSApp wants the main thread
    except Exception:
        go()


def _nudge_frontmost_reactivate(stage=None) -> None:
    """Take the RDP client through a REAL deactivate→reactivate cycle and run
    `stage` (the copy) in the middle — the user's "switch away, copy, switch
    back", scripted. See paste_remote for why the order matters. Best-effort:
    never raises, and `stage` is called at most once (not at all only if the
    cycle fails before reaching it — the caller then copies directly).

    Deactivation lever: activating PrivaVox ITSELF. It is an accessory app
    with no regular windows, so nothing visible happens, there is no Space
    switch, and it works on a fullscreen client (macOS silently ignores Hide
    for fullscreen apps, and RDP sessions typically run fullscreen). hide()
    stays as the windowed fallback, and every step is VERIFIED by polling the
    frontmost app instead of sleeping blind."""
    try:
        import AppKit

        front = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
        if front is None:
            return
        pid = int(front.processIdentifier())

        def self_activate() -> None:
            app = AppKit.NSApplication.sharedApplication()
            app.activateIgnoringOtherApps_(True)

        try:
            from PyObjCTools import AppHelper

            AppHelper.callAfter(self_activate)  # NSApp wants the main thread
        except Exception:
            self_activate()
        deactivated = _wait_frontmost(pid, want_front=False, timeout_s=0.8)
        if not deactivated:
            front.hide()  # windowed sessions; fullscreen ignores Hide
            deactivated = _wait_frontmost(pid, want_front=False, timeout_s=0.8)
        foreign = _wait_pasteboard_quiet() if deactivated else 0
        if stage is not None:
            stage()
        time.sleep(_NUDGE_DWELL_S)
        front.unhide()  # undo the fallback hide(); no-op otherwise
        _hand_focus_back(front)
        reactivated = _wait_frontmost(pid, want_front=True, timeout_s=1.0)
        if not reactivated:
            # Never strand the user without keyboard focus — one more try,
            # the blunt way.
            front.activateWithOptions_(AppKit.NSApplicationActivateIgnoringOtherApps)
            reactivated = _wait_frontmost(pid, want_front=True, timeout_s=1.0)
        print(f"[flow] remote nudge: deactivated={deactivated} "
              f"remote_writes={foreign} reactivated={reactivated}")
    except Exception as e:
        print(f"[flow] remote reactivate nudge failed: {e!r}")


# ---- where the user is ---------------------------------------------------------

_TARGET_AX_TIMEOUT_S = 0.1  # per call: an app that does not answer costs no more
_CARET_AX_TIMEOUT_S = 0.2
_CARET_CHARS = 48

# Terminals report the terminal's own cursor, and full-screen programs (editors,
# chat tools) draw theirs elsewhere: what is "before the caret" says nothing.
_TERMINALS = ("com.apple.Terminal", "com.googlecode.iterm2", "net.kovidgoyal.kitty",
              "io.alacritty", "org.alacritty", "com.github.wez.wezterm",
              "com.mitchellh.ghostty", "co.zeit.hyper", "dev.warp")

# The last paste did not show up in the field's text (see text_before_caret).
_paste_unseen = False


def _ax_get(element, attribute: str, timeout_s: float):
    """An AX attribute, or None on any error."""
    from ApplicationServices import (  # type: ignore
        AXUIElementCopyAttributeValue,
        AXUIElementSetMessagingTimeout,
    )

    AXUIElementSetMessagingTimeout(element, timeout_s)
    err, value = AXUIElementCopyAttributeValue(element, attribute, None)
    return value if err == 0 else None


def focused_element(timeout_s: float):
    """The focused AX element of the frontmost app, or None."""
    from ApplicationServices import AXUIElementCreateApplication  # type: ignore

    app = AXUIElementCreateApplication(_frontmost_pid())
    return _ax_get(app, "AXFocusedUIElement", timeout_s)


class Target(NamedTuple):
    """Where the user was at `at` (time.monotonic()). None = the app does not say."""

    pid: int
    window: Any = None
    title: str | None = None
    element: Any = None       # what has the keyboard focus
    field: str | None = None  # the name of that element if it is a text field
    at: float = 0.0


def front_target() -> Target | None:
    """Where the user is now: the frontmost app and, as far as it says so
    quickly, its focused window and field. None = unknown."""
    try:
        from ApplicationServices import AXUIElementCreateApplication  # type: ignore

        pid = _frontmost_pid()
        if pid < 0:
            return None
        app = AXUIElementCreateApplication(pid)

        def ask(element, attribute):
            # an app that does not answer is asked no further
            return None if element is None else _ax_get(element, attribute, _TARGET_AX_TIMEOUT_S)

        window, element = ask(app, "AXFocusedWindow"), ask(app, "AXFocusedUIElement")
        # a terminal's title is whatever the program in it says at the moment
        title = None if _frontmost_bundle().startswith(_TERMINALS) else ask(window, "AXTitle")
        field = str(ask(element, "AXDescription") or "") if _is_field(element) else None
        return Target(pid, window, title, element, field, time.monotonic())
    except Exception:
        return None


def _is_field(element) -> bool:
    """Does `element` still exist, and as a text field?"""
    return element is not None and _ax_get(
        element, "AXRole", _TARGET_AX_TIMEOUT_S) in _TEXT_ROLES


def _other_name(a: str | None, b: str | None) -> bool:
    """Do two titles name different places? Titles change by themselves:
    "(3) Inbox", "report — Edited", "Ivan is typing…". So one that only gains or
    loses words is the same, and numbers do not count."""
    words_a, words_b = ({w for w in re.findall(r"\w+", (name or "").casefold())
                         if not w.isdigit()} for name in (a, b))
    return not (words_a <= words_b or words_b <= words_a)


def same_target(a: Target | None, b: Target | None) -> bool:
    """Is `b`, where the user is now, the same place as the earlier `a`?
    Unknown counts as yes."""
    if a is None or b is None:
        return True
    if a.pid != b.pid:
        return False
    try:
        # Two windows — or one that the app has recreated meanwhile. Only when
        # both still answer are they surely different.
        if a.window is not None and b.window is not None and a.window != b.window and all(
                _ax_get(w, "AXRole", _TARGET_AX_TIMEOUT_S) is not None
                for w in (a.window, b.window)):
            return False
        # Another chat or tab in the same window. Nobody gets there without a
        # key or a click, while apps rename and rebuild things at any time.
        if seconds_since_input() > time.monotonic() - a.at:
            return True
        return not (_other_name(a.title, b.title) or _other_name(a.field, b.field)
                    # from one field to another; without a field to begin with,
                    # the user has just gone to the right one
                    or b.element is not None and a.element != b.element
                    and _is_field(a.element))
    except Exception:
        return True


def caret_context(count: int, timeout_s: float) -> tuple[str, int] | None:
    """(up to `count` characters before the caret, length of the selection) in
    the focused field. None = the app does not say, or cannot be trusted."""
    try:
        from ApplicationServices import (  # type: ignore
            AXUIElementCopyParameterizedAttributeValue,
            AXValueCreate,
            AXValueGetValue,
            kAXValueCFRangeType,
        )

        if _frontmost_bundle().startswith(_TERMINALS):
            return None
        element = focused_element(timeout_s)
        if element is None:
            return None
        selection = _ax_get(element, "AXSelectedTextRange", timeout_s)
        if selection is None:
            return None
        ok, (caret, selected) = AXValueGetValue(selection, kAXValueCFRangeType, None)
        if not ok or not 0 <= caret < 2 ** 40:  # NSNotFound is a huge number
            return None
        if caret == 0:
            return "", int(selected)
        start = max(0, caret - count)
        # only the piece we need: the field may hold a whole book
        err, before = AXUIElementCopyParameterizedAttributeValue(
            element, "AXStringForRange",
            AXValueCreate(kAXValueCFRangeType, (start, caret - start)), None)
        if err != 0 or not isinstance(before, str):
            value = _ax_get(element, "AXValue", timeout_s)
            if not isinstance(value, str):
                return None
            units = value.encode("utf-16-le", "surrogatepass")  # AX counts UTF-16
            if caret * 2 > len(units):
                return None
            before = units[start * 2:caret * 2].decode("utf-16-le", "ignore")
        return str(before), int(selected)
    except Exception:
        return None


def text_before_caret() -> str | None:
    """A few characters before the caret in the focused field; "" at its start,
    None when unknown."""
    context = caret_context(_CARET_CHARS, _CARET_AX_TIMEOUT_S)
    if context is None:
        return None
    if not context[0].strip() and _paste_unseen:
        # Terminals inside editors and some web editors take the input through
        # a hidden field that is always empty.
        return None
    return context[0]


@_alone_on_clipboard
def paste_text(text: str, config: FlowConfig = DEFAULT, target=None,
               leave: bool = True) -> str:
    """Insert `text` into the focused app.

    `target` is the front_target() the text is meant for (None = wherever the
    user is). `leave=False`: text that is not pasted is the caller's business,
    the clipboard is as before.

    Returns a status string:
      "pasted"          — Cmd-V posted, previous clipboard restored
      "clipboard-only"  — no Accessibility permission; text left on clipboard
      "clipboard-error" — the clipboard did not take the text; nothing pasted
      "other-app"       — the user is not at `target` any more; nothing pasted,
                          text left on clipboard
      "empty"           — nothing to insert
    """
    global _paste_unseen
    if not text:
        return "empty"

    if not can_post_events():
        print("[flow] Няма Accessibility права за симулиран Cmd-V.")
        print("[flow] (Разреши достъпа: System Settings -> Privacy & Security -> Accessibility.)")
        return _leave_on_clipboard(text, "clipboard-only") if leave else "clipboard-only"

    saved = _save_clipboard()
    try:
        ours = _put_for_paste(text)
    except Exception as e:
        # A stuck/redirected clipboard (RDP) can hang pbcopy — don't crash the
        # dictation; report it so the shell shows a clear message.
        print(f"[flow] клипбордът не отговори (pbcopy): {e!r}")
        return "clipboard-error"

    # As late as possible: saving a slow clipboard leaves time to switch away.
    if target is not None and not same_target(target, front_target()):
        if leave:
            return _leave_on_clipboard(text, "other-app")
        _restore_clipboard(saved, ours)
        return "other-app"

    _post_cmd_v(config.key_event_delay_s)

    # Give the focused app time to read the clipboard before restoring it.
    time.sleep(config.clipboard_restore_delay_s)
    _restore_clipboard(saved, ours)
    context = caret_context(_CARET_CHARS, _CARET_AX_TIMEOUT_S)
    _paste_unseen = context is not None and not context[0].strip()
    return "pasted"


def _leave_on_clipboard(text: str, status: str) -> str:
    """The user will paste it: a plain copy, without the passing-through marks,
    and the old clipboard is not restored."""
    try:
        set_clipboard(text)
    except Exception as e:
        print(f"[flow] клипбордът не отговори (pbcopy): {e!r}")
        return "clipboard-error"
    print("[flow] текстът е в клипборда — натисни Cmd-V")
    return status
