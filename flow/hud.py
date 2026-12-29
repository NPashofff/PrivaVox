"""On-screen dictation HUD: a floating pill at the bottom-center of the screen.

Shows the live dictation state (recording / processing / inserted) so the user
gets feedback where they're looking, not just in the menu bar. AppKit panel,
non-activating, click-through, visible over full-screen apps.

All AppKit calls are marshalled to the main thread via AppHelper.callAfter,
so show()/hide() are safe to call from any thread. Delayed hides run on the
main run loop (AppHelper.callLater — no thread per show) and carry a
generation number: every show()/hide() bumps the generation, and a scheduled
hide fires only if its generation is still current — a timer armed for an old
message can never take down a newer (possibly persistent) one.
"""

from __future__ import annotations

import math
import threading

import AppKit
from PyObjCTools import AppHelper

_H = 44.0
_MIN_W = 220.0
_EDGE_GAP = 80.0        # min horizontal air between pill and screen edges
_TEXT_PAD = 16.0        # label inset inside the pill (each side)
_LABEL_H = 20.0
_BOTTOM_MARGIN = 96.0
_LIVE_W = 640.0         # live text wraps at this pill width…
_LIVE_LINES = 3         # …and shows its last lines only
_LIVE_PAD_V = 12.0

_COLORS = {
    "white": AppKit.NSColor.whiteColor,
    "red": AppKit.NSColor.systemRedColor,
    "green": AppKit.NSColor.systemGreenColor,
    "orange": AppKit.NSColor.systemOrangeColor,
}


class HUD:
    def __init__(self) -> None:
        self._panel: AppKit.NSPanel | None = None
        self._label: AppKit.NSTextField | None = None
        self._cell_inset = 0
        self._gen = 0                       # bumped by every show()/hide()
        self._gen_lock = threading.Lock()

    # ---- main-thread internals --------------------------------------------

    def _ensure_panel(self) -> None:
        if self._panel is not None:
            return
        # placeholder rect: _place() sizes and positions it on every show
        rect = AppKit.NSMakeRect(0.0, _BOTTOM_MARGIN, _MIN_W, _H)
        style = AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel
        panel = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            rect, style, AppKit.NSBackingStoreBuffered, False
        )
        panel.setLevel_(AppKit.NSStatusWindowLevel)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(AppKit.NSColor.clearColor())
        panel.setIgnoresMouseEvents_(True)
        panel.setHidesOnDeactivate_(False)
        panel.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
        )

        content = AppKit.NSView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, _MIN_W, _H))
        content.setWantsLayer_(True)
        content.layer().setCornerRadius_(_H / 2.0)
        content.layer().setBackgroundColor_(
            AppKit.NSColor.colorWithCalibratedWhite_alpha_(0.08, 0.93).CGColor()
        )

        label = AppKit.NSTextField.labelWithString_("")
        label.setFrame_(AppKit.NSMakeRect(_TEXT_PAD, (_H - _LABEL_H) / 2.0,
                                          _MIN_W - 2 * _TEXT_PAD, _LABEL_H))
        label.setAlignment_(AppKit.NSTextAlignmentCenter)
        label.setFont_(AppKit.NSFont.systemFontOfSize_weight_(15, AppKit.NSFontWeightMedium))
        label.setTextColor_(AppKit.NSColor.whiteColor())
        label.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
        content.addSubview_(label)

        panel.setContentView_(content)
        self._panel, self._label = panel, label
        # width a text field keeps for itself around the text; it differs
        # between macOS versions (4 pt before, 8 pt on 27), so ask the field
        label.setStringValue_("X")
        self._cell_inset = math.ceil(label.cell().cellSize().width - self._measure("X"))

    def _measure(self, text: str) -> float:
        """Intrinsic single-line width of `text` in the label's font (pt)."""
        font = self._label.font() or AppKit.NSFont.systemFontOfSize_weight_(
            15, AppKit.NSFontWeightMedium)
        attr = AppKit.NSAttributedString.alloc().initWithString_attributes_(
            text, {AppKit.NSFontAttributeName: font})
        return float(attr.size().width)

    def _place(self, text: str) -> None:
        """Size the pill to `text` and bottom-center it on the CURRENT main
        screen — on every show, never cached: on multi-display setups the
        main screen (the one with keyboard focus) moves, and its frame.origin
        is non-zero in global coordinates. AppKit's y axis grows upward from
        the bottom-left, so the pill sits at y = frame.origin.y + margin.
        """
        screen = AppKit.NSScreen.mainScreen()
        if screen is None:  # pragma: no cover - headless / display asleep
            screens = AppKit.NSScreen.screens()
            if not screens:
                return
            screen = screens[0]
        frame = screen.frame()
        needed = math.ceil(self._measure(text)) + self._cell_inset + 2 * _TEXT_PAD
        w = max(_MIN_W, min(float(needed), frame.size.width - _EDGE_GAP))
        x = frame.origin.x + (frame.size.width - w) / 2.0
        y = frame.origin.y + _BOTTOM_MARGIN
        self._panel.setFrame_display_(AppKit.NSMakeRect(x, y, w, _H), True)
        self._panel.contentView().layer().setCornerRadius_(_H / 2.0)
        self._label.setMaximumNumberOfLines_(1)
        self._label.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
        self._label.setAlignment_(AppKit.NSTextAlignmentCenter)
        # the content view tracks the panel; the label needs its inset frame
        self._label.setFrame_(AppKit.NSMakeRect(_TEXT_PAD, (_H - _LABEL_H) / 2.0,
                                                w - 2 * _TEXT_PAD, _LABEL_H))

    def _apply(self, gen: int, text: str, color_name: str,
               hide_after: float | None) -> None:
        with self._gen_lock:
            if gen != self._gen:
                return  # superseded by a newer show()/hide() before drawing
        self._ensure_panel()
        self._label.setStringValue_(text)
        self._label.setTextColor_(_COLORS.get(color_name, _COLORS["white"])())
        self._place(text)
        self._panel.orderFrontRegardless()
        if hide_after is not None:
            # We are ON the main thread here (via callAfter), which is what
            # callLater needs: it arms an NSTimer on the current run loop.
            AppHelper.callLater(hide_after, self._hide_if_current, gen)

    # ---- live text (partial transcript while recording) ---------------------

    def _live_string(self, head: str, head_color: str, confirmed: str, tentative: str):
        style = AppKit.NSMutableParagraphStyle.alloc().init()
        style.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        font = AppKit.NSFont.systemFontOfSize_weight_(15, AppKit.NSFontWeightMedium)
        out = AppKit.NSMutableAttributedString.alloc().init()
        for text, color in (
                (head, _COLORS.get(head_color, _COLORS["white"])()),
                (confirmed + (" " if confirmed and tentative else ""),
                 AppKit.NSColor.whiteColor()),
                (tentative, AppKit.NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.55))):
            out.appendAttributedString_(
                AppKit.NSAttributedString.alloc().initWithString_attributes_(text, {
                    AppKit.NSFontAttributeName: font,
                    AppKit.NSForegroundColorAttributeName: color,
                    AppKit.NSParagraphStyleAttributeName: style}))
        return out

    def _fit_live(self, head: str, head_color: str, confirmed: str, tentative: str,
                  text_w: float):
        """(string, width, height) with leading words dropped until the text
        fits _LIVE_LINES — the newest words are the ones worth seeing."""
        def measure(skip: int):
            words = [(w, True) for w in confirmed.split()]
            words += [(w, False) for w in tentative.split()]
            kept = words[skip:]
            s = self._live_string(
                head + ("… " if skip else ""), head_color,
                " ".join(w for w, sure in kept if sure),
                " ".join(w for w, sure in kept if not sure))
            r = s.boundingRectWithSize_options_(
                AppKit.NSMakeSize(text_w, 10_000.0),
                AppKit.NSStringDrawingUsesLineFragmentOrigin)
            return s, math.ceil(r.size.width), math.ceil(r.size.height)

        line_h = measure(0)[0].size().height
        max_h = line_h * _LIVE_LINES + 1.0
        lo, hi = 0, len(confirmed.split()) + len(tentative.split())
        while lo < hi:  # fewest dropped words that fit
            mid = (lo + hi) // 2
            if measure(mid)[2] <= max_h:
                hi = mid
            else:
                lo = mid + 1
        return measure(lo)

    def _apply_live(self, gen: int, confirmed: str, tentative: str,
                    head: str, head_color: str) -> None:
        with self._gen_lock:
            if gen != self._gen:
                return
        self._ensure_panel()
        screen = AppKit.NSScreen.mainScreen()
        if screen is None:  # pragma: no cover - headless / display asleep
            return
        frame = screen.frame()
        text_w = min(_LIVE_W, frame.size.width - _EDGE_GAP) - 2 * _TEXT_PAD - self._cell_inset
        s, w, h = self._fit_live(head, head_color, confirmed, tentative, text_w)
        pill_w = max(_MIN_W, w + 2 * _TEXT_PAD + self._cell_inset)
        pill_h = max(_H, h + 2 * _LIVE_PAD_V)
        self._panel.setFrame_display_(AppKit.NSMakeRect(
            frame.origin.x + (frame.size.width - pill_w) / 2.0,
            frame.origin.y + _BOTTOM_MARGIN, pill_w, pill_h), True)
        self._panel.contentView().layer().setCornerRadius_(_H / 2.0)
        self._label.setMaximumNumberOfLines_(_LIVE_LINES)
        self._label.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        self._label.setAlignment_(AppKit.NSTextAlignmentLeft)
        self._label.setAttributedStringValue_(s)
        self._label.setFrame_(AppKit.NSMakeRect(
            _TEXT_PAD, (pill_h - h) / 2.0, pill_w - 2 * _TEXT_PAD, h))
        self._panel.orderFrontRegardless()

    def _hide_if_current(self, gen: int) -> None:
        with self._gen_lock:
            if gen != self._gen:
                return  # a newer message owns the panel — leave it alone
        if self._panel is not None:
            self._panel.orderOut_(None)

    def _hide_now(self) -> None:
        if self._panel is not None:
            self._panel.orderOut_(None)

    # ---- thread-safe API ---------------------------------------------------

    def show(self, text: str, color: str = "white", hide_after: float | None = None) -> None:
        with self._gen_lock:
            self._gen += 1
            gen = self._gen
        AppHelper.callAfter(self._apply, gen, text, color, hide_after)

    def show_live(self, confirmed: str, tentative: str,
                  head: str = "● ", head_color: str = "red") -> None:
        """Partial transcript: confirmed words white, still-changing ones dim."""
        with self._gen_lock:
            self._gen += 1
            gen = self._gen
        AppHelper.callAfter(self._apply_live, gen, confirmed, tentative, head, head_color)

    def hide(self) -> None:
        with self._gen_lock:
            self._gen += 1  # invalidates every scheduled hide as well
        AppHelper.callAfter(self._hide_now)
