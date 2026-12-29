"""The macOS menu bar icon and small NSMenu niceties for flow/app.py."""

from __future__ import annotations

import os
import re

import AppKit
import Foundation
import objc

from ..i18n import t

_AUTOSAVE_NAME = "PrivaVox"
# Points from the right end of the bar. New icons join at the LEFT end, which
# on a full bar (or beside a notch) means hidden behind the "«" button — the
# app would have no visible UI at all. Once the user ⌘-drags the icon, macOS
# stores their choice and that wins over this default.
_DEFAULT_POSITION = 200.0
_ICON_PT = 18.0


def _symbol(name: str, description: str = "") -> AppKit.NSImage | None:
    return AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(name, description)


def _tinted(image: AppKit.NSImage, color: AppKit.NSColor) -> AppKit.NSImage:
    """A colored (non-template) copy of a template image."""
    size = image.size()
    rect = AppKit.NSMakeRect(0, 0, size.width, size.height)
    out = AppKit.NSImage.alloc().initWithSize_(size)
    out.lockFocus()
    image.drawInRect_(rect)
    color.set()
    AppKit.NSRectFillUsingOperation(rect, AppKit.NSCompositingOperationSourceAtop)
    out.unlockFocus()
    out.setTemplate_(False)
    return out


class StatusIcon:
    """One fixed-width icon whose look follows the app state; the full status
    text is its tooltip."""

    def __init__(self, item, icon_path: str) -> None:
        Foundation.NSUserDefaults.standardUserDefaults().registerDefaults_(
            {f"NSStatusItem Preferred Position {_AUTOSAVE_NAME}": _DEFAULT_POSITION})
        item.setAutosaveName_(_AUTOSAVE_NAME)
        item.setLength_(AppKit.NSSquareStatusItemLength)
        self._button = item.button()
        self._button.setTitle_("")

        wave = None
        if os.path.exists(icon_path):
            wave = AppKit.NSImage.alloc().initWithContentsOfFile_(icon_path)
        wave = wave or _symbol("waveform", "PrivaVox")
        wave.setSize_(AppKit.NSMakeSize(_ICON_PT, _ICON_PT))
        wave.setTemplate_(True)
        warn = _symbol("exclamationmark.triangle.fill", "PrivaVox") or wave
        orange = _tinted(warn, AppKit.NSColor.systemOrangeColor())
        self._images = {
            "ready": wave,
            "warming": wave,  # drawn dimmed, see update()
            "recording": _tinted(wave, AppKit.NSColor.systemRedColor()),
            "processing": _tinted(wave, AppKit.NSColor.systemTealColor()),
            "degraded": orange,  # works, but without the AI cleanup
            "perm": orange,
            "error": orange,
        }
        self._shown: tuple[str, str] | None = None

    def update(self, state: str, text: str) -> None:
        if (state, text) == self._shown:
            return
        self._shown = (state, text)
        self._button.setImage_(self._images.get(state, self._images["ready"]))
        self._button.setAppearsDisabled_(state == "warming")
        self._button.setToolTip_(f"PrivaVox — {text}")
        self._button.setAccessibilityLabel_(f"PrivaVox — {text}")


def on_reopen(callback) -> None:
    """Call back when the user opens the already running app again (Finder,
    Spotlight) — otherwise a Dock-less app would seem not to react."""
    from rumps.rumps import NSApp as _RumpsNSApp

    def applicationShouldHandleReopen_hasVisibleWindows_(self, _sender, _flag):
        callback()
        return False

    objc.classAddMethods(_RumpsNSApp, [
        objc.selector(applicationShouldHandleReopen_hasVisibleWindows_,
                      selector=b"applicationShouldHandleReopen:hasVisibleWindows:",
                      signature=b"Z@:@Z"),
    ])


def set_symbol(menu_item, name: str) -> None:
    """Put an SF Symbol in front of a rumps menu item (skipped if unknown)."""
    image = _symbol(name)
    if image is not None:
        menu_item._menuitem.setImage_(image)


def set_subtitle(menu_item, text: str) -> None:
    """Small grey line under a rumps menu item (macOS 14.4+, else nothing)."""
    ns_item = menu_item._menuitem
    if ns_item.respondsToSelector_("setSubtitle:") and ns_item.subtitle() != text:
        ns_item.setSubtitle_(text)


def model_label(name: str) -> str:
    """Readable name for an Ollama model: the sizes for the BgGPT builds the
    installer offers, otherwise the name without registry path and ":latest"."""
    if re.fullmatch(r"todorov/bggpt(:latest)?", name):
        return t("BgGPT 4B (препоръчан)", "BgGPT 4B (recommended)")
    if "bggpt" in name.lower():
        size = re.search(r"(\d+(?:\.\d+)?)B\b", name)
        if size:
            return f"BgGPT {size.group(1)}B"
    return name.rsplit("/", 1)[-1].removesuffix(":latest")
