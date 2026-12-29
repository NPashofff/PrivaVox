"""paste_text and the "where is the user" helpers on macOS.

The clipboard is a private NSPasteboard, no key is posted, AX is faked.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
import types

import pytest

pytest.importorskip("Quartz")  # mac-only module under test
AppKit = pytest.importorskip("AppKit")

from flow import insert  # noqa: E402
from flow.config import FlowConfig  # noqa: E402
from flow.platform_darwin import insert_mac  # noqa: E402

CFG = FlowConfig(clipboard_restore_delay_s=0.0)
TEXT = "public.utf8-plain-text"


@pytest.fixture()
def pb(monkeypatch):
    """A private pasteboard in place of the user's; `pb.pasted` is what the
    focused app would have received."""
    board = AppKit.NSPasteboard.pasteboardWithUniqueName()
    state = types.SimpleNamespace(board=board, pasted=[], after_paste=lambda: None)

    def cmd_v(_delay):
        state.pasted.append(board.stringForType_(TEXT))
        state.types = list(board.types())
        state.after_paste()

    def pbcopy(text):
        board.clearContents()
        board.setString_forType_(text, TEXT)

    monkeypatch.setattr(insert_mac, "_pasteboard", lambda: board)
    monkeypatch.setattr(insert_mac, "set_clipboard", pbcopy)
    monkeypatch.setattr(insert_mac, "get_clipboard", lambda: board.stringForType_(TEXT) or "")
    monkeypatch.setattr(insert_mac, "_post_cmd_v", cmd_v)
    monkeypatch.setattr(insert_mac, "can_post_events", lambda: True)
    monkeypatch.setattr(insert_mac, "front_target", lambda: insert_mac.Target(1))
    monkeypatch.setattr(insert_mac, "caret_context", lambda *_: None)
    monkeypatch.setattr(insert_mac, "_paste_unseen", False)
    yield state
    board.releaseGlobally()


def _fill(board, *items):
    objects = []
    for pairs in items:
        obj = AppKit.NSPasteboardItem.alloc().init()
        for kind, data in pairs:
            obj.setData_forType_(data, kind)
        objects.append(obj)
    board.clearContents()
    assert board.writeObjects_(objects)


def _content(board):
    """The items as {type: data}: macOS moves unknown types to the end."""
    return [{str(t): bytes(i.dataForType_(t)) for t in i.types()
             if t != insert_mac._PB_DERIVED}
            for i in board.pasteboardItems() or []]


# ---- finding 6: the clipboard comes back whole ----------------------------------

def test_picture_files_and_rich_text_survive_a_dictation(pb):
    items = ([("public.png", b"\x89PNG picture")],
             [("public.file-url", b"file:///tmp/a.txt"), (TEXT, b"a.txt")],
             [("public.rtf", b"{\\rtf1 x}"), ("com.example.own", b"\x00\x01"), (TEXT, b"x")])
    _fill(pb.board, *items)
    assert insert_mac.paste_text("проба", CFG) == "pasted"
    assert pb.pasted == ["проба"]
    assert _content(pb.board) == [dict(i) for i in items]


def test_dictated_text_is_marked_as_passing_through(pb):
    insert_mac.paste_text("проба", CFG)
    assert {"org.nspasteboard.TransientType", "org.nspasteboard.ConcealedType"} <= set(pb.types)
    assert not pb.board.types()  # it was empty, and is empty again


def test_something_copied_meanwhile_is_not_overwritten(pb):
    _fill(pb.board, [(TEXT, "старо".encode())])
    pb.after_paste = lambda: _fill(pb.board, [(TEXT, "ново".encode())])
    assert insert_mac.paste_text("проба", CFG) == "pasted"
    assert pb.board.stringForType_(TEXT) == "ново"


def test_promised_data_that_never_comes_does_not_hold_the_dictation(pb, monkeypatch):
    """Another app has promised one of the types and does not deliver it."""
    owner = subprocess.Popen([sys.executable, "-c", """
import sys, time, AppKit, Foundation, objc
class Slow(Foundation.NSObject, protocols=[objc.protocolNamed("NSPasteboardItemDataProvider")]):
    def pasteboard_item_provideDataForType_(self, pb, item, kind):
        time.sleep(30)
board = AppKit.NSPasteboard.pasteboardWithName_(sys.argv[1])
board.clearContents()
item, slow = AppKit.NSPasteboardItem.alloc().init(), Slow.alloc().init()
item.setData_forType_(b"ready", "public.utf8-plain-text")
item.setDataProvider_forTypes_(slow, ["com.example.slow"])
board.writeObjects_([item])
print("ok", flush=True)
Foundation.NSRunLoop.currentRunLoop().runUntilDate_(
    Foundation.NSDate.dateWithTimeIntervalSinceNow_(30))
""", pb.board.name()], stdout=subprocess.PIPE)
    try:
        assert owner.stdout.readline() == b"ok\n"
        monkeypatch.setattr(insert_mac, "_PB_TIMEOUT_S", 0.5)
        start = time.monotonic()
        assert insert_mac.paste_text("проба", CFG) == "pasted"
        assert time.monotonic() - start < 5
        assert pb.pasted == ["проба"]
        assert _content(pb.board) == [{TEXT: b"ready"}]  # what did arrive
    finally:
        owner.kill()
        owner.wait()
        owner.stdout.close()


def test_no_permission_question_at_every_dictation(monkeypatch, pb):
    """macOS set to ask before an app reads the clipboard: only pbpaste."""
    asked = types.SimpleNamespace(
        respondsToSelector_=lambda _s: True, accessBehavior=lambda: insert_mac._PB_ASK)
    monkeypatch.setattr(insert_mac, "_pasteboard", lambda: asked)
    monkeypatch.setattr(insert_mac, "get_clipboard", lambda: "старо")
    assert insert_mac._save_clipboard() == [[(TEXT, "старо".encode())]]


# ---- finding 18: a clipboard that does not answer --------------------------------

def _hung(*_):
    raise subprocess.TimeoutExpired("pbcopy", 10)


@pytest.mark.parametrize("can_post", [True, False])
def test_hung_clipboard_is_reported_as_such(pb, monkeypatch, can_post):
    monkeypatch.setattr(insert_mac, "can_post_events", lambda: can_post)
    monkeypatch.setattr(insert_mac, "_write_clipboard", _hung)
    monkeypatch.setattr(insert_mac, "set_clipboard", _hung)
    assert insert_mac.paste_text("проба", CFG) == "clipboard-error"
    assert pb.pasted == []


def test_pbcopy_steps_in_when_nspasteboard_fails(pb, monkeypatch):
    monkeypatch.setattr(insert_mac, "_write_clipboard", _hung)
    assert insert_mac.paste_text("проба", CFG) == "pasted"
    assert pb.pasted == ["проба"]


def test_without_permission_the_text_stays_on_the_clipboard(pb, monkeypatch):
    monkeypatch.setattr(insert_mac, "can_post_events", lambda: False)
    assert insert_mac.paste_text("проба", CFG) == "clipboard-only"
    assert pb.pasted == [] and pb.board.stringForType_(TEXT) == "проба"


def test_within_gives_up_and_passes_errors_on():
    release = threading.Event()
    with pytest.raises(TimeoutError):
        insert_mac._within(0.05, release.wait)
    release.set()
    with pytest.raises(subprocess.TimeoutExpired):
        insert_mac._within(5, _hung)


# ---- finding 5: the text goes where it was dictated -------------------------------

def test_nothing_is_pasted_into_another_app(pb):
    _fill(pb.board, [(TEXT, "старо".encode())])
    assert insert_mac.paste_text("проба", CFG, target=insert_mac.Target(2)) == "other-app"
    assert pb.pasted == []
    # a plain copy for the user, not marked as passing through
    assert pb.board.stringForType_(TEXT) == "проба"
    assert "org.nspasteboard.TransientType" not in pb.board.types()


def test_a_caller_with_a_clipboard_of_its_own_gets_the_old_one_back(pb, monkeypatch):
    _fill(pb.board, [(TEXT, "старо".encode())])
    elsewhere = insert_mac.Target(2)
    assert insert_mac.paste_text("проба", CFG, elsewhere, leave=False) == "other-app"
    assert pb.pasted == [] and pb.board.stringForType_(TEXT) == "старо"
    monkeypatch.setattr(insert_mac, "can_post_events", lambda: False)
    assert insert_mac.paste_text("проба", CFG, leave=False) == "clipboard-only"
    assert pb.board.stringForType_(TEXT) == "старо"


def test_nobody_changes_the_clipboard_before_cmd_v(monkeypatch):
    """The background retry of an undelivered text waits for the paste."""
    order = []
    monkeypatch.setattr(insert_mac, "can_post_events", lambda: True)
    monkeypatch.setattr(insert_mac, "_save_clipboard", lambda: [])
    monkeypatch.setattr(insert_mac, "_restore_clipboard", lambda *_: order.append("restored"))
    monkeypatch.setattr(insert_mac, "caret_context", lambda *_: None)
    monkeypatch.setattr(insert_mac, "_post_cmd_v", lambda _d: order.append("cmd-v"))
    monkeypatch.setattr(insert_mac.subprocess, "run", lambda *a, **k: order.append("retry"))
    retry = threading.Thread(target=lambda: insert_mac.set_clipboard("старо"))

    def put(_text):
        retry.start()
        time.sleep(0.1)
        return 1

    monkeypatch.setattr(insert_mac, "_put_for_paste", put)
    insert_mac.paste_text("проба", CFG)
    retry.join(5)
    assert order == ["cmd-v", "restored", "retry"]


def test_the_same_app_is_pasted_into(pb):
    assert insert_mac.paste_text("проба", CFG, target=insert_mac.Target(1, "прозорец")) == "pasted"
    assert insert_mac.paste_text("проба", CFG, target=None) == "pasted"


class FakeAX:
    """ApplicationServices with one focused field: `value`, caret at `caret`."""

    def __init__(self, monkeypatch, value="", caret=0, selected=0,
                 window="w1", alive=("w1", "w2"), string_for_range=True, bundle="com.example"):
        import ApplicationServices as real

        def get(element, attribute, _):
            if element == ("app", 7):
                found = {"AXFocusedUIElement": self.element, "AXFocusedWindow": self.window}
            elif element in self.fields:
                found = {"AXRole": "AXTextArea", "AXDescription": self.fields[element]}
            elif element == "field":
                found = {"AXValue": self.value, "AXSelectedTextRange": self.selection()}
            else:
                found = {"AXRole": "AXWindow", "AXTitle": self.title} if element in self.alive else {}
            value = found.get(attribute)
            return (0, value) if value is not None else (-25202, None)

        def param(_element, _attribute, wanted, _):
            if not self.string_for_range:
                return -25213, None
            _, (start, n) = real.AXValueGetValue(wanted, real.kAXValueCFRangeType, None)
            units = self.value.encode("utf-16-le")
            return 0, units[start * 2:(start + n) * 2].decode("utf-16-le", "ignore")

        self.value, self.caret, self.selected = value, caret, selected
        self.element, self.title, self.fields = "field", None, {}
        self.window, self.alive, self.string_for_range = window, alive, string_for_range
        self.selection = lambda: None if self.caret is None else real.AXValueCreate(
            real.kAXValueCFRangeType, (self.caret, self.selected))
        monkeypatch.setitem(sys.modules, "ApplicationServices", types.SimpleNamespace(
            AXUIElementCreateApplication=lambda pid: ("app", pid),
            AXUIElementSetMessagingTimeout=lambda *_: 0,
            AXUIElementCopyAttributeValue=get,
            AXUIElementCopyParameterizedAttributeValue=param,
            AXValueCreate=real.AXValueCreate, AXValueGetValue=real.AXValueGetValue,
            kAXValueCFRangeType=real.kAXValueCFRangeType))
        self.input_age = 0.0  # the user has just clicked
        monkeypatch.setattr(insert_mac, "seconds_since_input", lambda: self.input_age)
        monkeypatch.setattr(insert_mac, "_frontmost_pid", lambda: 7)
        monkeypatch.setattr(insert_mac, "_frontmost_bundle", lambda: bundle)
        monkeypatch.setattr(insert_mac, "_paste_unseen", False)


def test_target_is_the_app_and_its_window(monkeypatch):
    ax = FakeAX(monkeypatch)
    first = insert_mac.front_target()
    assert insert_mac.same_target(first, insert_mac.front_target())
    ax.window = "w2"
    assert not insert_mac.same_target(first, insert_mac.front_target())
    ax.alive = ("w2",)  # the app has recreated its window: still the same place
    assert insert_mac.same_target(first, insert_mac.front_target())
    ax.window = None  # the app does not say
    assert insert_mac.same_target(first, insert_mac.front_target())
    monkeypatch.setattr(insert_mac, "_frontmost_pid", lambda: 8)
    assert not insert_mac.same_target(first, insert_mac.front_target())
    monkeypatch.setattr(insert_mac, "_frontmost_pid", lambda: -1)
    assert insert_mac.front_target() is None
    assert insert_mac.same_target(first, None)


def _moved(ax, change, clicked=True):
    ax.title, ax.element = "Иван Петров – Telegram", "box"
    ax.fields = {"box": "Message to Ivan", "search": ""}
    first = insert_mac.front_target()
    assert first.field is not None
    ax.input_age = 0.0 if clicked else 1e9
    change(ax)
    return not insert_mac.same_target(first, insert_mac.front_target())


def _set(**changes):
    return lambda ax: [setattr(ax, k, v) for k, v in changes.items()]


@pytest.mark.parametrize("change", [
    _set(title="Мария – Telegram"),                              # one field for all chats
    _set(element="search"),                                      # another field
    _set(element="new", fields={"new": "Message to Maria"}),     # rebuilt for another chat
])
def test_another_chat_in_the_same_window_is_another_place(monkeypatch, change):
    assert _moved(FakeAX(monkeypatch), change)
    # but nobody has touched anything: the app did it by itself
    assert not _moved(FakeAX(monkeypatch), change, clicked=False)


@pytest.mark.parametrize("change", [
    _set(),
    _set(title="(3) Иван Петров – Telegram"),
    _set(title="● Иван Петров – Telegram"),
    _set(title="Иван Петров пише… – Telegram"),
    _set(title="Иван Петров – Telegram — Edited"),
    _set(title=None),
    _set(element="new", fields={"new": "Message to Ivan"}),      # rebuilt, same chat
    _set(element=None),                                          # the app does not say
    _set(fields={"box": "Message to Ivan (draft)"}),
])
def test_what_changes_by_itself_is_the_same_place(monkeypatch, change):
    assert not _moved(FakeAX(monkeypatch), change)


def test_going_into_a_field_only_after_the_dictation_is_fine(monkeypatch):
    ax = FakeAX(monkeypatch)
    ax.fields, ax.element = {"box": ""}, "w1"  # focus on something else
    first = insert_mac.front_target()
    ax.element = "box"
    assert first.field is None and insert_mac.same_target(first, insert_mac.front_target())


def test_the_title_of_a_terminal_says_nothing(monkeypatch):
    ax = FakeAX(monkeypatch, bundle="com.apple.Terminal")
    ax.title = "работя по задачата"
    assert insert_mac.front_target().title is None


# ---- finding 35: the text before the caret ------------------------------------------

@pytest.mark.parametrize("string_for_range", [True, False])
def test_text_before_caret(monkeypatch, string_for_range):
    ax = FakeAX(monkeypatch, "😀 Здравей. Още", caret=11, string_for_range=string_for_range)
    assert insert_mac.text_before_caret() == "😀 Здравей."  # AX counts UTF-16 units
    ax.caret = 0
    assert insert_mac.text_before_caret() == ""
    for unknown in (None, 2 ** 62):
        ax.caret = unknown
        assert insert_mac.text_before_caret() is None


def test_terminals_have_no_known_caret(monkeypatch):
    FakeAX(monkeypatch, "abc", caret=3, bundle="com.apple.Terminal")
    assert insert_mac.text_before_caret() is None


def test_field_that_hides_what_was_pasted_is_unknown(pb, monkeypatch):
    context = ("", 0)
    monkeypatch.setattr(insert_mac, "caret_context", lambda *_: context)
    assert insert_mac.text_before_caret() == ""  # an empty search box
    insert_mac.paste_text("проба", CFG)
    assert insert_mac.text_before_caret() is None  # still "empty" after a paste
    context = ("проба", 0)
    insert_mac.paste_text("проба", CFG)
    context = ("", 0)  # sent with Enter
    assert insert_mac.text_before_caret() == ""


def test_insert_exports_the_shared_api():
    for name in ("front_target", "same_target", "text_before_caret", "paste_text"):
        assert getattr(insert, name) is getattr(insert_mac, name)
