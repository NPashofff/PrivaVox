"""flow/undelivered.py: no dictation is lost because its field was gone."""

from __future__ import annotations

import threading
import time

import pytest

from flow.undelivered import Undelivered


class Board:
    def __init__(self):
        self.text, self.left, self.refuse = "", None, False

    def put(self, text):
        if self.refuse:
            raise RuntimeError("busy")
        self.text = self.left = text

    def is_ours(self):
        return self.text == self.left


@pytest.fixture
def board():
    return Board()


@pytest.fixture
def kept(board):
    u = Undelivered(board.put, board.is_ours)
    u._EVERY_S, u._FOR_S = 0.02, 0.2
    u.results = []
    u.done = threading.Event()
    u.on_result = lambda ok: (u.results.append(ok), u.done.set())
    yield u
    u.clear()


def test_texts_are_joined_while_the_clipboard_is_ours(board, kept):
    assert kept.keep("едно") and kept.keep("две")
    assert board.text == "едно\nдве"
    board.text = "копирано"
    assert kept.keep("три") and board.text == "три"
    kept.clear()
    assert kept.keep("четири") and board.text == "четири"


def test_a_refused_text_gets_there_later_after_the_earlier_ones(board, kept):
    kept.keep("едно")
    board.refuse = True
    assert not kept.keep("две") and not kept.keep("три")
    board.refuse = False
    assert kept.done.wait(5)
    assert board.text == "едно\nдве\nтри" and kept.results == [True]


def test_a_text_the_user_knows_of_gives_way_to_the_next(board, kept):
    kept.keep("едно")
    assert kept.keep("две") and board.text == "едно\nдве" and kept.count == 2
    kept.settled()
    assert board.text == "едно\nдве"  # it can still be pasted
    assert kept.keep("три") and board.text == "три" and kept.count == 1


def test_a_refused_text_is_not_settled(board, kept):
    board.refuse = True
    kept.keep("едно")
    kept.settled()
    board.refuse = False
    assert kept.keep("две") and board.text == "едно\nдве"


def test_settling_does_not_wait_for_a_hung_clipboard(board, kept):
    let_go = threading.Event()
    keeping = threading.Thread(target=kept.keep, args=("едно", lambda _t: let_go.wait(5)))
    keeping.start()
    start = time.monotonic()
    kept.settled()
    assert time.monotonic() - start < 1.0
    let_go.set()
    keeping.join(5)


def test_another_way_to_the_clipboard_for_one_text(board, kept):
    staged = []
    kept.keep("едно")
    assert kept.keep("две", put=lambda text: (staged.append(text), board.put(text)))
    assert staged == ["едно\nдве"]
    assert kept.keep("три") and board.text == "едно\nдве\nтри" and len(staged) == 1


def test_it_gives_up_after_a_while(board, kept):
    board.refuse = True
    start = time.monotonic()
    assert not kept.keep("едно")
    assert kept.done.wait(5) and kept.results == [False]
    assert time.monotonic() - start >= 0.2
    board.refuse = False
    assert kept.keep("две") and board.text == "две"  # the user was told about the first


def test_the_next_text_takes_the_refused_one_along(board, kept):
    board.refuse = True
    kept.keep("едно")
    board.refuse = False
    assert kept.keep("две") and board.text == "едно\nдве"
    time.sleep(0.1)
    assert kept.results == []  # keep() has already said it


def test_an_empty_text_only_tries_again(board, kept):
    assert kept.keep("") and board.text == ""
    board.refuse = True
    kept.keep("едно")
    assert not kept.keep("")
    board.refuse = False
    assert kept.keep("") and board.text == "едно"
