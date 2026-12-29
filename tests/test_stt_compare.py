"""scripts/stt_compare.py: the scoring decides which model wins, so pin it."""
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "stt_compare", Path(__file__).resolve().parent.parent / "scripts" / "stt_compare.py")
sc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sc)


@pytest.mark.parametrize("ref, hyp, errors", [
    ("Работа за вкъщи.", "работа, за вкъщи", 0),       # case and punctuation
    ("Ъъ, добре", "добре", 0),                          # hesitation sounds
    ("Добра работа", "добра лабота", 1),                # substituted
    ("едно две три", "едно три", 1),                    # left out
    ("едно две", "едно две и три", 2),                  # made up
    ("", "Благодаря", 1),
])
def test_word_errors(ref, hyp, errors):
    assert sc.score(ref, hyp)["errors"] == errors


def test_missed_words_are_counted_by_kind():
    s = sc.score("Провери сървъра в Docker утре", "Провери сълвъра в докер утре")
    assert s["r"] == (1, 3)       # провери, сървъра, утре
    assert s["latin"] == (1, 1)


def test_an_inserted_word_does_not_shift_the_rest():
    assert sc.align(["а", "б", "в"], ["х", "а", "б", "в"]) == (1, [True] * 3)


def test_difference_is_certain_only_when_it_is_consistent():
    good = [{"errors": 0, "words": 10}] * 20
    bad = [{"errors": 2, "words": 10}] * 20
    assert sc.difference(bad, good) == (-20, -20)
    low, high = sc.difference(good, good)
    assert low == high == 0
