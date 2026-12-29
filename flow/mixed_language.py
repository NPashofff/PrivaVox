"""Keep the English words of a Bulgarian dictation in English.

BgGPT tends to translate them ("bug" → "бъг", "meeting" → "среща"). Asking it
not to in the prompt helped little, and with an example in the prompt it
copied the example instead of cleaning the dictation. So the prompt stays as it
is, and the translated words are put back here by lining up both texts.
"""

from __future__ import annotations

import difflib
import re

_GAP = 0.75          # a word that is only in one of the texts
_TRANSLATED = 0.9    # an English word against a Bulgarian one; under two gaps

_BG_NUMBER = re.compile(
    r"един|ед(на|но)|два(ма)?|две(те)?|три(те|ма)?|четири(те|ма)?|пет(те|има)?|шест(те|има)?"
    r"|седем(те)?|осем(те)?|девет(те)?|десет(те)?|сто(те)?|двеста|триста|\w+стотин"
    r"|хиляд[аи]|милион[аи]?|половина"
    r"|((\w+на|два|три|четири|пет|шест|седем|осем|девет)(десет|йсет)|(четири|шей)сет)(\w{1,3})?"
    r"|(първ|втор|трет|четвърт|пет|шест|седм|осм|девет|десет)(и|а|о|ия|ият|ата|ото|ите)")

# "I am sorry", "what I mean": nothing is taken back there.
_JUST_A_WORD = "".join(rf"(?<!\b{w} )" for w in (
    "am m im are re were theyre youre is was be feel very really so say says said"
    " please what").split())

# Said when taking back what came just before. Several are ordinary words too:
# whoever asks has to check that a correction was made.
TAKES_BACK = re.compile(
    r"\b((или не|не|чакай|всъщност|по (точно|скоро|добре)|иска[мх] да кажа|тоест|извинявай|извинете"
    r"|сори|пардон|поправка|грешка|лъжа|опа"
    r"|(or|oh) (no|wait|rather|better)|no(pe)?|not|wait|actually|scratch that|rather"
    r"|correction|oops|make (it|that)|" + _JUST_A_WORD + r"(sorry|excuse me|i meant?))( |$))+")

# Of these, the ones that are no correction unless set off by commas.
_ORDINARY = re.compile(r"no|not|wait|actually|rather|correction|make (it|that)")
_APOLOGY = re.compile(r"sorry|excuse me|i meant?")
# "sorry for the delay", "I meant to tell you": how these go on when they correct nothing
_GOES_ON = re.compile(r"(for|about|to(?! say)|if|that)\b")

_PREPOSITION = re.compile(r"в(ъв)?|с(ъс)?|на|за|от|до|към|по|при")


def core(word: str) -> str:
    return re.sub(r"^\W+|\W+$", "", word)


def _is_english(word: str) -> bool:
    """By its first letter: "deploy-нем" and "report-а" are English."""
    return re.match(r"\W*[A-Za-z]", word) is not None


def _is_bulgarian(word: str) -> bool:
    return re.match(r"\W*[А-Яа-я]", word) is not None


def is_number_word(word: str) -> bool:
    return _BG_NUMBER.fullmatch(core(word).lower()) is not None


def _cost(a: str, b: str) -> float:
    a, b = core(a).lower(), core(b).lower()
    if a == b:
        return 0.0
    if a[:1].isdigit() and is_number_word(b) or b[:1].isdigit() and is_number_word(a):
        return 0.1  # "3" written out as "три"
    if {a, b} in ({"в", "във"}, {"с", "със"}):
        return 0.1
    if _is_english(a) != _is_english(b):
        # "wait" is more likely to have been dropped than translated
        return _TRANSLATED if not TAKES_BACK.fullmatch(a) else 1.4
    if min(len(a), len(b)) < 3 and max(len(a), len(b)) > 4:
        return 2 * _GAP + 0.1  # "на" is not a "клона"
    return 0.1 + 1.6 * (1 - difflib.SequenceMatcher(None, a, b, False).ratio())


def align(raw: list[str], out: list[str],
          taken_back: frozenset[int] = frozenset()) -> list[tuple[int | None, int | None]]:
    """Pairs of positions that belong together; None = missing in that text.
    taken_back: English words of `raw` that no Bulgarian word translates."""
    table = [[j * _GAP for j in range(len(out) + 1)]]
    step: list[list[str]] = [["out"] * (len(out) + 1)]
    for i, word in enumerate(raw, 1):
        table.append([i * _GAP])
        step.append(["raw"])
        for j, other in enumerate(out, 1):
            cost = _cost(word, other)
            if i - 1 in taken_back and _is_bulgarian(other):
                cost = 2 * _GAP + 0.1
            elif taken_back and all(_PREPOSITION.fullmatch(core(w).lower()) for w in (word, other)):
                cost = min(cost, _TRANSLATED)  # "на Monday" → "в понеделник"
            best = min((table[i - 1][j - 1] + cost, "both"),
                       (table[i - 1][j] + _GAP, "raw"),
                       (table[i][j - 1] + _GAP, "out"))
            table[i].append(best[0])
            step[i].append(best[1])
    pairs: list[tuple[int | None, int | None]] = []
    i, j = len(raw), len(out)
    while i or j:
        move = step[i][j]
        i, j = i - (move != "out"), j - (move != "raw")
        pairs.append((None if move == "out" else i, None if move == "raw" else j))
    return pairs[::-1]


def _taken_back(words: list[str], dropped: set[int]) -> frozenset[int]:
    """The English words right before a correction that the cleanup carried out,
    with the words that made it: "на Tuesday, всъщност" in "на Tuesday, всъщност
    на Thursday". Corrections all in English are left to _spoken_for_good."""
    found: set[int] = set()
    said = [core(w).lower() for w in words]
    for marker in TAKES_BACK.finditer(" ".join(said)):
        first = marker.string.count(" ", 0, marker.start())
        last = first + len(marker.group().split()) - 1
        if (not dropped.issuperset(range(first, last + 1)) or not first or last + 1 == len(words)
                or marker.group().strip() == "не" and not re.search(r"\W$", words[last])):
            continue  # "header-а, не footer-а" is a contrast
        start = first
        while start and _is_english(words[start - 1]) and (
                start == first or re.search(r"\w$", words[start - 1])):
            start -= 1
        if start == first:
            continue
        if start and said[start - 1] == said[last + 1]:  # "на next Tuesday, всъщност на"
            start -= 1
        elif _is_english(words[first]):
            continue
        elif not _is_english(words[last + 1]):  # else "login page, всъщност logout page"
            start = first - 1
        found.update(range(start, last + 1))
    return frozenset(found)


def _all_translated(pairs: list[tuple[int | None, int | None]], words: list[str],
                    out: list[str], taken_back: frozenset[int]) -> bool:
    """Whether a word of `out` is left alone right where English words were
    taken for withdrawn: then it translates them."""
    for n, (i, _) in enumerate(pairs):
        if i not in taken_back or not _is_english(words[i]) or i - 1 in taken_back:
            continue
        after = next(k for k in range(i, len(words) + 1) if k not in taken_back)
        if after < len(words) and _is_english(words[after]):
            continue  # "login button, всъщност logout button"
        end = next((m for m in range(n, len(pairs)) if pairs[m][0] not in taken_back), len(pairs))
        for i2, j2 in pairs[max(n - 1, 0): n] + pairs[end: end + 1]:
            if i2 is None and not _PREPOSITION.fullmatch(core(out[j2]).lower()):
                return True
    return False


def _length(words: list[str]) -> int:
    """Without the small words that seldom have one of their own in Bulgarian."""
    return sum(core(w).lower() not in ("the", "a", "an", "is", "are", "to", "of") for w in words)


def _spoken_for_good(words: list[str], count: int, corrects: bool) -> list[str]:
    """The English words without what the speaker took back, fillers and
    repetitions: the cleanup dropped those, so they must not return with the
    words it only translated. count: how many words they became. corrects: the
    word said before them was dropped."""
    *_, marker = [None, *TAKES_BACK.finditer(" ".join(core(w).lower() for w in words))]
    if marker:
        first = marker.string.count(" ", 0, marker.start())
        last = first + len(marker.group().split()) - 1
        later = words[last + 1:]
        off_later = abs(_length(later) - count)
        off_whole = abs(_length(words) - len(marker.group().split()) - count)
        if _APOLOGY.fullmatch(marker.group().strip()):
            # "напиши sorry the server is down", "Monday, sorry, Tuesday" or
            # "it broke, sorry, we will fix it", which is safer left translated
            if first:
                goes_on = (_GOES_ON.match(" ".join(later).lower())
                           and later[0].lower() not in map(str.lower, words[:first])
                           and not any(re.search(r"\W$", words[i]) for i in (first - 1, last)))
                words = ((words if goes_on else []) if off_whole < off_later else
                         later if off_later < off_whole and not goes_on else [])
            elif corrects:
                words = later
        elif (_ORDINARY.fullmatch(marker.group().strip())
                and not any(re.search(r"\W$", words[i]) for i in (first - 1, last) if i >= 0)):
            # "the price is actually fine" or "Monday actually Tuesday"
            words = (words if off_whole < off_later or not first else
                     later if off_later < off_whole else [])
        else:
            words = later
    kept: list[str] = []
    filler = False
    for i, word in enumerate(words):
        low, following = core(word).lower(), core(" ".join(words[i + 1: i + 2])).lower()
        before = core(words[i - 1]).lower() if i else ""
        filler = (low in ("um", "umm", "uh") or (low, following) == ("you", "know")
                  or (before, low) == ("you", "know")
                  or low == "like" and (filler or word[-1] == ","))
        if not filler and (not kept or core(kept[-1]).lower() != low):
            kept.append(word)
    return kept


def _restore(sources: list[str], translated: str, corrects: bool) -> str | None:
    """The English `sources` in place of `translated`; None = better leave it."""
    targets = re.split(r"(\s+)", translated)
    count = len(targets) // 2 + 1
    if len(sources) > count:
        said, sources = sources, _spoken_for_good(sources, count, corrects)
        if not sources or len(sources) < count and len(sources) < len(said):
            return None  # cannot tell how much of it was taken back
    if len(sources) == count:  # word for word: the cleaned punctuation stays
        # but Bulgarian commas do not belong in an English phrase, only in a list
        a_list = all(w[-1] == "," for w in targets[:-1:2])
        for n, word in enumerate(sources):
            opening, closing = re.match(r"(\W*).*?(\W*)$", targets[2 * n], re.S).groups()
            if closing == "," and n + 1 < count and word[-1] != "," and not a_list:
                closing = ""
            targets[2 * n] = opening + core(word) + closing
        return "".join(targets)
    opening, closing = re.match(r"(\W*).*?(\W*)$", translated, re.S).groups()
    return opening + core(" ".join(sources)) + closing


def keep_english(raw: str, cleaned: str, known: tuple[str, ...] = ()) -> str:
    """`cleaned` with translated English words put back as they are in `raw`.

    Words the cleanup dropped stay dropped (self-corrections). known: the
    personal dictionary, whose Bulgarian spellings are deliberate.
    """
    if not re.search(r"[A-Za-z]", raw) or not re.search(r"[А-Яа-я]", raw):
        return cleaned
    words, spots = raw.split(), list(re.finditer(r"\S+", cleaned))
    deliberate = {w.lower() for term in known for w in term.split()}
    digits = any(core(w)[:1].isdigit() for w in words)

    def replaceable(j: int) -> bool:
        word = spots[j].group()
        if digits and is_number_word(word):
            return False  # stands for a number said, not for an English word
        return _is_bulgarian(word) and core(word).lower() not in deliberate

    # Neighbouring words are handled together: "two factor authentication" may
    # have become two words and "desktop" too ("работния плот"). A word only
    # the cleaned text has, right next to a translated one, is part of it.
    groups: list[tuple[list[int], list[int]]] = [([], [])]
    dropped: set[int] = set()
    short: set[int] = set()  # the words right after a "в" or "с", not "във"
    out = [s.group() for s in spots]
    pairs = align(words, out)
    taken_back = _taken_back(words, {i for i, j in pairs if i is not None and j is None})
    if taken_back:
        anew = align(words, out, taken_back)
        if _all_translated(anew, words, out, taken_back):
            taken_back = frozenset()  # "Завърших report-а, всъщност снощи"
        else:
            pairs = anew
    resumed = False  # right after words taken back
    for i, j in pairs:
        if i in taken_back and j is None:
            dropped.add(i)
            if not groups[-1][1]:
                groups.append(([], []))
            resumed = True
            continue
        if resumed and (i is not None or not all(groups[-1]) or _PREPOSITION.fullmatch(out[j])):
            groups.append(([], []))  # else the rest of a translation: "крайния срок"
            resumed = False
            if i is None and _PREPOSITION.fullmatch(out[j]):
                continue
        if i is not None and j is None:
            dropped.add(i)
        if (i is None or _is_english(words[i])) and (j is None or replaceable(j)):
            if i is not None:
                groups[-1][0].append(i)
            if j is not None:
                groups[-1][1].append(j)
        else:
            if i is not None and j is not None and core(words[i]).lower() in ("в", "с"):
                short.add(j + 1)
            groups.append(([], []))

    for sources, targets in reversed(groups):
        if not sources or not targets:
            continue  # nothing English here, or dropped and not translated
        start, end = spots[targets[0]], spots[targets[-1]]
        english = _restore([words[i] for i in sources], cleaned[start.start(): end.end()],
                           sources[0] - 1 in dropped)
        if english is None:
            continue
        before = cleaned[: start.start()].rstrip()
        if (not before or before[-1] in ".!?") and core(start.group())[:1].isupper():
            english = re.sub(r"[A-Za-z]", lambda m: m.group().upper(), english, count=1)
        head = cleaned[: start.start()]
        if targets[0] in short:  # "във вторник", but "в Tuesday"
            head = re.sub(r"(?<=\b[вс])ъ[вс](?=\s+$)", "", head, flags=re.I)
        cleaned = head + english + cleaned[end.end():]
    return cleaned
