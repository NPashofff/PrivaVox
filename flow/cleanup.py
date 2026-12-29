"""Transcript cleanup via a local BgGPT model served by Ollama.

Uses only the standard library (flow/local_http.py) against Ollama's OpenAI-compatible
/v1/chat/completions endpoint, temperature 0, with the whole prompt in a
single USER turn (BgGPT/Gemma chat templates are unreliable with system roles).

The prompt carries few-shot examples specifically to fix the Phase 0 bug:
BgGPT-Gemma-3-4B resolved English self-corrections ("Tuesday no wait
Wednesday" -> Wednesday) but kept BOTH values in Bulgarian. See
docs/phase0-llm.md and docs/phase1-mvp.md.

Phase 3 tuned the prompt further for the Phase 1 quality observation: long,
already-punctuated rambling dictations kept mild discourse fillers
(bg_03_rambling.wav came back verbatim, starting "Ами, значи…"). The
instruction now names the discourse fillers explicitly (including sentence
openers) with keep-when-meaningful carve-outs (значи = "means",
нали-as-question, такова = "such", like-as-verb), and a sixth few-shot
example shows a long punctuated BG rambling being cleaned. See
docs/phase3-prompt-tuning.md and tests/test_prompt_tuning.py.

Phase 3 also added the personal dictionary (flow/dictionary.py). When the
dictionary is non-empty, a short "known terms" block is appended AFTER all
few-shot examples and BEFORE the final "Now clean this transcript"
instruction — this preserves the tuned instruction/example ordering exactly
(see docs/phase3-prompt-tuning.md for what is fragile there: the long BG
example must not be last; the "нали" carve-outs; the "X не Y" boundary
example). When the dictionary is empty, the prompt is byte-identical to the
pre-Phase-3 template — see build_user_message().

Phase 3 finally added rhotacism compensation (config.speaker_rhotacism, an
optional accessibility feature, off by default): a speaker with rhotacism
cannot pronounce "р"/"r" clearly, so Whisper mis-hears р-heavy words
("отвори" -> "отволи", "report" -> "wepowt"). When the feature is enabled,
RHOTACISM_BLOCK teaches the model to restore "р"/"r" from context — and,
just as important, to leave legitimate л/в/w/l words alone. The block goes through the SAME insertion slot as the dictionary
block (before it, i.e. right after the tuned examples), carrying three of
its own example pairs; the last pair doubles as a re-anchor for the fragile
bare-"не" numeric correction (see the RHOTACISM_BLOCK comment). The tuned
template text is untouched; with the flag off the prompt is byte-identical
to the tuned prompt. See docs/phase3-rhotacism.md.
"""

from __future__ import annotations

import bisect
import difflib
import http.client
import itertools
import json
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from . import logfile
from .config import DEFAULT, FlowConfig
from .dictionary import Dictionary, build_cleanup_block, load_configured_dictionary
from .i18n import t
from .local_http import open_url
from .mixed_language import TAKES_BACK, align, is_number_word, keep_english

# --- The cleanup prompt ------------------------------------------------------
#
# Few-shot examples (2 EN + 4 BG) cover: filler removal, duplicated words,
# self-correction resolution (day-of-week and numeric, in both languages),
# question preservation, and (Phase 3) a long, already-punctuated BG rambling
# where discourse fillers are stripped but meaningful lookalikes ("което
# значи", "нали ще успееш?") survive. The examples deliberately use different
# names / days / numbers than the test fixtures so the fixtures still measure
# generalization, not memorization.
#
# Tuning notes (Phase 3, all at temperature 0 — see docs/phase3-prompt-tuning.md):
# - The long BG example must NOT be the last one: with it last, a long English
#   input came back TRANSLATED into Bulgarian. A short BG correction example
#   closes the block instead.
# - "нали" must not be listed as a strippable sentence-START filler, or a
#   leading "нали ще дойдеш…" question gets deleted wholesale; only the
#   parenthetical ", нали," between commas is safe to name.
# - The bare "X не Y" numeric correction ("шест не осем" -> осем) is
#   boundary-sensitive: it is held in place by the example "купи ъъ ами три
#   не пет ябълки" (filler directly before the number pair, mirroring real
#   dictation); stating the rule in prose instead made it WORSE.

CLEANUP_PROMPT_TEMPLATE = """\
You are a dictation cleanup tool. Rewrite the raw transcript: remove filler \
words and false starts, apply the speaker's self-corrections, fix punctuation \
and capitalization, format naturally. When the speaker corrects themselves \
("X no wait Y", "X actually Y", "X не чакай Y", "X всъщност Y", "X не Y"), \
keep ONLY the final corrected value Y — the rejected value X and the \
correction words must NOT appear in the output. Remove discourse fillers \
everywhere — even in long transcripts that already have punctuation, and even \
at the start of a sentence (English: um, uh, like, you know, I mean, well, a \
leading "So,"; Bulgarian: ъъъ, ъъ, ами, значи, такова, един вид, and a \
parenthetical ", нали," between commas). Only remove such a word when it is a \
meaningless filler: keep "значи" when it means "means" ("това значи много"), \
keep "такова" when it means "such" ("такова нещо"), keep "like" when used as \
a verb ("I would like"), and keep "нали" when it asks a real question — \
"Нали ще се видим довечера?" keeps its "нали". The output \
language must be the language of the raw transcript — never translate \
(English stays English, Bulgarian stays Bulgarian). Preserve meaning exactly. \
Never answer questions or add content. Output ONLY the cleaned text.

Examples:

Raw: um can you send me the the budget file by monday no wait actually by friday
Cleaned: Can you send me the budget file by Friday?

Raw: uh what's the address for the for the office party
Cleaned: What's the address for the office party?

Raw: ъъъ обади се ами на георги утре не чакай всъщност в петък след обяд
Cleaned: Обади се на Георги в петък след обяд.

Raw: купи ъъ ами три не пет ябълки от магазина и ги дай на елена
Cleaned: Купи пет ябълки от магазина и ги дай на Елена.

Raw: Ами, значи, ъъъ мислех да те питам дали може, нали, да преместим тренировката, защото колата ми, такова, е на сервиз до сряда, което значи, че един вид нямам как да идвам, така че хайде да я направим в събота от десет не от единайсет, нали ще успееш?
Cleaned: Мислех да те питам дали може да преместим тренировката, защото колата ми е на сервиз до сряда, което значи, че нямам как да идвам, така че хайде да я направим в събота от единайсет, нали ще успееш?

Raw: значи ами резервирай маса за в в осем не чакай всъщност за девет вечерта
Cleaned: Резервирай маса за девет вечерта.
{dictionary_block}
Now clean this transcript. Output ONLY the cleaned text, nothing else.

Raw: {transcript}
Cleaned:"""

# --- Rhotacism compensation block (Phase 3, config.speaker_rhotacism) --------
#
# Inserted through the same slot as the dictionary block (rhotacism first,
# then dictionary), i.e. after the tuned few-shot examples and before the
# final "Now clean this transcript" instruction. The tuned template text and
# example order stay byte-for-byte untouched; the block is purely additive
# and gated.
#
# The block's shape is the survivor of 8 iterations (full log in
# docs/phase3-rhotacism.md); everything below is load-bearing:
# - Placement: prepending the block's pairs BEFORE the tuned examples broke
#   the "не чакай всъщност" correction and the "So," opener stripping
#   (primacy dilution); inline-prose examples in this slot broke the "нали"
#   question guard and the rambling openers. Only this slot + real
#   Raw/Cleaned pairs kept all tuned behaviors.
# - The LAST pair re-anchors the fragile bare-"не" numeric correction
#   ("шест не осем" -> осем, held by the tuned ябълки example) which any
#   pair appended after the tuned six otherwise regresses (recency
#   dilution). It packs, in one line: fillers before the number pair (the
#   tuned anchor's surface shape), a bare-"не" correction composed with a
#   rhotacism restore ("два не тли" -> три), a legitimate л-word kept
#   (лева), and a QUESTION kept a question — with a statement pair last
#   instead, corrected questions lost their "?" and suspicious words got
#   dropped rather than restored.
# - The BG pair fixes two words AND keeps "молива" — demonstrating the
#   keep-legitimate-words rule inside the same sentence beat stating it in
#   prose (a prose "never delete words / keep questions" clause regressed
#   the "So," opener instead of helping).
# - All three pairs deliberately differ from the test fixtures
#   (tests/test_rhotacism.py) so the tests measure generalization.

RHOTACISM_BLOCK = """\
Speaker note — mild rhotacism: this speaker cannot pronounce "р"/"r" \
clearly, so an intended "р"/"r" may reach the transcript as "л" or "в" \
(Bulgarian), as "w" or "l" (English), or be dropped. If a transcribed word \
is not a real word or clearly does not fit the sentence, and restoring \
"р"/"r" in it gives a common word that fits, write the restored word. Never \
change a word that is already correct and fits the sentence — legitimate \
л/в/w/l words stay exactly as written ("молив" stays "молив", "walk" stays \
"walk").

Raw: отволи влатата и ми подай молива
Cleaned: Отвори вратата и ми подай молива.

Raw: could you wead the wepowt befowe lunch
Cleaned: Could you read the report before lunch?

Raw: ъъ имаш ли ами два не тли лева да ми дадеш
Cleaned: Имаш ли три лева да ми дадеш?"""

# --- Dictionary re-anchor pair (Phase 3 interaction fix) ----------------------
#
# A non-empty dictionary block is the LAST optional part of the prompt, and —
# like any text appended after the tuned examples — it dilutes their recency
# anchoring (side-finding of the rhotacism work; reproduced by
# tests/test_dictionary_interaction.py: the leading-"нали" question guard
# regressed in both dict-only and dict+rhotacism runs, "So," stripping in the
# combined run). This single Raw/Cleaned pair rides with the dictionary block
# (appended right after it, so it is again the final pair) and re-teaches, in
# one sentence: a leading-"нали" question kept as a question, fillers
# stripped, and the bare-"не" numeric correction boundary. It is deliberately
# NON-rhotic (must not teach р-restores when speaker_rhotacism is off) and
# differs from the tuned examples, the rhotacism pairs, and the test fixtures.
# The rhotacism-only prompt is byte-identical to its validated form — the
# anchor is added only when the dictionary block is present.

DICTIONARY_ANCHOR = """\
Raw: ъъъ нали ще минеш ами през офиса да вземеш два не четири стола
Cleaned: Нали ще минеш през офиса да вземеш четири стола?"""


@dataclass
class CleanupResult:
    text: str                       # what should be inserted
    raw_model_output: str | None    # untouched model output (None on transport error)
    used_fallback: bool             # True -> `text` is the raw transcript
    fallback_reason: str | None
    latency_s: float


class CleanupWarmupError(RuntimeError):
    """warm_up() could not run the model (server down, model missing, bad
    response); str() carries the _call_ollama error string."""


def build_user_message(
    transcript: str, dictionary: Dictionary | None = None, rhotacism: bool = False
) -> str:
    """Build the cleanup prompt. dictionary=None (default) loads
    config.dictionary_path implicitly via the caller; pass flow.dictionary.EMPTY
    explicitly for no dictionary block. An empty dictionary produces a prompt
    byte-identical to the pre-Phase-3 template (the block placeholder resolves
    to "", reconstructing the original blank line before "Now clean...").

    rhotacism: mirrors config.speaker_rhotacism (callers pass it through).
    True inserts RHOTACISM_BLOCK ahead of the dictionary block (same slot);
    the default False keeps the bare tuned prompt, byte-identical to
    pre-rhotacism."""
    parts: list[str] = []
    if rhotacism:
        parts.append(RHOTACISM_BLOCK)
    dict_block = build_cleanup_block(dictionary) if dictionary is not None else None
    if dict_block:
        parts.append(dict_block)
        # Re-anchor the tuned behaviors: the dictionary block is the last
        # optional part, so it must be followed by a final example pair
        # (see DICTIONARY_ANCHOR comment; tests/test_dictionary_interaction.py).
        parts.append(DICTIONARY_ANCHOR)
    dictionary_block = "".join("\n" + part + "\n" for part in parts)
    return CLEANUP_PROMPT_TEMPLATE.format(transcript=transcript, dictionary_block=dictionary_block)


def _answer_cap(transcript: str) -> int:
    """Most tokens an answer may take. A model stuck in a loop otherwise writes
    until its context is full, ~30 s. Over 287 texts honest answers took at
    most 0.5 token per character + 12."""
    return 64 + len(transcript) * 2 // 3


def _call_ollama(
    transcript: str, config: FlowConfig, dictionary: Dictionary | None = None
) -> tuple[str | None, str | None, float]:
    """POST to Ollama. Returns (content, error, latency_s); both content and
    error when the answer was cut off."""
    payload = {
        "model": config.ollama_model,
        "messages": [
            {
                "role": "user",
                "content": build_user_message(
                    transcript, dictionary, rhotacism=config.speaker_rhotacism
                ),
            }
        ],
        "temperature": 0,
        "stream": False,
        "keep_alive": config.ollama_keep_alive,
    }
    if _is_gemma.get(config.ollama_model):  # other models may think aloud first
        payload["max_tokens"] = _answer_cap(transcript)
    req = urllib.request.Request(
        config.ollama_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer ollama"},
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with open_url(req, timeout=config.ollama_timeout_s) as resp:
            body = resp.read().decode("utf-8")
        parsed = json.loads(body)
        choice = parsed["choices"][0]
        content = choice["message"]["content"]
        error = None
        if choice.get("finish_reason") == "length":
            error = t("AI моделът не спря да пише", "the AI model kept on writing")
        return str(content), error, time.monotonic() - t0
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode("utf-8", errors="replace")[:300]
        except Exception as body_err:
            detail = f"unreadable error body: {body_err!r}"
        return None, f"HTTP {e.code}: {detail}", time.monotonic() - t0
    except urllib.error.URLError as e:
        return None, f"URLError: {e.reason}", time.monotonic() - t0
    except (http.client.HTTPException, OSError) as e:
        # open_url only wraps request-phase errors in URLError; response-phase
        # failures leak unwrapped (socket READ timeout as bare TimeoutError,
        # Ollama restarted mid-generation as ConnectionResetError /
        # RemoteDisconnected / IncompleteRead) — same fallback for all.
        if isinstance(e, TimeoutError):
            return None, f"Timeout after {config.ollama_timeout_s}s: {e}", time.monotonic() - t0
        return None, f"Connection failed: {e!r}", time.monotonic() - t0
    except (KeyError, IndexError, TypeError, ValueError) as e:
        print(f"[flow.cleanup] bad response shape: {e!r}")
        return None, t("неразбираем отговор от Ollama",
                       "unreadable answer from Ollama"), time.monotonic() - t0


# --- Prompt cache priming ----------------------------------------------------
#
# ~1000 of the ~1020 prompt tokens are the same instruction every time, yet
# reading them took 1.1 of the 1.5 s a cleanup needs (BgGPT 4B). llama.cpp can
# resume Gemma's sliding-window cache only from a "checkpoint", which it makes
# near the end of a prompt — i.e. inside the transcript, useless next time. And
# it makes no second one within 8192 tokens, so one long dictation (prompt over
# 1024 tokens → checkpoint at token 12) disables reuse until the model reloads.
#
# So we send the instruction ALONE once: its checkpoint sits right where the
# transcripts begin and serves every later dictation (measured: 1.1 → 0.1 s).
# Outputs are unchanged; if anything here fails, cleanup is merely slower.

_GEMMA_USER_TURN = "<start_of_turn>user\n"
_CACHED_SHARE = 0.3  # a cached read takes well under this share of a full one

_prime_lock = threading.Lock()
_full_read_s: dict[str, float] = {}   # model → slowest time to read the prefix
_is_gemma: dict[str, bool] = {}
_uncacheable: set[str] = set()


def _ollama_api(path: str, payload: dict, config: FlowConfig) -> dict:
    req = urllib.request.Request(
        config.ollama_url.split("/v1/")[0] + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    with open_url(req, timeout=config.ollama_timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _read_prompt(prompt: str, config: FlowConfig) -> float:
    """Have the model read a raw prompt; returns the seconds spent reading."""
    r = _ollama_api("/api/generate", {
        "model": config.ollama_model, "prompt": prompt, "raw": True, "stream": False,
        "keep_alive": config.ollama_keep_alive,
        "options": {"temperature": 0, "num_predict": 1}}, config)
    return r.get("prompt_eval_duration", 0) / 1e9


def prompt_prefix(config: FlowConfig, dictionary: Dictionary | None = None) -> str:
    """The part of the cleanup prompt that is the same for every transcript,
    exactly as Ollama's Gemma template renders it."""
    mark = "\x00"
    message = build_user_message(mark, dictionary, rhotacism=config.speaker_rhotacism)
    return _GEMMA_USER_TURN + message[: message.index("Raw: " + mark)]


def prime(config: FlowConfig = DEFAULT) -> bool:
    """Make sure the instruction is cached. ~0.1 s when it already is.

    Never raises. False = not cached (not a Gemma model, Ollama is down, or
    another prime() is running).
    """
    if not _prime_lock.acquire(blocking=False):
        return False
    try:
        model = config.ollama_model
        if model not in _is_gemma:
            shown = _ollama_api("/api/show", {"model": model}, config)
            _is_gemma[model] = _GEMMA_USER_TURN.strip() in shown.get("template", "")
        if not _is_gemma[model] or model in _uncacheable:
            return False
        prefix = prompt_prefix(config, load_configured_dictionary(config))

        def cached() -> bool:
            took = _read_prompt(prefix, config)
            full = _full_read_s[model] = max(took, _full_read_s.get(model, 0.0))
            return took < full * _CACHED_SHARE

        # a slow first read may have just made the checkpoint: ask again
        if cached() or cached():
            return True
        # A misplaced checkpoint blocks ours (an earlier long prompt, before we
        # got here). Only a reload clears it; done at most once per model, so a
        # server that never caches cannot slow down every dictation.
        _uncacheable.add(model)
        print(f"[flow.cleanup] презареждам {model}, за да се кешира инструкцията")
        _ollama_api("/api/generate", {"model": model, "keep_alive": 0}, config)
        cached()
        if cached():
            _uncacheable.discard(model)
            return True
        return False
    except Exception as e:
        print(f"[flow.cleanup] инструкцията не се зареди предварително: {e!r}")
        return False
    finally:
        _prime_lock.release()


# --- Output guards -----------------------------------------------------------

_REFUSAL_META_PREFIXES: tuple[str, ...] = (
    # English refusal / meta / chat-wrapper openings
    "i can't", "i cannot", "i'm sorry", "i am sorry", "i apologize",
    "as an ai", "sure,", "sure!", "certainly", "of course", "here is", "here's",
    "the cleaned text", "cleaned text:", "note:",
    # Bulgarian equivalents
    "съжалявам", "не мога да", "като изкуствен интелект", "като ai",
    "разбира се", "ето", "прочистеният текст", "изчистеният текст",
)


def _starts_like_refusal(cleaned: str, raw_transcript: str) -> str | None:
    """The refusal phrase `cleaned` opens with, unless the speaker said it."""
    def words(s: str) -> str:
        s = " ".join(re.findall(r"\w+", re.sub(r"['’]", "", s.lower())))
        for other, usual in (("немога", "не мога"), ("can ?not", "cant"), ("i am", "im")):
            s = re.sub(rf"\b{other}\b", usual, s)
        return s

    lowered, said = cleaned.lower().replace("’", "'"), f" {words(raw_transcript)} "
    return next((p for p in _REFUSAL_META_PREFIXES
                 if lowered.startswith(p) and f" {words(p)} " not in said), None)


def _strip_wrappers(text: str) -> str:
    """Remove harmless formatting the model sometimes adds around the answer."""
    text = text.strip()
    if text.lower().startswith("cleaned:"):
        text = text[len("cleaned:"):].strip()
    # whole-output ```fences```
    fence = re.match(r"^```[a-zA-Z]*\n(.*?)\n?```$", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    # symmetric quote wrapping
    if len(text) >= 2 and text[0] in "\"'„“«" and text[-1] in "\"'”“»":
        text = text[1:-1].strip()
    return text


# Below this share of the model's text being present in the transcript, the
# model wrote something of its own. On 128 real dictations it changed, only two
# fell below — both invented; the nearest honest rewrite scored 0.53.
_MIN_OVERLAP = 0.5
_MIN_OVERLAP_CHARS = 12  # too little text to judge below this


def overlap(cleaned: str, raw_transcript: str) -> float | None:
    """Share of `cleaned` found in the transcript, 0–1; None = can't judge.

    Cleanup removes and respells, it does not add, so text that is mostly
    absent from the transcript is invented. Latin words replacing Cyrillic
    ones are left out: "докер" → "Docker" is a correct respelling.
    """
    def letters(s: str) -> str:
        return "".join(c for c in s.lower() if c.isalnum())

    raw, text = letters(raw_transcript), letters(cleaned)
    if re.search(r"[а-я]", raw) and not re.search(r"[a-z]", raw):
        text = re.sub(r"[a-z]", "", text)
    if len(text) < _MIN_OVERLAP_CHARS:
        return None
    blocks = difflib.SequenceMatcher(None, raw, text, False).get_matching_blocks()
    return sum(b.size for b in blocks if b.size >= 2) / len(text)


# --- Dropped text ---
#
# The model sometimes leaves out a whole sentence or clause, and the loss is
# easy to miss. But a wrong alarm costs more than a lost light word: it inserts
# the transcript, with the value the speaker took back. So only a loss of
# several needed words counts, or one that changes the meaning. Needed is what
# is not here: fillers and small words that carry little on their own.

_LIGHT_WORDS = frozenset("""
ами значи такова вид нали де бе хайде айде добре така ето абе виж сега вече още също просто
всъщност май ок окей да ли че но и или ама обаче защото понеже ако като както когато дали докато то
тоест после след пред през при към без под над около между освен върху заради относно аз ти той тя
ние вие те ме мен теб ми му ни ви им си се го ги нас вас него нея тях мой моя мое мои твой твоя
твое твои негов неин наш ваш техен свой своя свое свои това този тази тези тоя тая тия онова онзи
онази онези там тук тогава кой коя кое кои който която което които какво какъв каква какви как къде
кога колко защо някакъв някаква някакво някакви нещо някой някоя някое някои всеки всяка всяко
всички всичко един една едно едни съм сме сте са бях беше бяха бъде бъда бъдат бих биха било бил
била били ще щях щеше има имам имаше може мога можеш можем можете могат трябва много малко доста
съвсем напълно точно само даже дори пак отново уж за на от до във със по из наистина абсолютно
буквално път пъти кажа мисля мислех знаеш уже точка запетая въпросителна удивителна тире процент
процента в с а е я у

um umm uh uhm hmm i like you know mean well so yeah yes okay right basically actually really just
kind sort of the an and or but if then that this these those there here it its is are was were be
been being still yet already again now am do does did have has had will would could should can may
might must to in on at for from with by as about into over out up down off he she we they me him
her us them my your his our their who what which when where why how some any all also too very bit
lot maybe probably please totally completely absolutely quite literally honestly gonna wanna going
im ive id ill thats lets whats theres only percent think thinking thought guess
""".split())

_FILLERS = frozenset(
    "ами ъъ ъъъ значи такова нали бе де е um uh so well like you know i mean yeah okay ok".split())

# Said around the message, not in it: spoken punctuation and empty phrases.
_SAID_ASIDE = re.compile(
    r"\b(запетая|двоеточие|нов ред|нов абзац|(удивителен|въпросителен) знак|наклонена черта|маймунка"
    r"|(отвори|затвори) кавички|така да се каже|честно казано|накратко казано|в общи линии"
    r"|както казах|с две думи|и така нататък|в интерес на истината|истината е че|иска[мх] да кажа"
    r"|dot|comma|period|slash|(question|exclamation) mark|new (line|paragraph)|(open|close) quote"
    r"|to be honest|to tell you the truth|(what|all) (i|im) (\w+ ){1,3}say(ing)? is"
    r"|(sorry )?i (meant?|(just )?wanted) to say( that)?"
    r"|at the end of the day|long story short|as i said|if you ask me)\b")

_EN_NUMBER = re.compile(
    r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|half|quarter"
    r"|(twen|thir|for|fif|six|seven|eigh|nine)ty|hundred|thousand|million"
    r"|first|second|third|(four|fif|six|seven|eigh|nin|ten|eleven|twelf|\w+teen|\w+tie)th")

# A lost one turns the meaning around. "никой", "nobody" and the like are not
# here: in Bulgarian they come with a "не" of their own.
_NEGATION = re.compile(
    r"(не|недей(те)?|няма(м|ш|ме|те|т|ше|х|хме)?|нито|без|not?|never|without|cannot"
    r"|(do|does|did|is|are|was|were|has|have|had|ca|wo|would|could|should|must)nt),?")

# Alone these more often follow a clause than take it back:
# "I broke the lamp, sorry, I'll buy you a new one".
_APOLOGIES = ("извинявай", "извинете", "sorry", "excuse me")

_MAX_TAKEN_BACK = 8  # needed words before a correction; more is not only the correction

_LATIN = {ord(c): l for c, l in zip(
    "абвгдежзийклмнопрстуфхцчшщъьюя",
    "a b v g d e zh z i i k l m n o p r s t u f h c ch sh sht a i iu ia".split())}


def _same_word(a: str, b: str, likeness: float = 0.6) -> bool:
    """One word in two spellings: "отволи"/"отвори", "докер"/"Docker"."""
    a, b = a.translate(_LATIN), b.translate(_LATIN)
    if len(a) >= 3 and b.startswith(a):  # cut off, or shorter than its other form
        return True
    return difflib.SequenceMatcher(None, a, b, False).ratio() >= likeness


def _is_number(word: str) -> bool:
    return word[0].isdigit() or is_number_word(word) or _EN_NUMBER.fullmatch(word) is not None


def _counterparts(raw: list[str], out: list[str]) -> tuple[list[int | None], set[int]]:
    """For each raw word its position in `out`, if any, and which needed words
    have come out in no spelling at all."""
    partner: list[int | None] = [None] * len(raw)
    missing: set[int] = set()
    present, said = set(out), set(raw)

    def is_missing(i: int, nearby: list[str]) -> bool:
        word = raw[i]
        if word in present or word in _LIGHT_WORDS or _NEGATION.fullmatch(word):
            return False  # negations are looked at on their own
        if _is_number(word):  # "двайсет и пет" → "25"; never a misspelling
            return not any(map(_is_number, nearby))
        if len(word) < 3 or len(set(word)) == 1:  # "ъъъ"
            return False
        if len(word) <= 4 and re.match("[а-я]", word) and any(
                re.match("[a-z]", w) for w in nearby):
            return False  # spelled out: "джи пи ти" → "GPT"
        joined = ["".join(raw[k: k + 2]) for k in (i - 1, i) if k >= 0]
        return not (any(_same_word(word, w) for w in nearby)
                    or any(_same_word(j, w, 0.8) for j in joined for w in nearby)
                    or any(_same_word(word, w, 0.8) for w in present))  # moved

    # Equal stretches first: aligning whole long texts takes a second.
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, raw, out, False).get_opcodes():
        if op == "equal":
            partner[i1:i2] = range(j1, j2)
            continue
        nearby = [w for w in out[max(j1 - 3, 0): j2 + 3] if w not in said]
        for i, j in align(raw[i1:i2], out[j1:j2]):
            if i is not None and j is not None:
                partner[i1 + i] = j1 + j
            elif i is not None and is_missing(i1 + i, nearby):
                missing.add(i1 + i)
    return partner, missing


def _negated(raw: list[str], i: int, content: set[int]) -> int | None:
    """The needed word that the negation at `i` is about."""
    return next((k for k in range(i + 1, min(i + 5, len(raw)))
                 if k in content and not _NEGATION.fullmatch(raw[k])), None)


def _is_negated(words: list[str], i: int, after: list[str] | None = None) -> bool:
    """Whether a negation shortly before word `i` is about it."""
    for k in range(i - 1, max(i - 5, -1), -1):
        if after and after[k].strip():
            break  # "не този, а проекта"
        if _NEGATION.fullmatch(words[k]):
            return words[k][-1] != ","
        if words[k] not in _LIGHT_WORDS:
            break
    return False


def _corrections(
    raw: list[str], out: list[str], partner: list[int | None], after: list[str], ends: list[bool],
    markers: list[tuple[int, int]], content: set[int], went: set[int], missing: set[int],
) -> tuple[set[int], set[int]]:
    """What the speaker took back, and new values lost while the old one stayed.

    A marker counts only if it went and something said after it is still there.
    """
    taken_back: set[int] = set()
    lost: set[int] = set()
    for a, b in markers:
        if (b - a > 1 and raw[b - 1] in ("не", "not") and b in content and not _is_number(raw[b])
                and (after[b - 2].strip()
                     or any(_same_word(raw[b], w) for w in raw[max(a - 8, 0): a]))
                and TAKES_BACK.fullmatch(re.sub(",", "", " ".join(raw[a: b - 1])))):
            b -= 1  # "мини, не, не минавай": the last one negates
        if not went.issuperset(range(a, b)):
            continue
        limit = min(b + 8, len(raw))
        end = next((i + 1 for i in range(b, limit) if ends[i]), limit)
        # Back from the marker over what vanished or was said again after it.
        rejected: set[int] = set()
        i = a - 1
        while i >= 0 and len(rejected) < _MAX_TAKEN_BACK and not (ends[i] and rejected):
            if i in missing:
                rejected.add(i)
            elif i in content - went and raw[i] not in raw[b:end]:
                break
            i -= 1
        again = raw[b:end]
        said_anew = any(raw[k] in again for k in content.intersection(range(i + 1, a)))
        if (" ".join(raw[a:b]) in _APOLOGIES and len(rejected) > 1
                and (i < 0 or ends[i]) and not said_anew):
            continue  # a whole clause went
        # "X, не Y" is a contrast; with a comma after the "не" too, a correction
        contrast = (b - a == 1 and _NEGATION.fullmatch(raw[a]) is not None
                    and not after[b - 1].strip())
        set_off = after[b - 1].strip() or a and after[a - 1].strip()
        clause = next((k + 1 for k in range(a - 2, -1, -1) if ends[k]), 0)
        for k in content.intersection(range(b, end)) if not contrast else ():
            # "няма да ходим, или не, ще ходим" → "няма да ходим"
            before = [m for m in range(clause, a) if m in content and _same_word(raw[m], raw[k])]
            now = _is_negated(raw, k, after)
            if before and _is_negated(raw, before[-1], after) != now:
                kept = [_is_negated(out, j) for j, w in enumerate(out) if _same_word(raw[k], w)]
                if kept and now not in kept:
                    lost.add(k)
        old = raw[max(a - 8, 0): a]
        new = [k for k in range(b, end) if k in content and raw[k] not in old][:3]
        if new and new[0] in missing and not rejected and i >= 0 and (
                set_off and not contrast or _is_number(raw[i]) and _is_number(raw[new[0]])
                # but "в седем, а не в шест" is no correction
                and not (contrast and (raw[a - 1] in ("а", "and")
                                      or new[0] > b and (set_off or raw[a] == "not")))):
            lost.add(new[0])  # "сряда, не, четвъртък" → "сряда"
        elif any(partner[k] is not None or k in content and raw[k] in out
                 for k in new or range(b, end)):
            taken_back |= rejected | {k for k in range(b, end) if raw[k] in raw[i + 1: a]}
            for k in range(clause, a) if not contrast else ():
                # "не го купувай, чакай, купи го": the "не" is taken back too
                about = _negated(raw, k, content)
                if (_NEGATION.fullmatch(raw[k]) and about is not None and about < a
                        and any(_same_word(raw[about], w) for w in again)):
                    taken_back.add(k)
            if rejected or a and a - 1 in went and _is_number(raw[a - 1]):
                taken_back |= set(range(a, b))  # else "не" may be a real negation
    return taken_back, lost


def _lost_negations(
    raw: list[str], out: list[str], partner: list[int | None],
    content: set[int], went: set[int], missing: set[int],
) -> set[int]:
    """Negations that went while the word they negate stayed."""
    lost: set[int] = set()
    for i, word in enumerate(raw):
        if i not in went or not _NEGATION.fullmatch(word) or word[-1] == ",":
            continue  # "не, ще дойда" negates nothing
        k = _negated(raw, i, content)
        if k is None and word != "no" and i + 1 < len(raw) and partner[i + 1] is not None:
            k = i + 1  # only small words follow: "she isn't here"
        if k is None or k in missing:
            continue
        if k > i + 1 and (word == "no" or word.isascii() and raw[i + 1] not in out):
            continue  # not the "no" of "no budget", or its verb went too ("don't know")
        if i and raw[i - 1] in ("а", "and") and partner[k] is None and raw[k] in raw[:i]:
            continue  # "в пет и десет, а не в пет": the one that stayed is the first
        if {"дали", "ли"} & set(raw[max(i - 3, 0): i + 3]):
            continue  # "дали няма" asks the same as "дали има"
        at = partner[k] if partner[k] is not None else next(
            (j for j, w in enumerate(out) if _same_word(raw[k], w)), None)
        if at is not None and not any(_NEGATION.fullmatch(w) and w[-1] != "," or w == word + raw[k]
                                      for w in out[max(at - (k - i) - 1, 0): at + 1]):
            lost.add(i)
    return lost


def dropped_words(cleaned: str, raw_transcript: str) -> list[str]:
    """What `cleaned` lost of the transcript, if the loss is worth a warning:
    a sentence, two needed words in a row, an item after "и"/"and", a negation
    or the new value of a correction. Any other single word is let go."""
    def words(s: str) -> list[re.Match]:
        return list(re.finditer(r"\w+", re.sub(r"['’]", "", s.lower())))

    spots, answer = words(raw_transcript), words(cleaned)
    out = [m.group() for m in answer]
    if not spots:
        return []
    raw = [m.group() for m in spots]
    after = [spots[0].string[m.end(): n.start()] for m, n in zip(spots, spots[1:])] + ["."]
    ends = [re.search(r"[.!?…](\s|$)", gap) is not None for gap in after]
    starts = [0, *itertools.accumulate(len(w) + 1 for w in raw)]

    def spans(pattern: re.Pattern) -> list[tuple[int, int]]:
        return [(starts.index(m.start()), bisect.bisect_left(starts, m.end()))
                for m in pattern.finditer(" ".join(raw))]

    markers, asides = spans(TAKES_BACK), spans(_SAID_ASIDE)
    # The "не" of "не, не искам" that answers is not the one that negates. Told
    # apart only when heard so: "не ще дойда" may well become "Не, ще дойда".
    alone = {i for i, w in enumerate(raw) if _NEGATION.fullmatch(w) and after[i].strip()}
    if alone:
        raw = [w + "," if i in alone else w for i, w in enumerate(raw)]
        out = [m.group() + "," if _NEGATION.fullmatch(m.group())
               and re.match(r"\s*[^\w\s]", m.string[m.end():]) else m.group() for m in answer]

    partner, missing = _counterparts(raw, out)
    aside = {i for a, b in asides for i in range(a, b)}
    missing -= aside
    content = {i for i, w in enumerate(raw) if w not in _LIGHT_WORDS} - aside
    went = {i for i, j in enumerate(partner) if j is None or out[j] != raw[i]}
    taken_back, lost = _corrections(
        raw, out, partner, after, ends, markers, content, went, missing)
    missing -= taken_back
    lost |= _lost_negations(raw, out, partner, content, went - taken_back, missing)

    run: list[int] = []
    sentence: list[int] = []
    for i, word in enumerate(raw):
        if i in missing:
            run.append(i)
            if any(raw[k] in ("и", "или", "and", "or") and k in went
                   for k in range(max(i - 2, 0), i)):
                lost.add(i)  # "хляб и сирене" → "хляб"
        if ends[i] or i in content - missing - taken_back:
            if len(run) > 1:
                lost.update(run)
            run = []
        if i not in aside and word not in _FILLERS:
            sentence.append(i)
        if ends[i]:
            # nothing of it is left; one or two light words are no loss
            if (len(sentence) > 1 and went.issuperset(sentence) and taken_back.isdisjoint(sentence)
                    and (len(sentence) > 3 or not missing.isdisjoint(sentence))):
                lost.update(sentence)
            sentence = []
    return [raw[i].rstrip(",") for i in sorted(lost)]


def looks_like_refusal_or_meta(cleaned: str, raw_transcript: str) -> str | None:
    """Return a reason string if the model output should not be trusted, else None."""
    if not cleaned:
        return t("AI моделът не върна текст", "the AI model returned no text")
    prefix = _starts_like_refusal(cleaned, raw_transcript)
    if prefix is not None:
        print(f"[flow.cleanup] rejected, refusal/meta prefix: {prefix!r}")
        return t("AI моделът отговори, вместо да почисти",
                 "the AI model replied instead of cleaning up")
    lines = len(cleaned.splitlines())
    if lines > 3 or len(cleaned) > max(120, 3 * len(raw_transcript)):
        print(f"[flow.cleanup] rejected, {lines} lines and {len(cleaned)} characters "
              f"for {len(raw_transcript)}")
        return t("AI моделът измисли друг текст", "the AI model made up other text")
    share = overlap(cleaned, raw_transcript)
    if share is not None and share < _MIN_OVERLAP:
        print(f"[flow.cleanup] измислен текст, отхвърлен ({share:.2f}): "
              f"{logfile.text(cleaned)}")
        return t("AI моделът измисли друг текст", "the AI model made up other text")
    dropped = dropped_words(cleaned, raw_transcript)
    if dropped:
        print(f"[flow.cleanup] изпуснати думи ({len(dropped)}), остава чутият текст: "
              f"{logfile.text(' '.join(dropped))}")
        return t("AI моделът изпусна думи", "the AI model left out words")
    return None


def clean_transcript(
    raw_transcript: str, config: FlowConfig = DEFAULT, dictionary: Dictionary | None = None
) -> CleanupResult:
    """Clean a raw transcript; on any doubt, fall back to the raw transcript.

    dictionary: personal dictionary (flow.dictionary.Dictionary) whose terms
        are injected into the prompt as a "known terms" block. None (default)
        loads config.dictionary_path; pass flow.dictionary.EMPTY to force no
        block. An empty dictionary never changes the prompt.

    Rhotacism compensation is controlled by config.speaker_rhotacism (an
    opt-in accessibility feature, off by default; see RHOTACISM_BLOCK above
    and docs/phase3-rhotacism.md).
    """
    raw_transcript = raw_transcript.strip()
    if not raw_transcript:
        return CleanupResult("", None, True, "empty transcript", 0.0)

    if dictionary is None:
        dictionary = load_configured_dictionary(config)

    content, error, latency = _call_ollama(raw_transcript, config, dictionary)
    if content is None or error is not None:
        return CleanupResult(raw_transcript, content, True, error, latency)

    cleaned = keep_english(raw_transcript, _strip_wrappers(content), dictionary.terms)
    reason = looks_like_refusal_or_meta(cleaned, raw_transcript)
    if reason is not None:
        return CleanupResult(raw_transcript, content, True, reason, latency)
    return CleanupResult(cleaned, content, False, None, latency)


def warm_up(config: FlowConfig = DEFAULT) -> float:
    """One tiny request so the model is resident before the first dictation.

    Returns the warm-up latency on success; raises CleanupWarmupError when the
    request fails — otherwise a dead Ollama looks "ready" and every dictation
    silently falls back to the raw transcript."""
    t0 = time.monotonic()
    content, error, _ = _call_ollama("hello", config)
    if content is None:
        raise CleanupWarmupError(error or "unknown error")
    prime(config)
    return time.monotonic() - t0
