"""Speech-to-text: language pinning, dictionary biasing and a hallucination filter.

Engine-independent logic lives here. The actual Whisper implementation sits
behind the SttEngine protocol (below), picked by platform + config:

  - macOS:   mlx-whisper           — flow/platform_darwin/stt_mlx.py
  - Windows: faster-whisper (W2)   — flow/platform_win32/stt_faster_whisper.py
  - macOS, by choice: GovorBG      — flow/platform_darwin/stt_govorbg.py

FlowConfig.stt_engine selects the engine ("auto" → per-platform default).
Engine instances are cached per (engine, model_repo); the heavy model caching
itself stays inside the engines (on macOS mlx_whisper's own ModelHolder), so
the first transcribe() call loads the weights and every later call is warm.
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import replace
from typing import Any, Protocol, TypedDict

import numpy as np

from .config import DEFAULT, FlowConfig
from .dictionary import (
    STT_PROMPT_SENTENCES,
    Dictionary,
    build_stt_prompt,
    load_configured_dictionary,
)
from .platform_impl import IS_MAC

if IS_MAC:
    # Eager re-export (test seam): tests monkeypatch
    # flow.stt._whisper_transcribe, and _mlx_decode below resolves this
    # module attribute at call time, so the patch keeps intercepting decodes.
    from .platform_darwin.stt_mlx import _whisper_transcribe  # noqa: F401


class SttResult(TypedDict):
    text: str
    language: str          # language actually used for decoding ("en"/"bg"/...)
    detected_language: str  # Whisper's top pick before en/bg forcing
    detect_time_s: float
    decode_time_s: float


class SttEngine(Protocol):
    """Platform STT backend: raw model access only, no language/filter logic.

    Implementations: MlxWhisperEngine (flow/platform_darwin/stt_mlx.py);
    FasterWhisperEngine on Windows arrives in phase W2.
    """

    name: str

    def load_audio(self, path: str) -> np.ndarray:
        """Decode an audio file to 16 kHz mono float32."""
        ...

    def transcribe(
        self, audio: np.ndarray, language: str, initial_prompt: str | None
    ) -> str:
        """One decode with a forced language; None prompt means no biasing."""
        ...

    def detect_probs(self, audio: np.ndarray) -> dict[str, float]:
        """Whisper language ID on the first 30 s; returns {lang_code: prob}."""
        ...

    def warm_up(self, sample_rate: int) -> None:
        """Load the model and run one tiny inference."""
        ...


def _mlx_decode(*args: Any, **kwargs: Any) -> Any:
    """Late-bound mlx decode: resolves _whisper_transcribe on THIS module at
    call time — tests replace it via monkeypatch (the pre-W1 patch point)."""
    return _whisper_transcribe(*args, **kwargs)


# Default model for the faster-whisper engine when config.stt_model == "auto"
# (the same repo Install-PrivaVox.ps1 pre-fetches on Windows).
FASTER_WHISPER_DEFAULT_MODEL = "deepdml/faster-whisper-large-v3-turbo-ct2"

# stt_engine values → (engine implementation, forced device or None=auto).
_FASTER_WHISPER_DEVICES = {
    "faster-whisper": "auto",       # CUDA if usable, else CPU (see the engine)
    "faster-whisper-cuda": "cuda",  # what the installer writes on NVIDIA boxes
    "faster-whisper-cpu": "cpu",    # …and on everything else
}


def resolve_engine_kind(config: FlowConfig = DEFAULT) -> str:
    """Map config.stt_engine to a concrete engine kind.

    "auto" → per-platform default; explicit values ("mlx", "faster-whisper",
    "faster-whisper-cuda", "faster-whisper-cpu") are honored on ANY platform,
    so a Mac can run the faster-whisper CPU path (that is the W2 test rig).
    """
    if config.stt_engine == "whisper-turbo":
        return "mlx"
    if config.stt_engine != "auto":
        return config.stt_engine
    return "mlx" if IS_MAC else "faster-whisper"


def resolve_model(config: FlowConfig = DEFAULT) -> str:
    """Concrete STT model for the resolved engine.

    config.stt_model == "auto" picks the engine's default (mlx → the existing
    config.stt_model_repo; faster-whisper → FASTER_WHISPER_DEFAULT_MODEL);
    any other value (HF repo or faster-whisper size name like "small") is
    passed through as-is.
    """
    if config.stt_model != "auto":
        return config.stt_model
    if resolve_engine_kind(config) == "mlx":
        return config.stt_model_repo
    if resolve_engine_kind(config) == "govorbg":
        return "govorbg"
    return FASTER_WHISPER_DEFAULT_MODEL


# One decode at a time: the live-text thread (flow/live.py) and the dictation
# worker share the engine, and MLX/Metal is not safe for concurrent use. The
# engine is also chosen, loaded and replaced only under it. Reentrant because
# switch_engine() calls warm_up().
_decode_lock = threading.RLock()


def resolve_accurate_model(config: FlowConfig = DEFAULT) -> str | None:
    """The more accurate model for final transcripts, or None when there is
    none to use (other engine, an explicitly chosen model, not downloaded)."""
    repo = config.stt_accurate_model_repo
    if config.stt_engine == "whisper-turbo":
        return None
    if not repo or config.stt_model != "auto" or resolve_engine_kind(config) != "mlx":
        return None
    try:
        from .platform_darwin.stt_mlx import is_downloaded

        return repo if is_downloaded(repo) else None
    except Exception as e:
        print(f"[flow.stt] точният модел е недостъпен: {e!r}")
        return None


_engines: dict[tuple[str, str], SttEngine] = {}


def _get_engine(config: FlowConfig, model_repo: str | None = None) -> SttEngine:
    kind = resolve_engine_kind(config)
    repo = model_repo if model_repo is not None else resolve_model(config)
    key = (kind, repo)
    engine = _engines.get(key)
    if engine is None:
        engine = _make_engine(kind, repo)
        _engines[key] = engine
    return engine


def _make_engine(kind: str, model_repo: str) -> SttEngine:
    if kind == "mlx":
        from .platform_darwin.stt_mlx import MlxWhisperEngine

        return MlxWhisperEngine(model_repo, decode_fn=_mlx_decode)
    if kind == "govorbg":
        from .platform_darwin.stt_govorbg import GovorBgEngine

        return GovorBgEngine()
    if kind in _FASTER_WHISPER_DEVICES:
        # Lives under platform_win32/ (its production home) but is genuinely
        # cross-platform: the CPU path runs — and is tested — on macOS too.
        from .platform_win32.stt_faster_whisper import FasterWhisperEngine

        return FasterWhisperEngine(model_repo, device=_FASTER_WHISPER_DEVICES[kind])
    raise ValueError(
        f"unknown stt_engine {kind!r} (expected 'auto', 'mlx', 'whisper-turbo', 'govorbg', 'faster-whisper', "
        f"'faster-whisper-cuda' or 'faster-whisper-cpu')"
    )


def govorbg_available() -> bool:
    """Can GovorBG be offered as a choice on this computer?"""
    if not IS_MAC:
        return False
    try:
        from .platform_darwin.stt_govorbg import is_available

        return is_available()
    except Exception as e:
        print(f"[flow.stt] GovorBG е недостъпен: {e!r}")
        return False


def available_choices(config: FlowConfig) -> set[str]:
    """The stt_engine values worth offering in the Mac menu on this computer."""
    choices = {"auto", config.stt_engine}
    # without the accurate model "auto" already is turbo
    if resolve_accurate_model(replace(config, stt_engine="auto")):
        choices.add("whisper-turbo")
    if govorbg_available():
        choices.add("govorbg")
    return choices


def _language_of(text: str, config: FlowConfig) -> str:
    """The language of a text whose engine does not report one."""
    cyrillic = len(re.findall(r"[а-я]", text.lower()))
    latin = len(re.findall(r"[a-z]", text.lower()))
    if cyrillic == latin:  # nothing recognized, digits only
        return "bg" if config.language_mode == "auto" else config.language_mode
    return "bg" if cyrillic > latin else "en"


def load_audio(path: str) -> np.ndarray:
    """Decode any audio file to 16 kHz mono float32 via ffmpeg."""
    return _get_engine(DEFAULT).load_audio(path)


def detect_language_probs(
    audio: np.ndarray, model_repo: str, config: FlowConfig = DEFAULT
) -> dict[str, float]:
    """Run Whisper language ID on the first 30 s; returns {lang_code: prob}.

    `config` only picks the engine (stt_engine); the model comes from
    `model_repo`, kept as an explicit parameter for API compatibility.
    """
    return _get_engine(config, model_repo=model_repo).detect_probs(audio)


def resolve_language(
    audio: np.ndarray, language_mode: str, config: FlowConfig = DEFAULT
) -> tuple[str, str, float]:
    """Pick the decode language per config.

    Returns (language_to_use, whisper_top_detection, detect_time_s).
    In "auto" mode: use Whisper's detection, but if the top pick is neither
    of the supported languages, force whichever supported one is more probable.
    """
    if language_mode in config.supported_languages:
        return language_mode, language_mode, 0.0
    t0 = time.monotonic()
    probs = detect_language_probs(audio, resolve_model(config), config)
    detect_time = time.monotonic() - t0
    top = max(probs, key=probs.get)  # type: ignore[arg-type]
    if top in config.supported_languages:
        return top, top, detect_time
    forced = max(config.supported_languages, key=lambda lang: probs.get(lang, 0.0))
    return forced, top, detect_time


def transcribe(
    audio: np.ndarray | str,
    language: str | None = None,
    config: FlowConfig = DEFAULT,
    dictionary: Dictionary | None = None,
    accurate: bool = False,
) -> SttResult:
    """Transcribe a numpy buffer (16 kHz mono float32) or an audio file path.

    accurate: decode with resolve_accurate_model() when it is available —
        for final transcripts, where ~0.4 s more is worth fewer wrong words.

    language: "en"/"bg" to force, None to use config.language_mode (default auto).
    dictionary: personal dictionary (flow.dictionary.Dictionary) whose terms
        bias decoding via Whisper's `initial_prompt`. None (default) loads
        config.dictionary_path; pass flow.dictionary.EMPTY for no terms
        (the prompt is then just the sentence naming the language).

    Language detection (resolve_language, above) always runs on the raw mel
    spectrogram BEFORE this function's decode call and never sees
    `initial_prompt` — so dictionary biasing cannot influence auto-detect.
    The prompt is only attached to the decode call itself, which always
    receives an already-resolved, forced `language=lang`.
    """
    from .audio import is_silence

    if dictionary is None:
        dictionary = load_configured_dictionary(config)

    with _decode_lock:
        # The menu changes the shared config at any time: engine and settings
        # must come from the same moment, after a switch we waited for.
        config = replace(config)
        engine = _get_engine(config, resolve_accurate_model(config) if accurate else None)
        if isinstance(audio, str):
            audio = engine.load_audio(audio)
        mode = language if language is not None else config.language_mode
        if resolve_engine_kind(config) == "govorbg":
            t0 = time.monotonic()
            text = engine.transcribe(audio, mode, None)
            decode_time, detect_time = time.monotonic() - t0, 0.0
            lang = detected = _language_of(text, config)
        else:
            lang, detected, detect_time = resolve_language(audio, mode, config)
            initial_prompt = build_stt_prompt(dictionary, language=lang)
            t0 = time.monotonic()
            text = engine.transcribe(audio, lang, initial_prompt)
            rest = _after_echo(text, lang, initial_prompt)
            if rest is not None and not is_silence(audio, config.energy_threshold):
                # Whisper may answer up to 30 s of speech with nothing but its
                # prompt, so listen once more without it. On mere noise that
                # brings a few made-up words, which do not count.
                again = engine.transcribe(audio, lang, None)
                print(f"[flow.stt] подсказката вместо реч: {len(text.split())} → "
                      f"{len(again.split())} думи без нея")
                rest, again = collapse_loops(rest), collapse_loops(again)
                enough = len(rest.split()) or _MADE_UP_WORDS
                text = again if len(again.split()) > enough else rest
            decode_time = time.monotonic() - t0
    collapsed = collapse_loops(text)
    if collapsed != text:
        print(f"[flow.stt] зациклено повторение: {len(text.split())} → "
              f"{len(collapsed.split())} думи")
        text = collapsed
    return SttResult(
        text=text,
        language=lang,
        detected_language=detected,
        detect_time_s=detect_time,
        decode_time_s=decode_time,
    )


def warm_up(config: FlowConfig = DEFAULT) -> float:
    """Load the model and run one tiny inference so the first real call is warm.

    Returns the wall time spent (seconds).
    """
    with _decode_lock:
        t0 = time.monotonic()
        config = replace(config)
        _get_engine(config).warm_up(config.sample_rate)
        accurate = resolve_accurate_model(config)
        if accurate:
            _get_engine(config, accurate).warm_up(config.sample_rate)
            print(f"[flow.stt] краен текст: {accurate}")
        return time.monotonic() - t0


def switch_engine(config: FlowConfig) -> float:
    """After config.stt_engine changed: free the old models (gigabytes) and
    load the new one. Waits for a decode in progress. Returns seconds spent."""
    with _decode_lock:
        for engine in _engines.values():
            release = getattr(engine, "release", None)
            if release is not None:
                release()
        _engines.clear()
        return warm_up(config)


# --- Repetition loops -------------------------------------------------------
#
# On quiet or unclear audio Whisper can get stuck and emit one phrase over and
# over (seen live: a 5-word phrase 15 times from 9 s of audio). People repeat
# themselves too ("не, не, не"), so the thresholds sit above natural speech.

_LOOP_MIN_REPEATS = 4        # for phrases of two or more words
_LOOP_MIN_REPEATS_WORD = 6   # for a single word
_LOOP_MAX_PHRASE = 20        # words


def collapse_loops(text: str) -> str:
    """Reduce a phrase repeated many times in a row to a single occurrence.

    Digit sequences are left alone: "0 0 0 0 0 0" may be a dictated number.
    """
    words = text.split()
    keys = [_normalize(w) or w for w in words]
    out: list[str] = []
    i = 0
    while i < len(words):
        for size in range(1, min(_LOOP_MAX_PHRASE, len(words) - i) + 1):
            phrase = keys[i:i + size]
            repeats = 1
            while keys[i + repeats * size:i + (repeats + 1) * size] == phrase:
                repeats += 1
            need = _LOOP_MIN_REPEATS_WORD if size == 1 else _LOOP_MIN_REPEATS
            if repeats < need or all(k.isdigit() for k in phrase):
                continue
            end = i + repeats * size
            # first copy, but closed by the last one's punctuation
            out += words[i:i + size - 1] + [words[end - 1]]
            rest = keys[end:]
            if len(rest) < size and rest == phrase[:len(rest)]:
                end = len(words)  # the loop was cut off in mid-phrase
            i = end
            break
        else:
            out.append(words[i])
            i += 1
    return " ".join(out) if len(out) != len(words) else text


# --- Hallucination / empty-output filter -----------------------------------
#
# whisper-large-v3-turbo deterministically hallucinates sign-off phrases on
# silence / near-silence (verified in Phase 0: "Thank you." on silence_2s.wav).
# These are byproducts of caption training data, and must never be inserted.

_KNOWN_HALLUCINATIONS: frozenset[str] = frozenset(
    {
        # English caption artifacts
        "thank you", "thank you thank you", "thanks", "thank you for watching",
        "thanks for watching", "you", "bye", "bye bye", "the end",
        "subtitles by the amara org community",
        # Bulgarian caption artifacts
        "благодаря", "благодаря ви", "благодаря за гледането",
        "благодаря ви за гледането", "абонирайте се", "до нови срещи", "мерси",
    }
)
# On silence Whisper may also repeat its own prompt back.
_PROMPT_ECHOES: frozenset[str] = frozenset(
    " ".join("".join(c if c.isalnum() else " " for c in s).lower().split())
    for sentence, mention in STT_PROMPT_SENTENCES.values()
    for s in (sentence, mention, f"{sentence} {mention}")
)
# Subtitle credits: one of these and a short name, nothing more. A real
# sentence may begin the same way ("Субтитри за филма трябват до петък").
_CREDIT_PREFIXES: tuple[str, ...] = (
    "субтитри",       # "Субтитри от ..." / "Субтитри: ..."
    "subtitles by",
    "превод и субтитри",
)
_CREDIT_MAX_NAME = 3  # words
# Distinctive subtitle-credit markers that appear ANYWHERE in the output (the
# hallucinated names vary and often come first, e.g. "А.Семкин Корректор…"), so
# a prefix check misses them. These are Russian caption/credit words that do
# not occur in genuine Bulgarian/English dictation — "корректор"/"субтитров"
# are Russian spellings (Bulgarian is "коректор", "субтитрите").
_HALLUCINATION_SUBSTRINGS: tuple[str, ...] = (
    "редактор субтитров",
    "субтитров",
    "корректор",
    "субтитры",
    "amara org",      # not "amara": Tamara, Samara
)


def _normalize(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)  # drop punctuation
    return re.sub(r"\s+", " ", text).strip()


_MADE_UP_WORDS = 6  # at most, on noise without a prompt


def _after_echo(text: str, language: str, prompt: str | None) -> str | None:
    """What follows when `text` begins with the prompt, often said many times
    over; None when it does not. An echo further on is not possible: only the
    first words get the prompt."""
    words = text.split()
    said = [_normalize(w) for w in words]
    asked = [_normalize(w) for w in (prompt or "").split()]
    sentences = [len(s.split()) for s in STT_PROMPT_SENTENCES.get(language, ())]

    def echo(at: int) -> int:
        """How many words from `at` on are the prompt's."""
        first = 0
        for length in sentences:  # it may begin with the second one
            count = len(os.path.commonprefix([said[at:], asked[first:]]))
            if count >= length or at and count and at + count == len(said):  # or cut off
                return count
            first += length
        return 0

    end = 0
    while end < len(words):
        # "В това е диктовка на български език" occurs too
        count = echo(end) or len(said[end]) <= 2 and echo(end + 1) and echo(end + 1) + 1
        if not count:
            break
        end += count
    return " ".join(words[end:]) if end else None


def is_sign_off(text: str) -> bool:
    """A phrase Whisper makes up on noise, but people do end dictations with."""
    return _normalize(text) in _KNOWN_HALLUCINATIONS


def is_hallucination(text: str) -> bool:
    """True for empty output, bare punctuation, or known silence hallucinations."""
    normalized = _normalize(text)
    if not normalized:  # empty or punctuation-only
        return True
    if normalized in _KNOWN_HALLUCINATIONS or normalized in _PROMPT_ECHOES:
        return True
    for prefix in _CREDIT_PREFIXES:
        longest = len(prefix.split()) + _CREDIT_MAX_NAME
        if f"{normalized} ".startswith(f"{prefix} ") and len(normalized.split()) <= longest:
            return True
    return any(s in normalized for s in _HALLUCINATION_SUBSTRINGS)
