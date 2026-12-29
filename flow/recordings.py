"""Keep some dictations on disk to compare speech models on the user's voice.

Off unless config.collect_recordings is set. Everything stays on this
computer; scripts/stt_compare.py reads the folder and can delete it.
"""

from __future__ import annotations

import json
import os
import time
import wave

import numpy as np

from . import paths, stt
from .config import FlowConfig


def folder() -> str:
    return os.path.join(paths.runtime_dir(), "recordings")


def write_wav(path: str, audio: np.ndarray, sample_rate: int) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes((np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes())


def collect(audio: np.ndarray, result, config: FlowConfig) -> str:
    """Save one successful dictation. Returns " · 12/50" for the HUD, or ""
    when nothing was saved. Never raises: the dictation matters more."""
    limit = config.collect_recordings
    if limit <= 0 or result.status != "ok":
        return ""
    try:
        where = folder()
        os.makedirs(where, mode=0o700, exist_ok=True)
        have = sum(name.endswith(".json") for name in os.listdir(where))
        if have >= limit:
            return ""
        base = os.path.join(where, time.strftime("%Y%m%d-%H%M%S-") + f"{time.time_ns() % 10**6:06d}")
        write_wav(base + ".wav", audio, config.sample_rate)
        # last, so that a .json always has its sound
        with open(base + ".json", "w", encoding="utf-8") as f:
            json.dump({"raw": result.raw_text, "cleaned": result.cleaned_text,
                       "language": result.language,
                       "model": config.stt_engine if config.stt_engine != "auto"
                       else stt.resolve_engine_kind(config)}, f, ensure_ascii=False)
        return f" · {have + 1}/{limit}"
    except Exception as e:
        print(f"[flow.recordings] записът не се запази: {e!r}")
        return ""
