"""GovorBG speech recognition (Parakeet 0.6B via parakeet-mlx, Apple Silicon).

An optional alternative to Whisper: Bulgarian with English terms, about five
times faster than whisper-large-v3. Unlike Whisper it can be told neither the
language nor the personal dictionary, so both are ignored here.

Offered only when the library and exactly this version of the model are already
on the computer; nothing is downloaded from here.
"""

from __future__ import annotations

import importlib.util

import mlx.core as mx
import numpy as np

REPO = "sk4l/GovorBG-Parakeet-0.6B-MLX"
VERSION = "7e05088b82f48df0d0f89d85e4f9c00765cfe137"


def _model_dir() -> str | None:
    """The downloaded model's folder, or None. Never touches the network."""
    from huggingface_hub import try_to_load_from_cache

    found = [try_to_load_from_cache(REPO, name, revision=VERSION)
             for name in ("config.json", "model.safetensors")]
    return found[0].rsplit("/", 1)[0] if all(isinstance(f, str) for f in found) else None


def is_available() -> bool:
    return importlib.util.find_spec("parakeet_mlx") is not None and _model_dir() is not None


class GovorBgEngine:
    """SttEngine implementation (protocol in flow/stt.py)."""

    name = "govorbg"

    def __init__(self) -> None:
        self._model = None

    def _get_model(self):
        if self._model is None:
            from parakeet_mlx import from_pretrained

            folder = _model_dir()
            if folder is None:
                raise RuntimeError("GovorBG is not downloaded")
            self._model = from_pretrained(folder, dtype=mx.bfloat16)
        return self._model

    def load_audio(self, path: str) -> np.ndarray:
        from .stt_mlx import load_audio

        return load_audio(path)

    def transcribe(self, audio: np.ndarray, language: str = "",
                   initial_prompt: str | None = None) -> str:
        from parakeet_mlx.audio import get_logmel

        model = self._get_model()
        if len(audio) < model.preprocessor_config.hop_length:
            return ""
        mel = get_logmel(mx.array(audio, dtype=mx.float32), model.preprocessor_config)
        return model.generate(mel)[0].text.strip()

    def detect_probs(self, audio: np.ndarray) -> dict[str, float]:
        raise NotImplementedError("GovorBG does not report the language")

    def warm_up(self, sample_rate: int) -> None:
        self.transcribe(np.zeros(sample_rate, dtype=np.float32))

    def release(self) -> None:
        self._model = None
        mx.clear_cache()
