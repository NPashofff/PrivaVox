"""The app log: dictated text stays out of it, it cannot grow without end, and
a failed write never reaches the code that was only trying to print.
"""

from __future__ import annotations

import os
import shutil
import sys

MAX_BYTES = 2_000_000

_with_text = False


def set_with_text(enabled: bool) -> None:
    """Mirror of config.log_dictations; both shells call it."""
    global _with_text
    _with_text = enabled


def text(dictated: str) -> str:
    """What to print in place of dictated text."""
    return dictated if _with_text else f"<{len(dictated)} знака>"


class SafeStream:
    """A stream whose write errors (full disk, closed file) are dropped."""

    def __init__(self, stream) -> None:
        self._stream = stream

    def write(self, data: str) -> int:
        try:
            return self._stream.write(data)
        except (OSError, ValueError):
            return len(data)

    def flush(self) -> None:
        try:
            self._stream.flush()
        except (OSError, ValueError):
            pass

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


def protect_streams() -> None:
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if stream is not None and not isinstance(stream, SafeStream):
            setattr(sys, name, SafeStream(stream))


def rotate(path: str, max_bytes: int = MAX_BYTES) -> None:
    """Move a grown log to `path`.1 (replacing the previous one). Copy and
    truncate, not rename: the Mac launcher holds the file open for appending."""
    try:
        if os.path.getsize(path) <= max_bytes:
            return
        shutil.copyfile(path, path + ".1")
        os.chmod(path + ".1", 0o600)
        os.truncate(path, 0)
    except OSError as e:
        print(f"[flow.log] логът не се завъртя: {e!r}")
