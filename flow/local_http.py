"""HTTP to the Ollama on this computer, never through a proxy.

urllib and requests honour the system proxy for localhost too, so on a machine
with one configured the dictated text would leave it. Every request to Ollama
goes through here.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Any

_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def open_url(request: str | urllib.request.Request, timeout: float):
    """urllib.request.urlopen without proxies: same result, same exceptions."""
    return _opener.open(request, timeout=timeout)


def get_json(url: str, timeout: float) -> Any:
    with open_url(url, timeout) as response:
        return json.loads(response.read().decode("utf-8"))
