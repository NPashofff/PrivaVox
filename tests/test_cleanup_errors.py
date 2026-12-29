"""cleanup error contracts — no Ollama needed (transport is monkeypatched).

Regressions for the Етап-1 findings:
- warm_up used to swallow _call_ollama errors, so a stopped Ollama server
  still booted the app into "ready".
- response-phase transport failures (Ollama restarted mid-generation) leaked
  unwrapped out of _call_ollama and broke run_pipeline's never-raises contract
  instead of falling back to the raw transcript.
"""

from __future__ import annotations

import http.client
import http.server
import json
import threading

import pytest

from flow import cleanup, i18n, llm_service
from flow.config import FlowConfig
from flow.dictionary import EMPTY


# --- warm_up contract -------------------------------------------------------

def test_warm_up_returns_latency_on_success(monkeypatch):
    monkeypatch.setattr(cleanup, "prime", lambda config: True)
    monkeypatch.setattr(
        cleanup, "_call_ollama",
        lambda transcript, config, dictionary=None: ("Здравей.", None, 0.01),
    )
    latency = cleanup.warm_up(FlowConfig())
    assert isinstance(latency, float) and latency >= 0.0


def test_warm_up_raises_with_reason_on_error(monkeypatch):
    monkeypatch.setattr(
        cleanup, "_call_ollama",
        lambda transcript, config, dictionary=None:
            (None, "URLError: [Errno 61] Connection refused", 0.0),
    )
    with pytest.raises(cleanup.CleanupWarmupError, match="Connection refused"):
        cleanup.warm_up(FlowConfig())


def test_warm_up_error_is_a_runtimeerror():
    # callers that only know RuntimeError still catch it
    assert issubclass(cleanup.CleanupWarmupError, RuntimeError)


# --- transport failures never escape clean_transcript ------------------------

@pytest.mark.parametrize("exc", [
    ConnectionResetError(54, "Connection reset by peer"),
    http.client.RemoteDisconnected("Remote end closed connection without response"),
    http.client.IncompleteRead(b"partial"),
    TimeoutError("timed out"),
], ids=lambda e: type(e).__name__)
def test_clean_transcript_survives_transport_failures(monkeypatch, exc):
    def boom(*args, **kwargs):
        raise exc

    monkeypatch.setattr(cleanup, "open_url", boom)
    result = cleanup.clean_transcript("здравей свят", FlowConfig(), dictionary=EMPTY)
    assert result.used_fallback
    assert result.text == "здравей свят"
    assert result.fallback_reason


def test_a_malformed_answer_is_explained_in_the_LANG(monkeypatch, serve):
    url, _ = serve({"choices": []})
    monkeypatch.setattr(i18n, "_LANG", "bg")
    result = cleanup.clean_transcript(
        "здравей", FlowConfig(ollama_url=url + "/v1/chat/completions"), EMPTY)
    assert result.used_fallback and result.fallback_reason.startswith("неразбираем")


# --- requests to Ollama --------------------------------------------------------

@pytest.fixture
def serve():
    """Start HTTP servers that answer everything and list what they were sent."""
    servers = []

    def start(answer: dict):
        got: list[tuple[str, dict]] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                got.append((self.path, json.loads(body or b"{}")))
                data = json.dumps(answer).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_POST = do_GET

            def log_message(self, *_a):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}", got

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def _answer(text: str, finish_reason: str = "stop") -> dict:
    return {"choices": [{"message": {"content": text}, "finish_reason": finish_reason}]}


def test_dictated_text_never_goes_through_a_proxy(monkeypatch, serve):
    proxy, leaked = serve({})
    ollama, received = serve(_answer("Здравей, свят."))
    monkeypatch.setenv("http_proxy", proxy)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    config = FlowConfig(ollama_url=ollama + "/v1/chat/completions")

    assert cleanup.clean_transcript("здравей свят", config, EMPTY).text == "Здравей, свят."
    cleanup._ollama_api("/api/show", {}, config)
    assert llm_service.is_up(config)

    assert leaked == []
    assert [path for path, _ in received] == ["/v1/chat/completions", "/api/show", "/api/version"]


def test_an_endless_answer_is_cut_and_not_used(monkeypatch, serve):
    raw = "прати доклада на мария"
    url, received = serve(_answer("Прати доклада на Мария. Прати доклада на", "length"))
    config = FlowConfig(ollama_url=url + "/v1/chat/completions")
    monkeypatch.setattr(cleanup, "_is_gemma", {config.ollama_model: True})

    result = cleanup.clean_transcript(raw, config, EMPTY)

    assert result.used_fallback and result.text == raw
    assert len(raw) < received[0][1]["max_tokens"] < 100


def test_models_that_may_think_first_get_no_answer_limit(monkeypatch, serve):
    url, received = serve(_answer("Здравей."))
    monkeypatch.setattr(cleanup, "_is_gemma", {})
    cleanup.clean_transcript("здравей", FlowConfig(ollama_url=url + "/v1/chat/completions"), EMPTY)
    assert "max_tokens" not in received[0][1]
