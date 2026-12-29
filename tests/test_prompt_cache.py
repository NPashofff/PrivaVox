"""cleanup.prime(): keeping the constant instruction in Ollama's prompt cache."""

from __future__ import annotations

import pytest

from flow import cleanup
from flow.config import FlowConfig
from flow.dictionary import EMPTY, Dictionary


class FakeOllama:
    """llama.cpp's behavior as traced: one checkpoint, which blocks new ones."""

    def __init__(self, checkpoint=None, template="<start_of_turn>user\n{{ .Prompt }}",
                 caches=True):
        self.checkpoint, self.template, self.reads = checkpoint, template, []
        self.caches, self.unloads = caches, 0

    def api(self, path, payload, _config):
        if path == "/api/show":
            return {"template": self.template}
        if "prompt" not in payload:  # unload
            assert payload["keep_alive"] == 0
            self.unloads += 1
            self.checkpoint = None
            return {}
        prompt = payload["prompt"]
        self.reads.append(prompt)
        hit = self.checkpoint is not None and prompt.startswith(self.checkpoint)
        useful = self.caches and hit and len(self.checkpoint) > 100
        if not hit:
            self.checkpoint = prompt if len(prompt) > 100 else None
        return {"prompt_eval_duration": int((0.06 if useful else 1.1) * 1e9)}


@pytest.fixture
def server(monkeypatch):
    def install(**kwargs):
        fake = FakeOllama(**kwargs)
        monkeypatch.setattr(cleanup, "_ollama_api", fake.api)
        monkeypatch.setattr(cleanup, "_full_read_s", {})
        monkeypatch.setattr(cleanup, "_is_gemma", {})
        monkeypatch.setattr(cleanup, "_uncacheable", set())
        return fake
    return install


CFG = FlowConfig(dictionary_path="/nonexistent")


def test_prefix_is_exactly_the_shared_part():
    for d in (EMPTY, Dictionary(("BgGPT",))):
        prefix = cleanup.prompt_prefix(CFG, d)
        for text in ("Едно", "друго нещо"):
            full = "<start_of_turn>user\n" + cleanup.build_user_message(text, d)
            assert full.startswith(prefix)
            assert full[len(prefix):].startswith("Raw: " + text)


def test_first_prime_then_cheap_checks(server):
    fake = server()
    assert cleanup.prime(CFG) and len(fake.reads) == 2
    assert cleanup.prime(CFG) and len(fake.reads) == 3


def test_misplaced_checkpoint_is_evicted(server):
    fake = server(checkpoint="<start_of_turn>")
    assert cleanup.prime(CFG) and fake.unloads == 1
    assert cleanup.prime(CFG) and fake.unloads == 1


def test_server_that_never_caches_is_tried_only_once(server):
    fake = server(caches=False)
    assert not cleanup.prime(CFG) and fake.unloads == 1
    reads = len(fake.reads)
    assert not cleanup.prime(CFG)
    assert (len(fake.reads), fake.unloads) == (reads, 1)


def test_other_model_families_are_left_alone(server):
    fake = server(template="<|im_start|>user")
    assert not cleanup.prime(CFG) and fake.reads == []


def test_prime_never_raises(monkeypatch):
    def down(*_a):
        raise ConnectionRefusedError

    monkeypatch.setattr(cleanup, "_ollama_api", down)
    monkeypatch.setattr(cleanup, "_is_gemma", {})
    assert cleanup.prime(CFG) is False
    assert not cleanup._prime_lock.locked()
