"""GovorBG as an alternative to Whisper: choice, fallback, real recognition."""
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="mac only")

from flow import stt  # noqa: E402
from flow.config import FlowConfig  # noqa: E402
from flow.dictionary import EMPTY  # noqa: E402

flow_app = pytest.importorskip("flow.app", reason="mac shell deps not installed")
AUDIO = Path(__file__).resolve().parent.parent / "test_audio"
GOVORBG = FlowConfig(stt_engine="govorbg", language_mode="auto")


@pytest.fixture(autouse=True)
def _own_engines(monkeypatch):
    monkeypatch.setattr(stt, "_engines", {})


@pytest.mark.parametrize("text, mode, expected", [
    ("Отвори Docker утре", "auto", "bg"),
    ("Let's meet on Thursday", "bg", "en"),
    ("", "en", "en"),
    ("12", "auto", "bg"),
])
def test_language_comes_from_the_text(text, mode, expected):
    assert stt._language_of(text, FlowConfig(language_mode=mode)) == expected


def test_whisper_is_not_touched_when_govorbg_is_chosen(monkeypatch):
    asked = []

    class Engine:
        def transcribe(self, audio, language, prompt):
            asked.append(prompt)
            return "Здравей"

        def detect_probs(self, _audio):
            pytest.fail("GovorBG cannot detect the language")

    monkeypatch.setattr(stt, "_make_engine", lambda kind, _repo: Engine())
    r = stt.transcribe(np.zeros(16_000, np.float32), None, GOVORBG, EMPTY, accurate=True)
    assert (r["text"], r["language"], asked) == ("Здравей", "bg", [None])
    assert stt.resolve_accurate_model(GOVORBG) is None


def test_settings_round_trip(tmp_path):
    path = tmp_path / "settings.json"
    for engine, _label in flow_app._stt_engines():
        flow_app.save_settings(FlowConfig(stt_engine=engine), str(path))
        loaded = FlowConfig(stt_engine="other")
        flow_app.load_settings(loaded, str(path))
        assert loaded.stt_engine == engine
    path.write_text(json.dumps({"stt_engine": "nonsense"}))
    loaded = FlowConfig()
    flow_app.load_settings(loaded, str(path))
    assert loaded.stt_engine == "auto"


def test_turbo_is_used_for_the_final_text_too(monkeypatch):
    used = []

    class Engine:
        def transcribe(self, *_a):
            return "Здравей"

    monkeypatch.setattr(stt, "_make_engine",
                        lambda kind, repo: used.append((kind, repo)) or Engine())
    config = FlowConfig(stt_engine="whisper-turbo", language_mode="bg")
    for accurate in (False, True):
        stt.transcribe(np.zeros(16_000, np.float32), None, config, EMPTY, accurate=accurate)
    assert used == [("mlx", config.stt_model_repo)]


@pytest.mark.parametrize("accurate, govorbg, chosen, expected", [
    ("large", True, "auto", {"auto", "whisper-turbo", "govorbg"}),
    ("large", False, "whisper-turbo", {"auto", "whisper-turbo"}),
    (None, True, "auto", {"auto", "govorbg"}),
    (None, False, "auto", {"auto"}),
])
def test_only_what_is_downloaded_is_offered(monkeypatch, accurate, govorbg, chosen, expected):
    monkeypatch.setattr(stt, "resolve_accurate_model",
                        lambda c: accurate if c.stt_engine == "auto" else None)
    monkeypatch.setattr(stt, "govorbg_available", lambda: govorbg)
    assert stt.available_choices(FlowConfig(stt_engine=chosen)) == expected


def _app(engine):
    app = flow_app.FlowApp.__new__(flow_app.FlowApp)
    app.config = FlowConfig(stt_engine=engine)
    app._hud = SimpleNamespace(show=lambda *a, **k: None)
    return app


def test_whisper_takes_over_when_govorbg_does_not_start():
    app, tried = _app("govorbg"), []

    def load(config):
        tried.append(config.stt_engine)
        if config.stt_engine == "govorbg":
            raise RuntimeError("not downloaded")
        return 0.1

    assert app._load_speech(load) == 0.1
    assert tried == ["govorbg", "auto"]


def test_a_broken_whisper_is_reported():
    def load(_config):
        raise RuntimeError("broken")

    with pytest.raises(RuntimeError):
        _app("auto")._load_speech(load)


def test_freed_gpu_memory_is_not_hoarded():
    import mlx.core as mx

    from flow.platform_darwin.stt_mlx import CACHE_LIMIT_BYTES

    for mb in range(100, 500, 50):  # 2.2 GB in buffers of different sizes
        mx.eval(mx.zeros((mb, 1 << 20), dtype=mx.uint8))
    assert mx.get_cache_memory() <= CACHE_LIMIT_BYTES


def test_switching_frees_the_old_models(monkeypatch):
    freed = []
    stt._engines[("mlx", "x")] = SimpleNamespace(release=lambda: freed.append("x"))
    monkeypatch.setattr(stt, "warm_up", lambda _c: 0.0)
    stt.switch_engine(GOVORBG)
    assert freed == ["x"] and stt._engines == {}


@pytest.mark.skipif(not stt.govorbg_available(), reason="GovorBG is not downloaded")
def test_real_recognition_from_different_threads():
    """The app loads the model in one thread and uses it from two others."""
    audio = stt.load_audio(str(AUDIO / "bg_03_rambling.wav"))
    quiet = np.zeros(16_000, np.float32)
    out: dict[str, object] = {}

    def run(name, work):
        def body():
            try:
                out[name] = work()
            except Exception as e:
                out[name] = e
        t = threading.Thread(target=body)
        t.start()
        return t

    run("warm", lambda: stt.switch_engine(GOVORBG)).join()
    threads = [run("live", lambda: stt.transcribe(audio, None, GOVORBG, EMPTY)["text"]),
               run("final", lambda: stt.transcribe(audio, None, GOVORBG, EMPTY)["text"]),
               run("quiet", lambda: stt.transcribe(quiet, None, GOVORBG, EMPTY)["text"])]
    for t in threads:
        t.join()
    assert out["live"] == out["final"]
    assert "отложим срещата" in str(out["final"]), out
    assert out["quiet"] == ""
