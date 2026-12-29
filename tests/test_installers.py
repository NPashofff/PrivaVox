"""The installers' and uninstallers' risky steps.

Nothing here runs an installer. The mac steps are shell functions taken out of
the scripts and run against a temporary HOME, with fake programs in PATH; the
Windows scripts cannot run here, so only what can be read from them is checked.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BOM = b"\xef\xbb\xbf"


def _script(start: str) -> Path:
    return next(p for p in ROOT.glob("*.command")
                if unicodedata.normalize("NFC", p.name).startswith(start))


INSTALL = _script("Инсталирай")
UNINSTALL = _script("Деинсталирай")


def _function(source: str, name: str) -> str:
    match = re.search(rf"^{name}\(\) +\{{(?:[^\n]*\}}$|.*?^\}}$)", source, re.M | re.S)
    assert match, f"no function {name}"
    return match.group(0)


def _shell(script: Path, functions: list[str], body: str, home: Path, path: str = "") -> str:
    """Run `body` with `functions` of `script`, in the script's own strict mode."""
    source = script.read_text(encoding="utf-8")
    code = "\n".join([
        "set -e", 'APP_SUPPORT="$HOME/Library/Application Support/Flow"',
        'HF_HUB="$HOME/.cache/huggingface/hub"', 'OLLAMA_TMP=""', "UILANG=bg",
        *re.findall(r"^SPEECH_MODELS=\(.*?^\)", source, re.M | re.S),
        *(_function(source, name) for name in functions), body])
    env = {"HOME": str(home), "PATH": f"{path}:/usr/bin:/bin" if path else "/usr/bin:/bin"}
    done = subprocess.run(["/bin/zsh", "-f", "-c", code], env=env, text=True,
                          capture_output=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return done.stdout


def _program(folder: Path, name: str, body: str) -> None:
    folder.mkdir(exist_ok=True)
    file = folder / name
    file.write_text(f"#!/bin/zsh -f\n{body}\n", encoding="utf-8")
    file.chmod(0o755)


mac_only = pytest.mark.skipif(sys.platform != "darwin", reason="macOS installers")


# --------------------------------------------------------------------------
# macOS: the running app is stopped before its files change
# --------------------------------------------------------------------------

APP = """
import os, signal, subprocess, sys, time
if "--in-bundle-child" in sys.argv:
    signal.signal(signal.SIGTERM, lambda *_: (time.sleep(0.3), os._exit(0)))
    if os.environ.get("STUCK"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    open(os.environ["READY"], "w").close()
    while True:
        time.sleep(0.05)
child = None
signal.signal(signal.SIGTERM, lambda sig, _: child and child.send_signal(sig))
child = subprocess.Popen([sys.executable, "-u", "-m", "flow.app", "--in-bundle-child"])
sys.exit(child.wait())
"""


@pytest.fixture()
def running(tmp_path):
    """start(home): a stand-in app (parent and child) under that home."""
    started = []

    def start(name: str, **env) -> tuple[Path, subprocess.Popen]:
        home = tmp_path / name
        support = home / "Library/Application Support/Flow"
        (support / "flow").mkdir(parents=True)
        (support / "flow/__init__.py").touch()
        (support / "flow/app.py").write_text(APP)
        (support / "venv/bin").mkdir(parents=True)
        python = support / "venv/bin/python"
        python.symlink_to(Path(sys.executable).resolve())
        ready = home / "ready"
        proc = subprocess.Popen(
            [str(python), "-u", "-m", "flow.app"], cwd=support, start_new_session=True,
            env={"PATH": "/usr/bin:/bin", "READY": str(ready), "PYTHONDONTWRITEBYTECODE": "1",
                 **env})
        started.append(proc)
        for _ in range(200):
            if ready.exists():
                return home, proc
            time.sleep(0.05)
        raise AssertionError("the stand-in app did not start")

    yield start
    for proc in started:
        try:
            os.killpg(proc.pid, 9)
        except ProcessLookupError:
            pass
        proc.wait()


@mac_only
@pytest.mark.parametrize("script", [INSTALL, UNINSTALL], ids=["install", "uninstall"])
def test_stop_app_stops_only_our_app(running, script):
    home, app = running("ours")
    _, other = running("somebody-else")
    out = _shell(script, ["app_pids", "stop_app"],
                 'print "before: ${#$(app_pids)}"; stop_app && print stopped; print "after: $(app_pids)"',
                 home)
    assert "stopped" in out and out.endswith("after: \n")
    assert app.wait(timeout=2) == 0       # the child ended by itself, not by KILL
    assert other.poll() is None


@mac_only
def test_stop_app_kills_a_stuck_one(running):
    home, app = running("ours", STUCK="1")
    assert "stopped" in _shell(INSTALL, ["app_pids", "stop_app"],
                               "stop_app 3 && print stopped", home)
    app.wait(timeout=2)


@mac_only
def test_stop_app_without_a_running_app(tmp_path):
    assert "stopped" in _shell(INSTALL, ["app_pids", "stop_app"],
                               "stop_app && print stopped", tmp_path)


@mac_only
def test_both_scripts_stop_the_app_the_same_way():
    sources = [p.read_text(encoding="utf-8") for p in (INSTALL, UNINSTALL)]
    for name in ("app_pids", "stop_app"):
        assert _function(sources[0], name) == _function(sources[1], name)


def test_installer_stops_the_app_before_changing_files():
    source = INSTALL.read_text(encoding="utf-8")
    stop = source.index("\nstop_app ||")
    assert stop < source.index("/scripts/sync-app-runtime.sh\"")
    assert stop < source.index('s["ollama_model"]') < source.index('rm -rf "$APP_DEST"')


# --------------------------------------------------------------------------
# macOS: the Whisper step
# --------------------------------------------------------------------------

@pytest.fixture()
def whisper_step(tmp_path):
    """run(cached, download_works) → what the installer's own step prints."""
    source = INSTALL.read_text(encoding="utf-8")
    step = source[source.index("_whisper_warm() {"):source.index("# --- 6.")]

    def run(cached: bool, download_works: bool) -> tuple[str, list[str]]:
        calls = tmp_path / "calls"
        _program(tmp_path / ".venv/bin", "python", f"""
print -r -- "offline=$HF_HUB_OFFLINE" >> "{calls}"
if [[ "$HF_HUB_OFFLINE" == 1 ]]; then exit {0 if cached else 1}; fi
exit {0 if download_works else 1}""")
        out = _shell(INSTALL, ["t", "ok"], f'FLOW_SRC="{tmp_path}"\n{step}', tmp_path)
        return out, calls.read_text().split()

    (tmp_path / ".venv").mkdir()
    return run


@mac_only
def test_whisper_is_really_downloaded(whisper_step):
    out, calls = whisper_step(cached=False, download_works=True)
    assert calls == ["offline=1", "offline="]
    assert "Whisper е наличен и зареден" in out and "(!)" not in out


@mac_only
def test_whisper_already_there(whisper_step):
    out, calls = whisper_step(cached=True, download_works=True)
    assert calls == ["offline=1"]
    assert "нищо не се тегли" in out


@mac_only
def test_failed_whisper_download_is_not_reported_as_success(whisper_step):
    out, _ = whisper_step(cached=False, download_works=False)
    assert "(!) Whisper не се свали" in out
    assert "✓" not in out


# --------------------------------------------------------------------------
# macOS: what the uninstaller removes
# --------------------------------------------------------------------------

@pytest.fixture()
def installed(tmp_path):
    support = tmp_path / "Library/Application Support/Flow"
    for name in ("venv/bin/python", "flow/app.py", "settings.json", "last-recording.wav",
                 ".requirements-runtime.txt", "dictionary.txt",
                 "recordings/a.wav", "recordings/a.json", "recordings/b.wav"):
        file = support / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("x")
    return tmp_path, support


@mac_only
def test_uninstall_keeps_dictionary_and_recordings(installed):
    home, support = installed
    assert _shell(UNINSTALL, ["recordings_count"], "recordings_count", home).strip() == "2"
    _shell(UNINSTALL, ["remove_app_support"], "remove_app_support keep", home)
    left = {str(p.relative_to(support)) for p in support.rglob("*") if p.is_file()}
    assert left == {"dictionary.txt", "recordings/a.wav", "recordings/a.json", "recordings/b.wav"}


@mac_only
def test_uninstall_removes_them_only_when_asked(installed):
    home, support = installed
    _shell(UNINSTALL, ["remove_app_support"], "remove_app_support all", home)
    assert not support.exists()


@mac_only
def test_uninstall_leaves_no_empty_folder(tmp_path):
    support = tmp_path / "Library/Application Support/Flow"
    support.mkdir(parents=True)
    (support / "settings.json").touch()
    _shell(UNINSTALL, ["remove_app_support"], "remove_app_support keep", tmp_path)
    assert not support.exists()


@mac_only
def test_uninstall_goes_on_when_its_ollama_has_already_ended(tmp_path):
    _program(tmp_path / "bin", "ollama", "exit 1")
    _program(tmp_path / "bin", "curl", "exit 1")   # no server answers
    _program(tmp_path / "bin", "sleep", "exit 0")
    out = _shell(UNINSTALL, ["ollama_up", "start_ollama", "stop_ollama"],
                 "start_ollama || true; wait; stop_ollama; print finished",
                 tmp_path, str(tmp_path / "bin"))
    assert out == "finished\n"


OLLAMA = """
case "$1" in
  ls) print "NAME  ID  SIZE  MODIFIED"
      print "todorov/bggpt:latest  aa1  2.5 GB  2 days ago"
      print "my-model:7b  bb2  4.7 GB  2 days ago"
      print "llama3.1:8b  cc3  4.9 GB  2 days ago" ;;
  rm) print -r -- "$2" >> "$HOME/ollama-removed" ;;
esac"""


@mac_only
def test_only_privavox_models_are_offered_and_only_the_picked_one_goes(tmp_path):
    hub = tmp_path / ".cache/huggingface/hub"
    turbo = hub / "models--mlx-community--whisper-large-v3-turbo"
    accurate = hub / "models--mlx-community--whisper-large-v3-mlx"
    others = [hub / "models--openai--whisper-large-v3", hub / "models--Systran--faster-whisper-tiny"]
    for model in (turbo, accurate, *others):
        (model / "blobs").mkdir(parents=True)
    _program(tmp_path / "bin", "ollama", OLLAMA)
    functions = ["speech_model_dir", "list_models", "remove_model"]

    out = _shell(UNINSTALL, functions, "list_models my-model:7b", tmp_path, str(tmp_path / "bin"))
    assert [line.split("\t")[0] for line in out.splitlines()] == [
        "hf:mlx-community/whisper-large-v3-turbo", "hf:mlx-community/whisper-large-v3-mlx",
        "ollama:todorov/bggpt:latest", "ollama:my-model:7b"]   # llama3.1 is not ours

    _shell(UNINSTALL, functions, "remove_model hf:mlx-community/whisper-large-v3-turbo\n"
           "remove_model ollama:todorov/bggpt:latest", tmp_path, str(tmp_path / "bin"))
    assert not turbo.exists()
    assert accurate.exists() and all(model.exists() for model in others)
    assert (tmp_path / "ollama-removed").read_text().split() == ["todorov/bggpt:latest"]


@mac_only
def test_picked_labels_lead_back_to_their_models(tmp_path):
    """The whole models step, with the dialog replaced by a pick of one label."""
    (tmp_path / ".cache/huggingface/hub/models--mlx-community--whisper-large-v3-turbo").mkdir(parents=True)
    _program(tmp_path / "bin", "ollama", OLLAMA)
    source = UNINSTALL.read_text(encoding="utf-8")
    step = source[source.index("typeset -A LABEL2MODEL"):source.index("\nstop_ollama\n")]
    out = _shell(UNINSTALL, ["t", "ok", "warn", "speech_model_dir", "list_models"], f"""
MODEL=my-model:7b
choose_models() {{ shift 3; print -r -- "${{(M)@:#*bggpt*}}" }}
remove_model() {{ print -r -- "REMOVE $1" }}
{step}""", tmp_path, str(tmp_path / "bin"))
    assert out.count("REMOVE") == 1 and "REMOVE ollama:todorov/bggpt:latest" in out


# --------------------------------------------------------------------------
# settings.json: what the user has set survives an update
# --------------------------------------------------------------------------

@pytest.fixture(params=["mac", "windows"])
def provision(request, tmp_path):
    """run(old bytes) → (exit code, output, folder) of the installer's own code."""
    folder = tmp_path / "Library/Application Support/Flow"
    folder.mkdir(parents=True)
    path = folder / "settings.json"
    if request.param == "mac":
        code = re.search(r"<<'PY'\n(.*?)\nPY\n", INSTALL.read_text(encoding="utf-8"), re.S).group(1)
        arguments = []
    else:
        code = re.search(r"\$provisionPy = @'\n(.*?)\n'@", _powershell("Install-PrivaVox.ps1"), re.S).group(1)
        assert code.isascii()                      # written with -Encoding ASCII
        arguments = [str(path), "new/model", "faster-whisper-cpu", "small", "bg"]

    def run(old: bytes | None, broken_disk: bool = False):
        if old is not None:
            path.write_bytes(old)
        full = "def full(*_a): raise OSError(28, 'full')\nimport json; json.dump = full\n"
        done = subprocess.run(
            [sys.executable, "-c", (full if broken_disk else "") + code, *arguments],
            env={"HOME": str(tmp_path), "FLOW_MODEL": "new/model", "FLOW_UILANG": "bg",
                 "PYTHONIOENCODING": "utf-8"},
            capture_output=True, text=True, encoding="utf-8", timeout=60)
        return done.returncode, done.stdout, folder

    run.windows = request.param == "windows"
    return run


OLD = '{"hotkey": "f13", "speaker_rhotacism": true, "language_mode": "auto"}'


@pytest.mark.parametrize("old", [OLD.encode(), BOM + OLD.encode()], ids=["plain", "notepad"])
def test_an_update_keeps_the_settings(provision, old):
    code, _, folder = provision(old)
    assert code == 0 and [p.name for p in folder.iterdir()] == ["settings.json"]
    new = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    assert new["ollama_model"] == "new/model" and new["ui_language"] == "bg"
    assert (new["hotkey"], new["speaker_rhotacism"], new["language_mode"]) == ("f13", True, "auto")


@pytest.mark.parametrize("old", [OLD.replace("}", ",}").encode(), b"[1, 2]"])
def test_an_update_puts_a_broken_settings_file_aside(provision, old):
    code, out, folder = provision(old)
    assert (folder / "settings.json.bad").read_bytes() == old
    assert json.loads((folder / "settings.json").read_text(encoding="utf-8"))["language_mode"] == "bg"
    # and says so: on Windows through the exit code
    assert code == 3 if provision.windows else (code == 0 and "settings.json.bad" in out)


def test_a_first_installation_writes_the_settings(provision):
    code, _, folder = provision(None)
    assert code == 0 and [p.name for p in folder.iterdir()] == ["settings.json"]


def test_a_failed_write_leaves_the_old_settings(provision):
    code, _, folder = provision(OLD.encode(), broken_disk=True)
    assert code not in (0, 3) and (folder / "settings.json").read_bytes() == OLD.encode()


def test_windows_installer_knows_the_exit_code_of_a_broken_file():
    source = _powershell("Install-PrivaVox.ps1")
    run = source[source.index("& $VenvPy $tmpProvision"):]
    assert run.index("$LASTEXITCODE -eq 3") < run.index("$LASTEXITCODE -ne 0")


# --------------------------------------------------------------------------
# release: everything comes from git HEAD
# --------------------------------------------------------------------------

@mac_only
def test_release_takes_the_bootstrap_scripts_from_head(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/publish-release.sh", repo / "scripts")
    for name in ("install-macos.sh", "install-windows.ps1"):
        (repo / "scripts" / name).write_text("committed\n")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com",
           "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
    for name in ("install-macos.sh", "install-windows.ps1"):
        (repo / "scripts" / name).write_text("not committed\n")

    # stands in for GitHub: keeps a copy of what it was given
    uploaded = tmp_path / "uploaded"
    uploaded.mkdir()
    _program(tmp_path / "bin", "gh", f"""
[[ "$2" == view ]] && exit 1
for a in "$@"; do if [ -f "$a" ]; then cp "$a" "{uploaded}/"; fi; done""")
    subprocess.run(["/bin/zsh", "-f", str(repo / "scripts/publish-release.sh"), "v0.0.0"],
                   check=True, capture_output=True, timeout=60,
                   env={**os.environ, "PATH": f"{tmp_path}/bin:/usr/bin:/bin"})
    assert sorted(p.name for p in uploaded.iterdir()) == [
        "PrivaVox-Windows.zip", "PrivaVox-macOS.zip", "install-macos.sh", "install-windows.ps1"]
    for name in ("install-macos.sh", "install-windows.ps1"):
        assert (uploaded / name).read_text() == "committed\n"


# --------------------------------------------------------------------------
# Windows: what can be checked without a Windows
# --------------------------------------------------------------------------

def _powershell(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8-sig")


@pytest.mark.parametrize("name", ["Install-PrivaVox.ps1", "Uninstall-PrivaVox.ps1"])
def test_scripts_run_from_disk_have_a_bom(name):
    """PowerShell 5.1 reads Cyrillic wrong without one and stops with errors."""
    raw = (ROOT / name).read_bytes()
    assert raw.startswith(BOM) and not raw.startswith(BOM * 2)


def test_one_line_install():
    raw = (ROOT / "scripts/install-windows.ps1").read_bytes()
    assert not raw.startswith(BOM)   # through irm it would become a command
    source = raw.decode("utf-8")
    # default Windows refuses to run .ps1 files in the user's own session
    assert "powershell.exe -NoProfile -ExecutionPolicy Bypass -File $installer" in source
    assert "& $installer" not in source


def test_windows_installer_stops_the_app_before_changing_files():
    source = _powershell("Install-PrivaVox.ps1")
    main = source[source.index("# ============================ инсталация"):]
    first, second = (m.start() for m in re.finditer(r"^ *Stop-PrivaVox$", main, re.M))
    assert first < main.index("& uv pip install") < second < main.index("& robocopy")
    assert second < main.index("& $VenvPy $tmpProvision")


def test_windows_scripts_find_the_app_the_same_way():
    found = [re.search(r"^function Get-PrivaVoxProcess \{.*?^\}", _powershell(name), re.M | re.S)
             for name in ("Install-PrivaVox.ps1", "Uninstall-PrivaVox.ps1")]
    assert found[0].group(0) == found[1].group(0)


def test_windows_uninstaller_names_the_models_and_keeps_personal_data():
    source = _powershell("Uninstall-PrivaVox.ps1")
    assert "$personal   = @('dictionary.txt', 'recordings')" in source
    assert "-Safe $keep" in source                 # Enter, Esc and X all keep them
    assert "Remove-Item -Recurse -Force $AppDir" not in source
    assert "'faster-whisper|whisper'" not in source   # used to match every Whisper model


@pytest.mark.parametrize("works", [True, False])
def test_windows_installer_tries_the_gpu_with_a_real_decode(tmp_path, works):
    """The probe must reach the lazy decode: a model loads without CUDA too."""
    source = _powershell("Install-PrivaVox.ps1")
    probe = re.search(r"\$probePy = @'\n(.*?)\n'@", source, re.S).group(1)
    assert probe.isascii()                         # written with -Encoding ASCII
    (tmp_path / "faster_whisper.py").write_text(f"""
class WhisperModel:
    def __init__(self, repo, device, compute_type):
        assert (repo, device, compute_type) == ("some/model", "cuda", "float16")
    def transcribe(self, audio, **_):
        def segments():
            if not {works}:
                raise RuntimeError("Library cublas64_12.dll is not found")
            yield "x"
        return segments(), None
""")
    (tmp_path / "probe.py").write_text(probe)
    done = subprocess.run([sys.executable, str(tmp_path / "probe.py"), "some/model"],
                          capture_output=True, timeout=60)
    assert (done.returncode == 0) is works
