"""The Flow.app parent process (flow/platform_darwin/bundle_host.py)."""

import os
import signal
import subprocess
import sys
import time

import pytest

from flow.platform_darwin import bundle_host

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="mac only")


def test_needed_only_for_the_bundle_process(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["app.py"])
    monkeypatch.delenv("FLOW_BUNDLE_PATH", raising=False)
    assert not bundle_host.needed()                      # dev run
    monkeypatch.setenv("FLOW_BUNDLE_PATH", "/Applications/Flow.app")
    assert bundle_host.needed()                          # started by the bundle
    monkeypatch.setattr(sys, "argv", ["app.py", bundle_host.CHILD_ARG])
    assert not bundle_host.needed()                      # the child itself


def _parent(tmp_path, child_code):
    """Run bundle_host.run() with a stub `flow.app` as the child."""
    pkg = tmp_path / "flow"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "app.py").write_text(child_code)
    code = (f"import sys, os; sys.path.insert(0, {os.getcwd()!r});"
            "from flow.platform_darwin import bundle_host; sys.path.pop(0);"
            f"os.chdir({str(tmp_path)!r}); sys.exit(bundle_host.run())")
    return subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)


def test_exit_code_and_argument(tmp_path):
    p = _parent(tmp_path, "import sys; print(sys.argv[1:], flush=True); sys.exit(3)")
    out, _ = p.communicate(timeout=20)
    assert out.strip() == str([bundle_host.CHILD_ARG]) and p.returncode == 3


def test_sigterm_reaches_the_child(tmp_path):
    p = _parent(tmp_path, (
        "import signal, sys, time\n"
        "signal.signal(signal.SIGTERM, lambda *_: (print('stopped', flush=True), sys.exit(0)))\n"
        "print('up', flush=True)\ntime.sleep(20)\n"))
    assert p.stdout.readline().strip() == "up"
    time.sleep(0.2)
    p.send_signal(signal.SIGTERM)
    out, _ = p.communicate(timeout=10)
    assert out.strip() == "stopped" and p.returncode == 0
