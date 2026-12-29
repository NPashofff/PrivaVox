"""Keep the Flow.app process as a thin parent and run the app in its child.

Flow.app's executable is a zsh script that execs python, so the process macOS
knows as "Flow" runs a binary that isn't the bundle's own — and for such a
process macOS 27 never shows a menu bar icon. A child process gets its icon,
and still uses the permissions granted to Flow.app, because macOS attributes
them to the parent that is responsible for it. So the parent must stay alive
as long as the child does.

Stdlib only: this runs before flow.app's heavy imports.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys

# An argument, not an environment variable: the app relaunches itself with
# `open`, which hands the environment on to the new instance.
CHILD_ARG = "--in-bundle-child"


def needed() -> bool:
    return bool(os.environ.get("FLOW_BUNDLE_PATH")) and CHILD_ARG not in sys.argv


def run() -> int:
    """Start the app as a child, wait for it, and return its exit code."""
    child = None

    def forward(sig, _frame):
        if child is not None:
            child.send_signal(sig)

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    child = subprocess.Popen([sys.executable, "-u", "-m", "flow.app", CHILD_ARG])
    code = child.wait()
    return code if code >= 0 else 128 - code
