"""The re-learning worker process must not outlive the app, however the app ends."""

import os
import subprocess
import sys
import time

import pytest

PARENT = """
import os
from tonegrain import monitor

if __name__ == "__main__":
    print(monitor._pool().submit(os.getpid).result(), flush=True)
    os._exit(0)  # what Cmd+Q does: the process ends without Python's own clean-up
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.skipif(os.name != "posix", reason="checks POSIX process ids")
def test_worker_ends_when_the_app_is_quit_abruptly(tmp_path):
    script = tmp_path / "parent.py"
    script.write_text(PARENT)
    out = tmp_path / "out.txt"
    with out.open("w") as f:  # a file, not a pipe: a surviving worker would hold a pipe open
        subprocess.run([sys.executable, str(script)], stdout=f, timeout=60, check=True)
    worker = int(out.read_text())
    deadline = time.monotonic() + 10
    while _alive(worker) and time.monotonic() < deadline:
        time.sleep(0.05)
    survived = _alive(worker)
    if survived:
        os.kill(worker, 9)
    assert not survived
