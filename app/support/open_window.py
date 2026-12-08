"""Opens ASTRID's window in a process of its own, so that the launcher's terminal can close, and waits until the
window is up: the window writes ``logs/window-up`` in ASTRID_APP_HOME once its event loop runs. If the window's
process ends first, its messages (``logs/window-start.log``) are printed and the exit code is 1, so the launcher
says that the window did not start.

The launchers run it with the app environment's Python (``python -I open_window.py``). It imports nothing of ASTRID,
so it takes a fraction of a second.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

UP_TIMEOUT_S = 90.0
DETACHED_PROCESS, NEW_GROUP, BREAKAWAY = 0x00000008, 0x00000200, 0x01000000


def main() -> int:
    logs = Path(os.environ["ASTRID_APP_HOME"]) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    up, log = logs / "window-up", logs / "window-start.log"
    up.unlink(missing_ok=True)
    exe = Path(sys.executable)
    kw: dict[str, object] = {"stdin": subprocess.DEVNULL, "close_fds": True}
    if sys.platform == "win32":
        if (exe.parent / "pythonw.exe").exists():
            exe = exe.parent / "pythonw.exe"
        # uv's python.exe runs this script inside a job that ends with it: the window breaks away from that job
        kw["creationflags"] = DETACHED_PROCESS | NEW_GROUP | BREAKAWAY
    else:
        kw["start_new_session"] = True
    cmd = [str(exe), "-m", "astrid.gui"]
    with open(log, "w", encoding="utf-8") as out:
        try:
            proc = subprocess.Popen(cmd, stdout=out, stderr=out, **kw)  # type: ignore[call-overload]  # noqa: S603
        except OSError:
            if sys.platform != "win32":
                raise
            kw["creationflags"] = DETACHED_PROCESS | NEW_GROUP                # a job that refuses break-away
            proc = subprocess.Popen(cmd, stdout=out, stderr=out, **kw)  # type: ignore[call-overload]  # noqa: S603
    t0 = time.monotonic()
    while time.monotonic() - t0 < UP_TIMEOUT_S:
        if up.exists():
            return 0
        code = proc.poll()
        if code is not None:
            text = log.read_text(encoding="utf-8", errors="replace").strip()
            print(f"The ASTRID window closed right away (exit code {code}). Its messages ({log}):\n{text}")
            return 1
        time.sleep(0.1)
    print("The ASTRID window is taking long to start; it may still open.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
