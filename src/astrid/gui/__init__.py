"""ASTRID's window: run ASTRID on one's own data and look at the traces, without the command line.

    astrid-gui                    # or: python -m astrid.gui
    astrid-gui RESULTS_FOLDER     # open a run's results
    astrid-gui --self-test        # fit a small synthetic recording and check the result

The window builds the command line's own arguments (``astrid.gui.job``) and runs them in a separate process
(``astrid.gui.runner``), so a run from the window gives the command line's numbers, and each run's folder holds
the commands that repeat it. It needs the ``gui`` extra (matplotlib, tifffile, roifile) and Tk, which comes with
Python. The launchers in the repository's ``app/`` folder install all of it on a computer without Python, and
open the window with ``app/support/open_window.py``, which waits for the ``logs/window-up`` file the window
writes once it runs (``app_home``).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def app_home() -> Path:
    """The folder of the app's environment and logs: ``ASTRID_APP_HOME`` if set (the launchers set it), else the
    platform's place for per-user application data."""
    env = os.environ.get("ASTRID_APP_HOME")
    if env:
        return Path(env)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "ASTRID"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ASTRID"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "astrid"


def log_dir() -> Path:
    d = app_home() / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def window_check() -> int:
    """The window's parts without showing it: Tk, the window's theme and fonts, matplotlib's Tk canvas, and the
    readers' packages. 0 when they work (the self-test's second half; the fit alone would not notice a broken Tk)."""
    try:
        import tkinter as tk

        import h5py  # noqa: F401
        import roifile  # noqa: F401
        import tifffile  # noqa: F401
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        from astrid.gui import theme
        theme.load_fonts()
        root = tk.Tk()
        root.withdraw()
        theme.apply(root)
        fig = Figure(figsize=(2, 2))
        fig.add_subplot().plot([0, 1], [0, 1])
        canvas = FigureCanvasTkAgg(fig, master=root)
        canvas.draw()
        root.update()
        version = root.tk.call("info", "patchlevel")
        root.destroy()
    except Exception as err:  # noqa: BLE001 - reported as a failed check
        print(f"ASTRID window check FAILED: {type(err).__name__}: {err}")
        return 1
    print(f"ASTRID window check passed (Tk {version}).")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="astrid-gui", description="ASTRID's window: run ASTRID on your own data.")
    ap.add_argument("results", nargs="?", help="a results folder to open")
    ap.add_argument("--self-test", action="store_true",
                    help="fit a small synthetic recording, check the result and the window's parts, without "
                         "opening the window")
    ap.add_argument("--smoke-test", metavar="FOLDER",
                    help="open the window, run the example through it, save a picture of the viewer, close")
    a = ap.parse_args(argv)
    if a.self_test:
        from astrid.gui.example import self_test
        return self_test() or window_check()
    try:
        from astrid.gui.app import run_app
        return run_app(results=a.results, smoke=a.smoke_test)
    except Exception:  # noqa: BLE001 - the window could not start: say why where it can be found
        import traceback
        text = traceback.format_exc()
        try:
            (log_dir() / "window-crash.log").write_text(text, encoding="utf-8")
        except OSError:
            pass
        print(text, file=sys.stderr)
        return 1
