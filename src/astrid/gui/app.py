"""The window (Tk): a form that describes a run (``astrid.gui.job.Job``), the run in a separate process
(``astrid.gui.runner``) with its progress, and a viewer of the results (the ROIs on the mean image, each ROI's
plain average against ASTRID's demixed trace)."""

from __future__ import annotations

import json
import logging
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import tkinter as tk
import traceback
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont
from typing import Any

import numpy as np

import astrid
from astrid.gui import app_home, log_dir, theme
from astrid.gui.inputs import (
    MASK_TYPES,
    MOVIE_TYPES,
    Masks,
    h5_movies,
    mean_image,
    movie_shape,
    overlap_pixels,
    read_masks,
    split_spec,
)
from astrid.gui.job import INDICATOR_NOTE, INDICATORS, Job, recordings
from astrid.gui.runner import (
    MARKER,
    earlier_results,
    image_limits,
    out_folder_problem,
    outline_overlay,
    python_exe,
    remove_earlier_results,
    roi_results,
    write_marker,
)

HELP_URL = "https://github.com/jameschengpeng/ASTRID#readme"
OTHER = INDICATORS[-1][0]
NO_WINDOW = 0x08000000                     # CREATE_NO_WINDOW: the run's process opens no console on Windows
log = logging.getLogger("astrid.gui")
NOTE_W = 430                               # the gray notes wrap at this width (pixels), so narrow screens show them
HINT = "Click an ROI on the image to show its traces."


# --------------------------------------------------------------------------------------------- small helpers
def _float(s: str) -> float | None:
    s = s.strip().replace(",", ".")
    return float(s) if s else None


def _show(x: float) -> str:
    """A number for the form, in full (30.90034 stays 30.90034; 30.0 shows as 30)."""
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def _int(s: str, default: int = 0) -> int:
    s = s.strip()
    return int(s) if s else default


def _prefs_file() -> Path:
    return app_home() / "window.json"


def load_prefs() -> dict[str, Any]:
    try:
        return dict(json.loads(_prefs_file().read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {}


def save_prefs(prefs: dict[str, Any]) -> None:
    try:
        _prefs_file().parent.mkdir(parents=True, exist_ok=True)
        _prefs_file().write_text(json.dumps(prefs, indent=1), encoding="utf-8")
    except OSError:
        log.exception("could not save the window's settings")


def open_in_file_browser(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(path)  # type: ignore[attr-defined]  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])  # noqa: S603, S607
    else:
        subprocess.Popen(["xdg-open", str(path)])  # noqa: S603, S607


def kill_tree(proc: subprocess.Popen[str]) -> None:
    """Stops the run's process and the worker processes it started."""
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True,  # noqa: S603, S607
                       creationflags=NO_WINDOW, check=False)
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()


# --------------------------------------------------------------------------------------------- the window
class App:
    """The window: a header that switches between two pages, "Set up and run" and "Results"."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.prefs = load_prefs()
        self.proc: subprocess.Popen[str] | None = None
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.run_state: dict[str, Any] = {}
        self.on_run_end: list[Any] = []
        self._setting_taus = False
        self.px = theme.apply(root).px
        theme.set_icon(root)
        theme.figure_fonts()
        root.title(f"ASTRID {astrid.__version__}")
        w, h = min(1360, root.winfo_screenwidth() - 60), min(880, root.winfo_screenheight() - 80)
        root.geometry(f"{w}x{h}")                          # as large as the screen allows, up to this
        root.minsize(min(960, w), min(600, h))
        root.protocol("WM_DELETE_WINDOW", self.close)
        if sys.platform == "darwin":
            self._menu()                                   # the Mac's menu bar; elsewhere the header's buttons
        self._header()
        self.tabs = ttk.Notebook(root, style="Bare.TNotebook")
        self.tabs.pack(fill="both", expand=True)
        gap = self.px(16)
        self.run_tab = ttk.Frame(self.tabs, style="Page.TFrame", padding=gap)
        self.results_tab = ttk.Frame(self.tabs, style="Page.TFrame", padding=gap)
        self.tabs.add(self.run_tab, text="Set up and run")
        self.tabs.add(self.results_tab, text="Results")
        self.tabs.bind("<<NotebookTabChanged>>", lambda _e: self.page.set(
            "results" if self.tabs.select() == str(self.results_tab) else "run"))
        self._form(self.run_tab)
        self.viewer = Viewer(self.results_tab, self)
        self._restore()

    # ------------------------------------------------------------------------------- header and menus
    def _header(self) -> None:
        px = self.px
        bar = ttk.Frame(self.root, padding=(px(22), px(10), px(16), px(10)))
        bar.pack(fill="x")
        ttk.Separator(self.root).pack(fill="x")
        brand = ttk.Frame(bar)
        brand.pack(side="left")
        top = ttk.Frame(brand)
        top.pack(anchor="w")
        ttk.Label(top, text="ASTRID", style="Title.TLabel").pack(side="left")
        ttk.Label(top, text=astrid.__version__, style="Muted.TLabel", font="AstridMono").pack(
            side="left", padx=(px(8), 0), pady=(px(6), 0))
        ttk.Label(brand, text="Astrocyte-informed demixing of neuronal calcium traces", style="Muted.TLabel").pack(
            anchor="w")
        nav = ttk.Frame(bar)
        nav.pack(side="left", padx=(px(36), 0))
        self.page = tk.StringVar(value="run")
        for value, text in (("run", "Set up and run"), ("results", "Results")):
            ttk.Radiobutton(nav, text=text, value=value, variable=self.page, style="Nav.Toolbutton",
                            command=self._show_page).pack(side="left", padx=(0, px(6)))
        self.b_more = ttk.Button(bar, text="More", image=self.root._astrid_chevron,  # type: ignore[attr-defined]
                                 compound="right", command=self._more_menu)
        self.b_more.pack(side="right")
        ttk.Button(bar, text="Open results...", command=lambda: self.viewer.choose_folder()).pack(
            side="right", padx=(0, px(8)))

    def _show_page(self) -> None:
        self.tabs.select(self.results_tab if self.page.get() == "results" else self.run_tab)

    def _more_menu(self) -> None:
        menu = tk.Menu(self.root, tearoff=False)
        menu.add_command(label="Load a run's settings...", command=self.load_job_file)
        menu.add_separator()
        menu.add_command(label="ASTRID's README (online)", command=lambda: webbrowser.open(HELP_URL))
        menu.add_command(label="Show the log folder", command=lambda: open_in_file_browser(self.log_dir()))
        menu.add_command(label="About ASTRID", command=self.about)
        b = self.b_more
        menu.tk_popup(b.winfo_rootx(), b.winfo_rooty() + b.winfo_height() + self.px(4))

    def _menu(self) -> None:
        bar = tk.Menu(self.root)
        files = tk.Menu(bar, tearoff=False)
        files.add_command(label="Open results folder...", command=lambda: self.viewer.choose_folder())
        files.add_command(label="Load the settings of a run...", command=self.load_job_file)
        files.add_separator()
        files.add_command(label="Quit", command=self.close)
        bar.add_cascade(label="File", menu=files)
        helpm = tk.Menu(bar, tearoff=False)
        helpm.add_command(label="ASTRID's README (online)", command=lambda: webbrowser.open(HELP_URL))
        helpm.add_command(label="Show the log folder", command=lambda: open_in_file_browser(self.log_dir()))
        helpm.add_command(label="About ASTRID", command=self.about)
        bar.add_cascade(label="Help", menu=helpm)
        self.root.config(menu=bar)

    def log_dir(self) -> Path:
        d = app_home() / "logs"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def about(self) -> None:
        messagebox.showinfo("About ASTRID", f"ASTRID {astrid.__version__}\nASTRocyte-Informed Demixing of neuronal "
                            "calcium traces.\n\nThe window runs the astrid command line; each run's folder holds the "
                            f"commands that repeat it.\n\nPython {sys.version.split()[0]}\n{HELP_URL}")

    # ------------------------------------------------------------------------------- the form
    def _form(self, tab: ttk.Frame) -> None:
        px = self.px
        tab.columnconfigure(0, weight=3)
        tab.columnconfigure(1, weight=2)
        tab.rowconfigure(0, weight=1)
        column = theme.ScrollColumn(tab, width=px(500))
        column.grid(row=0, column=0, sticky="nsew", padx=(0, px(16)))
        left = column.inner
        left.columnconfigure(0, weight=1)
        right = ttk.Frame(tab, style="Page.TFrame")
        right.grid(row=0, column=1, sticky="nsew")
        self.v: dict[str, tk.Variable] = {}
        label_w = self.label_w = tkfont.nametofont("AstridLabel").measure("ASTROCYTE TERRITORY") + px(20)
        gap = px(14)

        # 1. data
        def example_slot(head: ttk.Frame) -> None:
            self.b_example = ttk.Button(head, text="Try the example", style="Link.TButton", command=self.try_example)
            self.b_example.pack(side="right")
        outer, data, _ = theme.panel(left, "Data", "the movie and its ROIs", step="1", right=example_slot)
        outer.grid(row=0, column=0, sticky="ew")
        data.columnconfigure(0, weight=1)
        self.v["source"] = tk.StringVar(value="masks")
        theme.segmented(data, self.v["source"], [("masks", "Movie and ROI masks"), ("suite2p", "Suite2p folder"),
                                                 ("caiman", "CaImAn result")],
                        self._source_changed).grid(row=0, column=0, sticky="w", pady=(0, px(10)))

        self.masks_frame = ttk.Frame(data)
        self.masks_frame.grid(row=1, column=0, sticky="ew")
        self.masks_frame.columnconfigure(1, weight=1)
        self.masks_frame.columnconfigure(0, minsize=label_w)
        f = self.masks_frame
        self._label(f, "Movies", 0, top=True)
        well = ttk.Frame(f, style="Well.TFrame")
        well.grid(row=0, column=1, sticky="ew", pady=px(4))
        well.columnconfigure(0, weight=1)
        self.movie_list = tk.Listbox(well, height=3, activestyle="none", exportselection=False,
                                     background=theme.SURFACE2)
        self.movie_list.grid(row=0, column=0, sticky="ew", padx=px(6), pady=px(3))
        buttons = ttk.Frame(f)
        buttons.grid(row=0, column=2, sticky="n", padx=(px(8), 0), pady=px(4))
        ttk.Button(buttons, text="Add...", command=self.add_movies).pack(fill="x")
        ttk.Button(buttons, text="Remove", command=self.remove_movie).pack(fill="x", pady=(px(6), 0))
        self._note(f, 1, "TIFF, HDF5 or NPY, raw fluorescence. Several recordings of one field are each fitted on "
                   "their own.")
        self.v["rois"] = tk.StringVar()
        self._file_row(f, 2, "ROI masks", self.v["rois"], self.choose_rois)
        self._note(f, 3, "A Fiji ROI set (.zip), a label or binary image (.tif), or .npy, .npz, .mat.")
        self._label(f, "Astrocyte territory", 4)
        self.v["territory"] = tk.StringVar(value="none")
        theme.segmented(f, self.v["territory"], [("none", "None"), ("masks", "Mask file"),
                                                 ("aqua2", "AQuA2 results")],
                        self._territory_changed).grid(row=4, column=1, columnspan=2, sticky="w", pady=px(4))
        self.v["territory_masks"] = tk.StringVar()
        self.terr_row = self._file_row(f, 5, "Territory file", self.v["territory_masks"], self.choose_territory)
        self.v["aqua2"] = tk.StringVar()
        self.aqua_row = self._file_row(f, 6, "AQuA2 results", self.v["aqua2"], self.choose_aqua2)
        self.v["fps"] = tk.StringVar()
        self._entry_row(f, 7, "Frame rate", self.v["fps"], "frames per second")

        self.s2p_frame = ttk.Frame(data)
        self.s2p_frame.columnconfigure(1, weight=1)
        self.s2p_frame.columnconfigure(0, minsize=label_w)
        self.v["suite2p_folder"] = tk.StringVar()
        self._file_row(self.s2p_frame, 0, "Plane folder", self.v["suite2p_folder"], self.choose_suite2p)
        self.v["all_rois"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.s2p_frame, text="All ROIs, not only those Suite2p marks as cells",
                        variable=self.v["all_rois"]).grid(row=1, column=1, columnspan=2, sticky="w", pady=px(4))
        self._note(self.s2p_frame, 2, "Uses Suite2p's registered movie (data.bin) and frame rate.")

        self.cai_frame = ttk.Frame(data)
        self.cai_frame.columnconfigure(1, weight=1)
        self.cai_frame.columnconfigure(0, minsize=label_w)
        self.v["caiman_file"] = tk.StringVar()
        self._file_row(self.cai_frame, 0, "Result file", self.v["caiman_file"], self.choose_caiman)
        self.v["caiman_movie"] = tk.StringVar()
        self._file_row(self.cai_frame, 1, "Movie (optional)", self.v["caiman_movie"], self.choose_caiman_movie)
        self._note(self.cai_frame, 2, "Without a movie, the motion-corrected memmap the run saved.")

        # 2. recording
        outer, rec, _ = theme.panel(left, "Recording", "its scale and indicator", step="2")
        outer.grid(row=1, column=0, sticky="ew", pady=(gap, 0))
        rec.columnconfigure(1, weight=1)
        rec.columnconfigure(0, minsize=label_w)
        self.v["um_per_px"] = tk.StringVar()
        self.um_note = self._entry_row(rec, 0, "Pixel size", self.v["um_per_px"], "micrometres per pixel")
        self._label(rec, "Indicator", 1)
        self.v["indicator"] = tk.StringVar(value=INDICATORS[0][0])
        combo = ttk.Combobox(rec, textvariable=self.v["indicator"], state="readonly",
                             values=[name for name, _, _ in INDICATORS], width=30)
        combo.grid(row=1, column=1, columnspan=2, sticky="w", pady=px(4))
        combo.bind("<<ComboboxSelected>>", lambda _e: self._indicator_chosen())
        self._label(rec, "Time constants", 2)
        taus = ttk.Frame(rec)
        taus.grid(row=2, column=1, columnspan=2, sticky="w", pady=px(4))
        self.v["tau_r"], self.v["tau_d"] = tk.StringVar(), tk.StringVar()
        ttk.Label(taus, text="rise").pack(side="left")
        ttk.Entry(taus, textvariable=self.v["tau_r"], width=7).pack(side="left", padx=(px(8), px(4)))
        ttk.Label(taus, text="s", style="Muted.TLabel").pack(side="left")
        ttk.Label(taus, text="decay").pack(side="left", padx=(px(18), 0))
        ttk.Entry(taus, textvariable=self.v["tau_d"], width=7).pack(side="left", padx=(px(8), px(4)))
        ttk.Label(taus, text="s", style="Muted.TLabel").pack(side="left")
        for k in ("tau_r", "tau_d"):
            self.v[k].trace_add("write", lambda *_: self._taus_typed())
        self._note(rec, 3, INDICATOR_NOTE)

        # 3. results
        outer, res, _ = theme.panel(left, "Results", "where the run writes", step="3")
        outer.grid(row=2, column=0, sticky="ew", pady=(gap, 0))
        res.columnconfigure(1, weight=1)
        res.columnconfigure(0, minsize=label_w)
        self.v["out"] = tk.StringVar()
        self._file_row(res, 0, "Output folder", self.v["out"], self.choose_out)

        # advanced
        self.adv_shown = tk.BooleanVar(value=False)
        self.b_adv = ttk.Button(left, style="PageLink.TButton", command=self._toggle_advanced)
        self.b_adv.grid(row=3, column=0, sticky="w", pady=(px(10), 0))
        self.adv, a, _ = theme.panel(left, "Advanced settings", "the paper's defaults")
        a.columnconfigure(1, weight=1)
        defaults = astrid.Settings()
        specs = [("kappa_d", "κ drive", defaults.kappa_d), ("kappa_np", "κ neuropil", defaults.kappa_np),
                 ("kappa_a", "κ astrocyte", defaults.kappa_a), ("kappa_rho", "κ evidence", defaults.kappa_rho)]
        kappas = ttk.Frame(a)
        kappas.grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, px(6)))
        for j, (k, text, default) in enumerate(specs):
            self.v[k] = tk.StringVar(value=f"{default:g}")
            ttk.Label(kappas, text=text).pack(side="left", padx=(px(18) if j else 0, px(8)))
            ttk.Entry(kappas, textvariable=self.v[k], width=6).pack(side="left")
        self.v["neuropil_cap"] = tk.BooleanVar(value=True)
        self.v["export_components"] = tk.BooleanVar(value=False)
        checks = ttk.Frame(a)
        checks.grid(row=1, column=0, columnspan=3, sticky="w", pady=px(4))
        ttk.Checkbutton(checks, text="Neuropil cap", variable=self.v["neuropil_cap"]).pack(side="left")
        ttk.Checkbutton(checks, text="Also save every component", variable=self.v["export_components"]).pack(
            side="left", padx=(px(24), 0))
        self.v["border_px"] = tk.StringVar(value="0")
        self.v["overlaps"] = tk.StringVar(value="")
        self.v["workers"] = tk.StringVar(value="0")
        for r, (label, widget, note) in enumerate((
                ("Border margin", ttk.Entry(a, textvariable=self.v["border_px"], width=6),
                 "pixels not fitted at the edge"),
                ("Overlaps", ttk.Combobox(a, textvariable=self.v["overlaps"], state="readonly",
                                          values=["", "refuse", "nearest"], width=8),
                 "pixels in several masks: refuse, or give to the nearest ROI (empty: the command's default)"),
                ("Processes", ttk.Entry(a, textvariable=self.v["workers"], width=6),
                 f"fit ROIs in parallel (0: one at a time; this computer has {os.cpu_count()} cores)")), start=2):
            self._label(a, label, r)
            widget.grid(row=r, column=1, sticky="w", pady=px(4))
            hint = ttk.Label(a, text=note, style="Muted.TLabel", wraplength=px(NOTE_W))
            hint.grid(row=r, column=2, sticky="w", padx=(px(10), 0))
            self._fit_width(a, hint, label_w + px(110))
        a.columnconfigure(2, weight=1)
        a.columnconfigure(1, weight=0)

        # right: the run and its messages
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)
        holder: dict[str, ttk.Label] = {}

        def pill_slot(head: ttk.Frame) -> None:
            holder["pill"] = ttk.Label(head)
            holder["pill"].pack(side="right")
        outer, run, _ = theme.panel(right, "Run", right=pill_slot)
        outer.grid(row=0, column=0, sticky="ew")
        self.status_pill = holder["pill"]
        run.columnconfigure(0, weight=1)
        acts = ttk.Frame(run)
        acts.grid(row=0, column=0, sticky="ew")
        self.b_run = ttk.Button(acts, text="Run", style="Primary.TButton", command=self.start_run)
        self.b_check = ttk.Button(acts, text="Check inputs", command=self.check_inputs)
        self.b_stop = ttk.Button(acts, text="Stop", style="Danger.TButton", command=self.stop_run, state="disabled")
        self.b_run.pack(side="left")
        self.b_check.pack(side="left", padx=(px(8), 0))
        self.b_stop.pack(side="right")
        self.progress = ttk.Progressbar(run, mode="determinate", maximum=1000)
        self.progress.grid(row=1, column=0, sticky="ew", pady=(px(16), px(8)))
        self.status = tk.StringVar(value="Fill in the form, or try the example.")
        ttk.Label(run, textvariable=self.status, style="Muted.TLabel", wraplength=px(380)).grid(row=2, column=0,
                                                                                               sticky="w")
        self.set_status("ready", "Ready")
        outer, msgs, _ = theme.panel(right, "Messages", "what the run reports", pad=(px(4), px(4), px(4), px(4)))
        outer.grid(row=1, column=0, sticky="nsew", pady=(gap, 0))
        msgs.rowconfigure(0, weight=1)
        msgs.columnconfigure(0, weight=1)
        self.log_text = tk.Text(msgs, width=44, height=10, wrap="word", state="disabled", padx=px(10), pady=px(8))
        self.log_text.grid(row=0, column=0, sticky="nsew")
        theme.scrollbar(msgs, self.log_text, row=0, column=1, sticky="ns")
        self._source_changed()
        self._territory_changed()
        self._advanced_toggled()

    def _label(self, parent: ttk.Frame, text: str, row: int, top: bool = False) -> ttk.Label:
        """A field's name, in the small capitals of the theme."""
        label = ttk.Label(parent, text=text.upper(), style="Field.TLabel")
        label.grid(row=row, column=0, sticky="nw" if top else "w", padx=(0, self.px(10)),
                   pady=(self.px(10), 0) if top else 0)
        return label

    def _note(self, parent: ttk.Frame, row: int, text: str) -> ttk.Label:
        """A line of help in gray under a field, wrapped to the panel's width."""
        note = ttk.Label(parent, text=text, style="Muted.TLabel", wraplength=self.px(NOTE_W))
        note.grid(row=row, column=1, columnspan=2, sticky="w", pady=(0, self.px(6)))
        self._fit_width(parent, note, self.label_w)
        return note

    def _fit_width(self, parent: tk.Misc, label: ttk.Label, beside: int) -> None:
        """``label`` wraps at ``parent``'s width less its padding and ``beside`` (what stands to its left)."""
        pads = [int(float(str(v))) for v in parent.tk.splitlist(parent.cget("padding") or "0")] or [0]
        across = pads[0] + (pads[2] if len(pads) > 2 else pads[0])

        def fit(event: Any) -> None:
            width = max(event.width - across - beside - self.px(8), self.px(160))
            if str(label.cget("wraplength")) != str(width):          # a change of layout only when it changes
                label.configure(wraplength=width)
        parent.bind("<Configure>", fit, add="+")

    def _file_row(self, parent: ttk.Frame, row: int, label: str, var: tk.Variable, choose: Any) -> list[tk.Widget]:
        px = self.px
        w1 = self._label(parent, label, row)
        w2 = ttk.Entry(parent, textvariable=var)
        w2.grid(row=row, column=1, sticky="ew", pady=px(4))
        w3 = ttk.Button(parent, text="Browse...", command=choose)
        w3.grid(row=row, column=2, sticky="ew", padx=(px(8), 0), pady=px(4))
        return [w1, w2, w3]

    def _entry_row(self, parent: ttk.Frame, row: int, label: str, var: tk.Variable, unit: str) -> ttk.Label:
        px = self.px
        self._label(parent, label, row)
        inner = ttk.Frame(parent)
        inner.grid(row=row, column=1, columnspan=2, sticky="w", pady=px(4))
        ttk.Entry(inner, textvariable=var, width=8).pack(side="left")
        note = ttk.Label(inner, text=unit, style="Muted.TLabel")
        note.pack(side="left", padx=(px(8), 0))
        return note

    def set_status(self, kind: str, text: str) -> None:
        """The pill at the top of the Run panel: ready, busy, done, error or stopped."""
        theme.set_status(self.status_pill, kind, text)

    # ------------------------------------------------------------------------------- form behaviour
    def _source_changed(self) -> None:
        src = self.v["source"].get()
        for frame, name in ((self.masks_frame, "masks"), (self.s2p_frame, "suite2p"), (self.cai_frame, "caiman")):
            if name == src:
                frame.grid(row=1, column=0, columnspan=3, sticky="ew")
            else:
                frame.grid_remove()
        self.um_note.config(text="micrometres per pixel" + ("  (empty: the run's own)" if src == "caiman" else ""))

    def _territory_changed(self) -> None:
        t = self.v["territory"].get()
        for widgets, on in ((self.terr_row, t == "masks"), (self.aqua_row, t == "aqua2")):
            for w in widgets:
                w.grid() if on else w.grid_remove()

    def _toggle_advanced(self) -> None:
        self.adv_shown.set(not self.adv_shown.get())
        self._advanced_toggled()

    def _advanced_toggled(self) -> None:
        if self.adv_shown.get():
            self.adv.grid(row=4, column=0, sticky="ew", pady=(self.px(8), 0))
            self.b_adv.configure(text="Hide the advanced settings")
        else:
            self.adv.grid_remove()
            self.b_adv.configure(text="Show the advanced settings (the paper's defaults)")

    def _indicator_chosen(self) -> None:
        name = self.v["indicator"].get()
        for n, tr, td in INDICATORS:
            if n == name and tr is not None and td is not None:
                self._setting_taus = True
                self.v["tau_r"].set(f"{tr:g}")
                self.v["tau_d"].set(f"{td:g}")
                self._setting_taus = False

    def _taus_typed(self) -> None:
        if self._setting_taus:
            return
        name = self.v["indicator"].get()
        for n, tr, td in INDICATORS:
            if n == name and tr is not None:
                try:
                    same = _float(self.v["tau_r"].get()) == tr and _float(self.v["tau_d"].get()) == td
                except ValueError:
                    same = False
                if not same:
                    self.v["indicator"].set(OTHER)

    def _initial_dir(self, key: str = "dir") -> str:
        d = self.prefs.get(key) or ""
        return d if d and Path(d).is_dir() else str(Path.home())

    def _remember_dir(self, path: str | Path) -> None:
        p = Path(path)
        self.prefs["dir"] = str(p if p.is_dir() else p.parent)

    def add_movies(self) -> None:
        paths = filedialog.askopenfilenames(parent=self.root, title="Choose one or more movies",
                                            initialdir=self._initial_dir(), filetypes=MOVIE_TYPES)
        for p in paths:
            spec = self._movie_spec(p)
            if spec:
                self.movie_list.insert("end", spec)
                self._remember_dir(p)
        if paths and not self.v["out"].get():
            self._suggest_out()

    def _movie_spec(self, path: str) -> str | None:
        """``path``, or ``path:dataset`` for an HDF5 (or MATLAB v7.3) file, asking which dataset if several."""
        p = Path(path)
        if p.suffix.lower() not in (".h5", ".hdf5", ".mat"):
            return str(p)
        try:
            found = h5_movies(p)
        except OSError:
            messagebox.showerror("Movie", f"{p.name} is not an HDF5 file. A MATLAB movie must be saved with "
                                 "save(..., '-v7.3'); or save the movie as a TIFF.", parent=self.root)
            return None
        if not found:
            messagebox.showerror("Movie", f"{p.name} holds no 3-D dataset (frames x height x width).",
                                 parent=self.root)
            return None
        if len(found) == 1:
            return f"{p}:{found[0][0]}"
        choice = ask_choice(self.root, "Movie", f"{p.name} holds several 3-D datasets. Which is the movie?",
                            [f"{name}   {' x '.join(map(str, shape))}" for name, shape in found])
        return None if choice is None else f"{p}:{found[choice][0]}"

    def remove_movie(self) -> None:
        for i in reversed(self.movie_list.curselection()):
            self.movie_list.delete(i)

    def _suggest_out(self) -> None:
        movies = list(self.movie_list.get(0, "end"))
        if movies:
            p = split_spec(movies[0])[0]
            self.v["out"].set(str(p.parent / (f"{p.stem}_ASTRID" if len(movies) == 1 else "ASTRID_results")))

    def _choose_file(self, var: tk.Variable, title: str, types: list[tuple[str, str]]) -> None:
        p = filedialog.askopenfilename(parent=self.root, title=title, initialdir=self._initial_dir(),
                                       filetypes=types)
        if p:
            var.set(p)
            self._remember_dir(p)

    def choose_rois(self) -> None:
        self._choose_file(self.v["rois"], "Choose the ROI masks", MASK_TYPES)

    def choose_territory(self) -> None:
        self._choose_file(self.v["territory_masks"], "Choose the astrocyte territory", MASK_TYPES)

    def choose_aqua2(self) -> None:
        paths = filedialog.askopenfilenames(parent=self.root, title="Choose AQuA2's result files (.mat)",
                                            initialdir=self._initial_dir(), filetypes=[("AQuA2 results", "*.mat")])
        if paths:
            self.v["aqua2"].set("; ".join(paths))
            self._remember_dir(paths[0])

    def choose_suite2p(self) -> None:
        p = filedialog.askdirectory(parent=self.root, title="Choose a Suite2p plane folder (holding ops.npy)",
                                    initialdir=self._initial_dir())
        if p:
            self.v["suite2p_folder"].set(p)
            self._remember_dir(p)
            if not self.v["out"].get():
                self.v["out"].set(str(Path(p) / "ASTRID"))

    def choose_caiman(self) -> None:
        self._choose_file(self.v["caiman_file"], "Choose CaImAn's result file",
                          [("CaImAn results", "*.hdf5 *.h5"), ("All files", "*.*")])
        p = self.v["caiman_file"].get()
        if p and not self.v["out"].get():
            self.v["out"].set(str(Path(p).parent / f"{Path(p).stem}_ASTRID"))

    def choose_caiman_movie(self) -> None:
        self._choose_file(self.v["caiman_movie"], "Choose the motion-corrected movie", MOVIE_TYPES)

    def choose_out(self) -> None:
        p = filedialog.askdirectory(parent=self.root, title="Choose the output folder", initialdir=self._initial_dir())
        if p:
            self.v["out"].set(p)

    # ------------------------------------------------------------------------------- form <-> job
    def job(self, need_out: bool = True) -> tuple[Job | None, list[str]]:
        """The form as a ``Job``, or None and the problems. ``need_out=False``: an empty output folder is no
        problem (the check of the inputs writes nothing)."""
        g = {k: v.get() for k, v in self.v.items()}
        if not need_out and not str(g["out"]).strip():
            g["out"] = str(Path.home())
        problems: list[str] = []

        def num(key: str, label: str, kind: Any = _float) -> Any:
            try:
                return kind(str(g[key]))
            except ValueError:
                problems.append(f"{label}: not a number ({g[key]!r}).")
                return None

        defaults = astrid.Settings()
        kappas = {}
        for k in ("kappa_d", "kappa_np", "kappa_a", "kappa_rho"):
            value = num(k, k)
            kappas[k] = None if value is None or value == getattr(defaults, k) else value
        job = Job(source=str(g["source"]), movies=list(self.movie_list.get(0, "end")), rois=str(g["rois"]).strip(),
                  suite2p_folder=str(g["suite2p_folder"]).strip(), all_rois=bool(g["all_rois"]),
                  caiman_file=str(g["caiman_file"]).strip(), caiman_movie=str(g["caiman_movie"]).strip(),
                  territory=str(g["territory"]), territory_masks=str(g["territory_masks"]).strip(),
                  aqua2_files=[s.strip() for s in str(g["aqua2"]).split(";") if s.strip()],
                  fps=num("fps", "Frame rate"), um_per_px=num("um_per_px", "Pixel size"),
                  indicator=str(g["indicator"]), tau_r=num("tau_r", "Rise time constant"),
                  tau_d=num("tau_d", "Decay time constant"), neuropil_cap=bool(g["neuropil_cap"]),
                  border_px=num("border_px", "Border margin", lambda s: _int(s, 0)) or 0,
                  overlaps=str(g["overlaps"]), workers=num("workers", "Processes", lambda s: _int(s, 0)) or 0,
                  export_components=bool(g["export_components"]), out=str(g["out"]).strip(), **kappas)
        if job.source != "masks":
            job.territory = "none"
        problems += job.problems()
        return (None, problems) if problems else (job, [])

    def set_job(self, job: Job) -> None:
        """Fills the form from ``job``."""
        self.v["source"].set(job.source)
        self.movie_list.delete(0, "end")
        for m in job.movies:
            self.movie_list.insert("end", m)
        strings = {"rois": job.rois, "suite2p_folder": job.suite2p_folder, "caiman_file": job.caiman_file,
                   "caiman_movie": job.caiman_movie, "territory": job.territory,
                   "territory_masks": job.territory_masks, "aqua2": "; ".join(job.aqua2_files), "out": job.out,
                   "overlaps": job.overlaps}
        for k, s in strings.items():
            self.v[k].set(s)
        for k in ("fps", "um_per_px"):
            value = getattr(job, k)
            self.v[k].set("" if value is None else _show(value))
        self.v["indicator"].set(job.indicator if job.indicator in [n for n, _, _ in INDICATORS] else OTHER)
        self._setting_taus = True
        self.v["tau_r"].set("" if job.tau_r is None else _show(job.tau_r))
        self.v["tau_d"].set("" if job.tau_d is None else _show(job.tau_d))
        self._setting_taus = False
        defaults = astrid.Settings()
        for k in ("kappa_d", "kappa_np", "kappa_a", "kappa_rho"):
            value = getattr(job, k)
            self.v[k].set(_show(getattr(defaults, k) if value is None else value))
        self.v["neuropil_cap"].set(job.neuropil_cap)
        self.v["all_rois"].set(job.all_rois)
        self.v["export_components"].set(job.export_components)
        self.v["border_px"].set(str(job.border_px))
        self.v["workers"].set(str(job.workers))
        self._source_changed()
        self._territory_changed()

    def _restore(self) -> None:
        """The last run's recording settings (frame rate, pixel size, indicator)."""
        last = self.prefs.get("last", {})
        for k in ("fps", "um_per_px"):
            if last.get(k):
                self.v[k].set(_show(last[k]))
        name = last.get("indicator")
        if name in [n for n, _, _ in INDICATORS]:
            self.v["indicator"].set(name)
        self._indicator_chosen()
        if name == OTHER and last.get("tau_r") and last.get("tau_d"):
            self._setting_taus = True
            self.v["tau_r"].set(_show(last["tau_r"]))
            self.v["tau_d"].set(_show(last["tau_d"]))
            self._setting_taus = False

    def load_job_file(self) -> None:
        p = filedialog.askopenfilename(parent=self.root, title="Choose a run's job.json",
                                       initialdir=self._initial_dir(), filetypes=[("A run's settings", "job.json")])
        if p:
            self.set_job(Job.load(p))
            self.tabs.select(self.run_tab)

    # ------------------------------------------------------------------------------- messages
    def say(self, text: str) -> None:
        self.log_text.config(state="normal")
        self.log_text.insert("end", text + "\n")
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def busy(self, on: bool) -> None:
        for b in (self.b_example, self.b_check, self.b_run):
            b.config(state="disabled" if on else "normal")
        self.b_stop.config(state="normal" if on and self.proc is not None else "disabled")

    # ------------------------------------------------------------------------------- the example
    def try_example(self) -> None:
        folder = filedialog.askdirectory(parent=self.root, title="Choose a folder for the example's files",
                                         initialdir=self._initial_dir())
        if not folder:
            return
        from astrid.gui.example import make_example
        target = Path(folder) / "ASTRID_example"
        self.status.set("Writing the example...")
        self.root.update_idletasks()
        try:
            job = make_example(target)
        except Exception as err:  # noqa: BLE001 - shown to the user
            messagebox.showerror("Example", f"Could not write the example: {err}", parent=self.root)
            return
        self.set_job(job)
        self.say(f"Example written to {target}: a synthetic movie with five neurons, an astrocyte region and "
                 "neuropil. The form is filled in; press Run.")
        self.status.set("The example is ready: press Run.")

    # ------------------------------------------------------------------------------- checking the inputs
    def check_inputs(self) -> None:
        job, problems = self.job(need_out=False)
        if job is None:
            messagebox.showwarning("Check inputs", "\n".join(problems), parent=self.root)
            return
        self.busy(True)
        self.status.set("Reading the movie and the masks...")
        self.set_status("busy", "Checking")
        threading.Thread(target=self._check_worker, args=(job,), daemon=True).start()

    def _check_worker(self, job: Job) -> None:
        try:
            report = check(job)
            self.root.after(0, lambda: self._check_done(report, None))
        except Exception as err:  # noqa: BLE001 - shown to the user
            log.exception("check failed")
            msg = f"{type(err).__name__}: {err}"
            self.root.after(0, lambda: self._check_done(None, msg))

    def _check_done(self, report: dict[str, Any] | None, error: str | None) -> None:
        self.busy(False)
        if error is not None or report is None:
            self.status.set("The inputs could not be read.")
            self.set_status("error", "Inputs unreadable")
            messagebox.showerror("Check inputs", str(error), parent=self.root)
            return
        self.status.set("Inputs read: see the check window.")
        self.set_status("ready", "Inputs read")
        CheckWindow(self.root, report)

    # ------------------------------------------------------------------------------- running
    def start_run(self) -> None:
        job, problems = self.job()
        if job is None:
            messagebox.showwarning("Run", "\n".join(problems), parent=self.root)
            return
        out = Path(job.out)
        problem = out_folder_problem(out)
        if problem is not None:
            messagebox.showwarning("Run", problem, parent=self.root)
            return
        mat = [m for m in job.movies if split_spec(m)[0].suffix.lower() == ".mat"] if job.source == "masks" else []
        if mat and not messagebox.askyesno(
                "Run", "MATLAB files hold their frames transposed (width x height) compared with most tools. If the "
                "masks were made on the movie as MATLAB shows it, they will not sit on the cells. Did you check with "
                "Check inputs that the ROI outlines sit on the cells?", parent=self.root):
            return
        earlier = earlier_results(out)
        if earlier and not messagebox.askyesno(
                "Run", f"{out} holds an earlier run's results. Replace them?", parent=self.root):
            return
        try:
            remove_earlier_results(out)
            write_marker(out, job, "starting")
            job.save(out / "job.json")
        except OSError as err:
            messagebox.showerror("Run", f"Cannot write to {out}: {err}", parent=self.root)
            return
        self.prefs["last"] = {"fps": job.fps, "um_per_px": job.um_per_px, "indicator": job.indicator,
                              "tau_r": job.tau_r, "tau_d": job.tau_d}
        save_prefs(self.prefs)
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        if job.workers:
            env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1")
        kw: dict[str, Any] = {"creationflags": NO_WINDOW} if sys.platform == "win32" else {"start_new_session": True}
        cmd = [python_exe(), "-m", "astrid.gui.runner", str(out / "job.json")]
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,  # noqa: S603
                                         encoding="utf-8", errors="replace", bufsize=1, env=env, **kw)
        except OSError as err:
            messagebox.showerror("Run", f"Could not start the run: {err}", parent=self.root)
            return
        self.run_state = {"out": out, "rec": 0, "recs": len(recordings(job)), "total": 0, "count": 0,
                          "done": False, "error": None, "t0": time.time()}
        self.progress.config(mode="determinate", value=0)
        self.say(f"--- run started {time.strftime('%Y-%m-%d %H:%M:%S')}: results in {out}")
        self.set_status("busy", "Running")
        self.busy(True)
        threading.Thread(target=self._read_lines, args=(self.proc,), daemon=True).start()
        self.root.after(100, self._poll)

    def _read_lines(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            self.lines.put(line.rstrip("\r\n"))
        proc.wait()
        self.lines.put(None)

    def _poll(self) -> None:
        try:
            while True:
                line = self.lines.get_nowait()
                if line is None:
                    self._run_ended()
                    return
                self._handle(line)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _handle(self, line: str) -> None:
        st = self.run_state
        if line == "@roi":
            st["count"] += 1
            if self.progress["mode"] == "indeterminate":
                self.progress.stop()
                self.progress.config(mode="determinate")
            total = max(st["total"], 1)
            frac = (st["rec"] - 1 + min(st["count"] / total, 1.0)) / max(st["recs"], 1)
            self.progress.config(value=1000 * frac)
            self.status.set(f"Recording {st['rec']} of {st['recs']}: {st['count']} of {st['total']} ROIs fitted")
            return
        if line.startswith("@recording "):
            parts = line.split(" ", 3)
            st["rec"], st["recs"], st["count"] = int(parts[1]), int(parts[2]), 0
            st["t_rec"] = time.time()
            self.progress.config(mode="indeterminate")
            self.progress.start(15)
        elif line.startswith("@total "):
            st["total"] = int(line.split()[1])
        elif line.startswith("@status "):
            self.status.set(line[8:])
            self.say(line[8:])
        elif line.startswith("@done"):
            st["done"] = True
        elif line.startswith("@error "):
            st["error"] = line[7:]
            self.say("ERROR: " + line[7:])
        else:
            self.say(line)

    def _run_ended(self) -> None:
        st = self.run_state
        proc, self.proc = self.proc, None
        self.progress.stop()
        self.progress.config(mode="determinate", value=1000 if st.get("done") else self.progress["value"])
        self.busy(False)
        minutes = (time.time() - st.get("t0", time.time())) / 60
        if st.get("done"):
            self.status.set(f"Done in {minutes:.1f} min. The results are open on the Results page.")
            self.set_status("done", "Done")
            self.say(f"--- run finished in {minutes:.1f} min")
            self.viewer.load(st["out"])
            self.tabs.select(self.results_tab)
        elif st.get("stopped"):
            self.status.set("Stopped.")
            self.set_status("stopped", "Stopped")
            self.say("--- run stopped")
        else:
            code = proc.returncode if proc is not None else None
            msg = st.get("error") or f"The run ended unexpectedly (exit code {code}); see the messages."
            self.status.set("The run failed.")
            self.set_status("error", "Failed")
            self.say(f"--- run failed: {msg}")
            messagebox.showerror("Run", f"{msg}\n\nDetails are in {st['out'] / 'log.txt'}", parent=self.root)
        for fn in self.on_run_end:
            fn(bool(st.get("done")))

    def stop_run(self) -> None:
        if self.proc is not None and messagebox.askyesno("Stop", "Stop the run?", parent=self.root):
            self.run_state["stopped"] = True
            kill_tree(self.proc)

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            if not messagebox.askyesno("Quit", "A run is going on. Stop it and quit?", parent=self.root):
                return
            kill_tree(self.proc)
        save_prefs(self.prefs)
        self.root.destroy()


# --------------------------------------------------------------------------------------------- checking
def check(job: Job) -> dict[str, Any]:
    """What the check window shows: the first movie's mean image, the masks as read, the territory, and facts."""
    from astrid import readers
    facts: list[str] = []
    terr = None
    if job.source == "masks":
        spec = job.movies[0]
        t, h, w = movie_shape(spec)
        facts.append(f"Movie: {t} frames of {h} x {w} pixels" + (f", {t / job.fps:.1f} s at {job.fps:g} frames per "
                                                                   "second" if job.fps else ""))
        for other in job.movies[1:]:
            t2, h2, w2 = movie_shape(other)
            facts.append(f"  and {split_spec(other)[0].name}: {t2} frames of {h2} x {w2} pixels"
                         + ("" if (h2, w2) == (h, w) else "  <- NOT THE SAME FRAME SIZE"))
        if split_spec(spec)[0].suffix.lower() == ".mat":
            facts.append("A MATLAB file: its frames are read as stored, width x height. Check that the outlines sit "
                         "on the cells.")
        masks = read_masks(job.rois, (h, w))
        img = mean_image(spec)
        if job.territory == "masks":
            terr = read_masks(job.territory_masks, (h, w)).masks.any(axis=0)
        elif job.territory == "aqua2":
            from astrid import aqua2
            terr = aqua2.territory(job.aqua2_files, min_events=job.min_events, gap=job.gap, shape=(h, w))
    else:
        if job.source == "suite2p":
            inp = readers.read_suite2p(job.suite2p_folder, cells_only=not job.all_rois)
        else:
            inp = readers.read_caiman(job.caiman_file, movie=job.caiman_movie or None)
        t, h, w = movie_shape(inp.movie)
        facts.append(f"Movie: {t} frames of {h} x {w} pixels, {t / inp.fps:.1f} s at {inp.fps:g} frames per "
                     "second (from the run)")
        if job.source == "caiman" and inp.um_per_px and job.um_per_px is None:
            facts.append(f"Pixel size from the run: {inp.um_per_px:g} micrometres")
        masks = Masks(np.asarray(inp.rois, dtype=bool), [f"ROI {int(k)}" for k in inp.index],
                      f"{len(inp.index)} ROIs from {inp.source}")
        img = mean_image(inp.movie)
    sizes = masks.masks.reshape(masks.masks.shape[0], -1).sum(axis=1)
    um = job.um_per_px
    facts.append(f"ROI masks: {masks.how}")
    if sizes.size:
        area = (f"; {np.min(sizes) * um * um:.0f} to {np.max(sizes) * um * um:.0f} square micrometres"
                if um else "")
        facts.append(f"ROI size: {int(np.min(sizes))} to {int(np.max(sizes))} pixels{area}")
    over = overlap_pixels(masks.masks)
    if over:
        facts.append(f"{over} pixels belong to more than one ROI: the fit refuses this unless Advanced > Overlaps "
                     "is 'nearest'" + (" (the default for CaImAn)" if job.source == "caiman" else ""))
    if job.border_px:
        edge = np.ones((h, w), dtype=bool)
        b = job.border_px
        edge[b:h - b, b:w - b] = False
        n_edge = int(sum(bool((m & edge).any()) for m in masks.masks))
        facts.append(f"{n_edge} ROIs touch the {b}-pixel border margin and will not be fitted")
    if terr is not None:
        area = f" ({terr.sum() * um * um:.0f} square micrometres)" if um else ""
        facts.append(f"Astrocyte territory: {int(terr.sum())} pixels{area}")
    elif job.source == "masks":
        facts.append("No astrocyte territory: neuron-plus-neuropil demixing")
    return {"image": img, "masks": masks, "territory": terr, "facts": facts}


class CheckWindow:
    """The movie's mean image with the ROI outlines (yellow) and the territory (green), and the facts."""

    def __init__(self, parent: tk.Tk, report: dict[str, Any]) -> None:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure
        px = parent._astrid_painter.px  # type: ignore[attr-defined]
        top = tk.Toplevel(parent)
        top.title("ASTRID: check of the inputs")
        top.geometry(f"{px(860)}x{px(820)}")
        page = ttk.Frame(top, style="Page.TFrame", padding=px(14))
        page.pack(fill="both", expand=True)
        outer, facts, _ = theme.panel(page, "What was read")
        outer.pack(fill="x")
        ttk.Label(facts, text="\n".join(report["facts"]), justify="left", wraplength=px(780)).pack(anchor="w")
        terr = report["territory"]
        outer, body, head = theme.panel(page, "Mean image", "ROI outlines in yellow" + (
            ", astrocyte territory in green" if terr is not None else ""))
        outer.pack(fill="both", expand=True, pady=(px(14), 0))
        fig = Figure(figsize=(7, 6), dpi=100, layout="constrained", facecolor=theme.SURFACE)
        ax = fig.add_subplot()
        img = report["image"]
        lo, hi = image_limits(img)
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        if terr is not None:
            over = np.zeros((*terr.shape, 4))
            over[terr] = (0.2, 0.9, 0.3, 0.3)
            ax.imshow(over, interpolation="nearest")
        masks: Masks = report["masks"]
        ax.imshow(outline_overlay(masks.masks), interpolation="nearest")
        if masks.masks.shape[0] <= 300:
            for i, m in enumerate(masks.masks):
                yy, xx = np.nonzero(m)
                ax.text(xx.mean(), yy.mean(), str(i + 1), color="white", fontsize=7, ha="center", va="center")
        ax.set_axis_off()
        canvas = FigureCanvasTkAgg(fig, master=body)
        tools = theme.FigureTools(head, canvas)
        tools.frame.pack(side="right")
        canvas.get_tk_widget().configure(background=theme.SURFACE, highlightthickness=0)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()
        self.top, self.fig, self.tools = top, fig, tools


def ask_choice(parent: tk.Misc, title: str, text: str, options: list[str]) -> int | None:
    """A small dialog: pick one of ``options``; its index, or None if cancelled."""
    px = parent._root()._astrid_painter.px  # type: ignore[attr-defined]
    top = tk.Toplevel(parent)
    top.title(title)
    top.transient(parent)
    page = ttk.Frame(top, style="Page.TFrame", padding=px(14))
    page.pack(fill="both", expand=True)
    outer, body, _ = theme.panel(page)
    outer.pack(fill="both", expand=True)
    ttk.Label(body, text=text, wraplength=px(440)).pack(anchor="w", pady=(0, px(10)))
    var = tk.StringVar(value=options[0])
    ttk.Combobox(body, textvariable=var, values=options, state="readonly", width=60).pack(fill="x")
    result: list[int | None] = [None]

    def ok() -> None:
        result[0] = options.index(var.get())
        top.destroy()
    row = ttk.Frame(body)
    row.pack(anchor="e", pady=(px(14), 0))
    ttk.Button(row, text="Cancel", command=top.destroy).pack(side="left")
    ttk.Button(row, text="OK", style="Primary.TButton", command=ok).pack(side="left", padx=(px(8), 0))
    top.grab_set()
    parent.wait_window(top)
    return result[0]


# --------------------------------------------------------------------------------------------- the viewer
class Viewer:
    """The Results tab: the ROIs on the mean image (click one to pick it) and its traces."""

    def __init__(self, tab: ttk.Frame, app: App) -> None:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure
        self.app = app
        px = app.px
        self.folder: Path | None = None
        self.rec_dirs: list[Path] = []
        self.data: dict[str, Any] | None = None
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)
        outer, bar, _ = theme.panel(tab, pad=(px(12), px(10), px(14), px(10)))
        outer.grid(row=0, column=0, sticky="ew")
        bar.columnconfigure(4, weight=1)
        ttk.Button(bar, text="Open results folder...", command=self.choose_folder).grid(row=0, column=0, sticky="w")
        self.b_files = ttk.Button(bar, text="Show the files", command=self.show_files, state="disabled")
        self.b_files.grid(row=0, column=1, padx=(px(8), 0))
        ttk.Label(bar, text="RECORDING", style="Field.TLabel").grid(row=0, column=2, padx=(px(24), px(8)))
        self.rec = tk.StringVar()
        self.rec_box = ttk.Combobox(bar, textvariable=self.rec, state="readonly", width=26)
        self.rec_box.grid(row=0, column=3, sticky="w")
        self.rec_box.bind("<<ComboboxSelected>>", lambda _e: self.show_recording())
        self.fitted = ttk.Label(bar)
        self.fitted.grid(row=0, column=5, sticky="e")
        self.where = tk.StringVar(value="No results open. Run, or open a results folder.")
        ttk.Label(bar, textvariable=self.where, style="Muted.TLabel").grid(row=1, column=0, columnspan=6, sticky="w",
                                                                           pady=(px(8), 0))
        body = ttk.Panedwindow(tab, orient="horizontal")
        body.grid(row=1, column=0, sticky="nsew", pady=(px(14), 0))
        lpanel, left, _ = theme.panel(body, "ROIs", pad=(px(4), px(4), px(4), px(4)))
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self.roi_list = tk.Listbox(left, width=24, activestyle="none", exportselection=False)
        self.roi_list.grid(row=0, column=0, sticky="nsew", padx=(px(6), 0), pady=px(2))
        theme.scrollbar(left, self.roi_list, row=0, column=1, sticky="ns")
        self.roi_list.bind("<<ListboxSelect>>", lambda _e: self.show_roi())
        body.add(lpanel, weight=0)
        rpanel, right, head = theme.panel(body, "Traces")
        body.add(rpanel, weight=1)
        self.fig = Figure(figsize=(8, 6), dpi=100, layout="constrained", facecolor=theme.SURFACE)
        grid = self.fig.add_gridspec(2, 1, height_ratios=[3, 2])
        self.ax_img = self.fig.add_subplot(grid[0])
        self.ax_tr = self.fig.add_subplot(grid[1])
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        assert head is not None
        self.tools = theme.FigureTools(head, self.canvas)
        self.tools.frame.pack(side="right")
        self.info = tk.StringVar()
        self.legend = tk.StringVar(value=HINT)
        info = ttk.Label(right, textvariable=self.info, padding=(px(4), px(4), 0, 0))
        info.pack(side="bottom", fill="x")
        legend = ttk.Label(right, textvariable=self.legend, style="Muted.TLabel", padding=(px(4), 0))
        legend.pack(side="bottom", fill="x")
        right.bind("<Configure>", lambda e: [w.configure(wraplength=max(e.width - px(20), px(200)))
                                             for w in (info, legend)], add="+")
        self.canvas.get_tk_widget().configure(background=theme.SURFACE, highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self._clicked)
        self._blank()

    def _blank(self) -> None:
        for ax in (self.ax_img, self.ax_tr):
            ax.clear()
            ax.set_axis_off()
        self.canvas.draw_idle()

    def choose_folder(self) -> None:
        p = filedialog.askdirectory(parent=self.app.root, title="Choose a results folder",
                                    initialdir=self.app._initial_dir())
        if p:
            self.load(Path(p))
            self.app.tabs.select(self.app.results_tab)

    def show_files(self) -> None:
        if self.folder is not None:
            open_in_file_browser(self.folder)

    def load(self, folder: Path) -> None:
        folder = Path(folder)
        if (folder / "viewer.npz").exists():
            dirs = [folder]
        else:
            try:
                names = [str(n) for n in json.loads((folder / MARKER).read_text(encoding="utf-8"))["recordings"]]
            except (OSError, ValueError, KeyError):
                names = sorted(d.name for d in folder.iterdir() if d.is_dir())
            dirs = [folder / n for n in names if (folder / n / "viewer.npz").exists()
                    and (folder / n / "result.npz").exists()]
        if not dirs:
            messagebox.showwarning("Results", f"{folder} holds no ASTRID results (no recording folder with "
                                   "result.npz and viewer.npz).", parent=self.app.root)
            return
        self.folder, self.rec_dirs = folder, dirs
        self.rec_box["values"] = [d.name for d in dirs]
        self.rec.set(dirs[0].name)
        self.b_files.config(state="normal")
        job_file = folder / "job.json"
        if job_file.exists() and self.app.proc is None and not self.app.movie_list.size():
            try:
                self.app.set_job(Job.load(job_file))
            except (OSError, ValueError, TypeError):
                log.exception("could not read %s", job_file)
        self.show_recording()

    def show_recording(self) -> None:
        name = self.rec.get()
        d = next((x for x in self.rec_dirs if x.name == name), None)
        if d is None:
            return
        with np.load(d / "viewer.npz") as z:              # read whole and closed: Windows cannot delete an open file
            v = {k: z[k] for k in z.files}
        masks = v["masks"]
        with np.load(d / "result.npz") as z:
            r = roi_results(z, masks.shape[0])
        prov = json.loads((d / "result.json").read_text(encoding="utf-8"))
        labels = np.zeros(masks.shape[1:], dtype=np.int32)
        for i, m in enumerate(masks):
            labels[m & (labels == 0)] = i + 1
        self.data = {"dir": d, "dff": r["dff"], "plain": v["roi_average_dff"], "mean": v["mean_image"],
                     "masks": masks, "labels": labels, "names": [str(s) for s in v["names"]],
                     "territory": v["territory"] if v["territory"].size else None, "fps": float(v["fps"]),
                     "fitted": r["fitted"], "converged": r["converged"], "iterations": r["iterations"],
                     "stop": r["stop"], "error": r["error"], "um": float(prov.get("um_per_px", 0) or 0),
                     "outlines": outline_overlay(masks)}
        self.roi_list.delete(0, "end")
        for i, name in enumerate(self.data["names"]):
            mark = "" if self.data["fitted"][i] else "   (not fitted)"
            label = f"ROI {i + 1}" + ("" if name == f"ROI {i + 1}" else f"  ({name})")
            self.roi_list.insert("end", f"{label}{mark}")
        fitted = int(np.sum(self.data["fitted"]))
        n = len(self.data["names"])
        self.where.set(str(d))
        theme.set_status(self.fitted, "done" if fitted == n else "ready", f"{fitted} of {n} ROIs fitted")
        self.ax_img.clear()                                 # a new recording starts unzoomed
        first = int(np.argmax(self.data["fitted"])) if fitted else 0
        self.select(first)

    def select(self, i: int) -> None:
        self.roi_list.selection_clear(0, "end")
        self.roi_list.selection_set(i)
        self.roi_list.see(i)
        self.show_roi()

    def _clicked(self, event: Any) -> None:
        if self.data is None or event.inaxes is not self.ax_img or event.xdata is None:
            return
        if self.canvas.toolbar is not None and getattr(self.canvas.toolbar, "mode", ""):
            return                                          # zooming or panning
        x, y = int(round(event.xdata)), int(round(event.ydata))
        lab = self.data["labels"]
        if 0 <= y < lab.shape[0] and 0 <= x < lab.shape[1] and lab[y, x]:
            self.select(int(lab[y, x]) - 1)

    def show_roi(self) -> None:
        sel = self.roi_list.curselection()
        if self.data is None or not sel:
            return
        i = int(sel[0])
        d = self.data
        ax = self.ax_img
        limits = (ax.get_xlim(), ax.get_ylim()) if ax.images else None
        ax.clear()
        lo, hi = image_limits(d["mean"])
        ax.imshow(d["mean"], cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        if d["territory"] is not None:
            over = np.zeros((*d["territory"].shape, 4))
            over[d["territory"]] = (0.2, 0.9, 0.3, 0.25)
            ax.imshow(over, interpolation="nearest")
        ax.imshow(d["outlines"], interpolation="nearest")
        if d["masks"][i].any():
            ax.contour(d["masks"][i].astype(float), levels=[0.5], colors="red", linewidths=1.5)
        if limits is not None:
            ax.set_xlim(limits[0])
            ax.set_ylim(limits[1])
        self.legend.set(f"{HINT} Yellow: the ROIs. Red: the ROI shown." + (
            " Green: astrocyte territory." if d["territory"] is not None else ""))
        ax.set_axis_off()
        tr = self.ax_tr
        tr.clear()
        t = np.arange(d["dff"].shape[1]) / d["fps"]
        if d["fitted"][i]:
            tr.plot(t, 100 * d["plain"][i], color=theme.EDGE, lw=0.8, label="plain ROI average")
            tr.plot(t, 100 * d["dff"][i], color=theme.ACCENT, lw=0.9, label="ASTRID")
            tr.legend(loc="upper right", fontsize=8, frameon=False, ncol=2, labelcolor=theme.MUTED)
        else:
            tr.text(0.5, 0.5, f"Not fitted: {d['error'][i] or 'see rois.csv'}", ha="center", va="center",
                    transform=tr.transAxes, color=theme.MUTED)
        tr.set_xlabel("Time (s)", fontsize=9)
        tr.set_ylabel(r"$\Delta F/F_0$ (%)", fontsize=9)
        theme.style_axes(tr)
        name = d["names"][i]
        tr.set_title(f"ROI {i + 1}" + ("" if name == f"ROI {i + 1}" else f": {name}"), fontsize=10, loc="left",
                     fontweight="semibold", color=theme.INK)
        self.canvas.draw_idle()
        px = int(d["masks"][i].sum())
        area = f" ({px * d['um'] ** 2:.0f} square micrometres)" if d["um"] else ""
        if d["fitted"][i]:
            fit = (f"converged after {int(d['iterations'][i])} iterations" if d["converged"][i] else
                   f"stopped after {int(d['iterations'][i])} iterations ({d['stop'][i]})")
        else:
            fit = f"not fitted: {d['error'][i]}"
        label = f"ROI {i + 1}" + ("" if name == f"ROI {i + 1}" else f" ({name})")
        self.info.set(f"{label}: {px} pixels{area}; {fit}.")


# --------------------------------------------------------------------------------------------- start
def _logging() -> None:
    try:
        d = app_home() / "logs"
        d.mkdir(parents=True, exist_ok=True)
        handler: logging.Handler = logging.FileHandler(d / "window.log", encoding="utf-8")
    except OSError:
        handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger("astrid").addHandler(handler)
    logging.getLogger("astrid").setLevel(logging.INFO)
    if sys.stderr is None and isinstance(handler, logging.FileHandler):       # pythonw: no console
        sys.stderr = handler.stream
    if sys.stdout is None and isinstance(handler, logging.FileHandler):
        sys.stdout = handler.stream


def run_app(results: str | None = None, smoke: str | None = None) -> int:
    """Opens the window (and a results folder); ``smoke``: run the example through the window and save a picture
    of the viewer into that folder, then close (a test of the whole window on a new computer)."""
    _logging()
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)    # sharp text on scaled screens
        except (AttributeError, OSError):
            pass
    theme.load_fonts()                 # before Tk starts, so its font list has them from the beginning
    root = tk.Tk()
    app = App(root)

    def report(exc: type[BaseException], value: BaseException, tb: Any) -> None:
        log.error("".join(traceback.format_exception(exc, value, tb)))
        messagebox.showerror("ASTRID", f"Something went wrong: {value}\n\nDetails are in {app.log_dir()}",
                             parent=root)
    root.report_callback_exception = report  # type: ignore[method-assign]
    if sys.platform == "darwin":
        root.createcommand("::tk::mac::Quit", app.close)      # Cmd-Q asks about a run going on, as the close box
    root.lift()
    root.attributes("-topmost", True)
    root.after(400, lambda: root.attributes("-topmost", False))
    root.after(0, _signal_up)          # the launchers wait for this file before closing their terminal
    if results:
        root.after(200, lambda: app.viewer.load(Path(results)))
    outcome = {"code": 0}
    if smoke:
        _smoke(app, Path(smoke), outcome)
    root.mainloop()
    return outcome["code"]


def _signal_up() -> None:
    """``logs/window-up``: the window runs (app/support/open_window.py waits for it)."""
    try:
        (log_dir() / "window-up").write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        log.exception("could not write window-up")


def _screenshot(root: tk.Tk, path: Path) -> None:
    """A picture of the window as the screen shows it (where the system allows a program to take one)."""
    try:
        from PIL import ImageGrab
        x, y = root.winfo_rootx(), root.winfo_rooty()
        ImageGrab.grab(bbox=(x, y, x + root.winfo_width(), y + root.winfo_height())).save(path)
    except Exception:  # noqa: BLE001 - a picture is optional (macOS asks for permission first)
        log.info("no screenshot: %s", traceback.format_exc(limit=1))


def _smoke(app: App, folder: Path, outcome: dict[str, int]) -> None:
    """The example run through the window itself: the form, the run's process, the viewer."""
    from astrid.gui.example import make_example
    folder.mkdir(parents=True, exist_ok=True)
    outcome["code"] = 1

    def start() -> None:
        app.set_job(make_example(folder / "example", frames=900))
        app.root.update()
        _screenshot(app.root, folder / "window_form.png")
        app.start_run()

    def ended(ok: bool) -> None:
        def finish() -> None:
            try:
                if ok and app.viewer.data is not None:
                    app.viewer.select(0)
                    app.root.update()
                    _screenshot(app.root, folder / "window_results.png")
                    app.viewer.fig.savefig(folder / "viewer.png")
                    report = check(app.job()[0] or Job())
                    window = CheckWindow(app.root, report)
                    window.fig.savefig(folder / "check.png")
                    outcome["code"] = 0
            except Exception:  # noqa: BLE001 - recorded as a failed smoke test
                log.exception("smoke test")
            print(f"ASTRID window smoke test {'passed' if outcome['code'] == 0 else 'FAILED'}", flush=True)
            app.root.after(300, app.root.destroy)
        app.root.after(500, finish)
    app.on_run_end.append(ended)
    app.root.after(500, start)
    app.root.after(600_000, lambda: (print("ASTRID window smoke test FAILED: timeout", flush=True),
                                     app.root.destroy()))
