"""Runs a ``Job``: ``python -m astrid.gui.runner job.json`` (the window starts it as a separate process).

For each recording, the command line's own ``astrid.cli.main`` with the arguments ``astrid.gui.job.command``
makes, so the numbers are the command line's; then the files for people, in the recording's folder:

- ``result.npz``, ``result.json``: what the command line writes (README, "Outputs").
- ``dff.csv``, ``delta_f.csv``: ASTRID's demixed traces, one column per ROI (dF/F0 as a fraction; dF in the
  movie's units).
- ``roi_average_dff.csv``: the plain ROI average as dF/F0 on the same baseline, for comparison.
- ``rois.csv``: each ROI's size, centre and fit outcome. ``summary.png``: the ROIs on the mean image and example
  traces. ``viewer.npz``: what the window's viewer shows. ``command.txt``: the command that repeats the fit.

Lines on stdout that start with "@" tell the window how far the run is: ``@recording i k name``, ``@total n``,
``@roi`` (one ROI fitted), ``@status text``, ``@done folder``, ``@error text``.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import shutil
import sys
import time
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from astrid.gui.inputs import Masks, mean_image, movie_shape, read_masks, roi_average
from astrid.gui.job import Job, command, recordings, shell_line

Emit = Callable[[str], None]
MAX_SUMMARY_TRACES = 8

OUTPUT_README = """ASTRID results
==============

This folder holds one folder per recording, and:
- job.json     the window's settings for this run (open the folder in the window to see them again)
- command.txt  the command lines that repeat each fit without the window
- inputs/      the ROI masks (and astrocyte territory) as the fit read them
- log.txt      the run's messages
- astrid-results.json  marks the folder as an ASTRID run's (a new run into it replaces what it lists)

Each recording's folder holds:
- dff.csv             ASTRID's demixed trace of each ROI as dF/F0, a fraction (0.5 = 50%), one column per ROI;
                      the first column is the time in seconds. An empty column: the ROI was not fitted (rois.csv
                      says why).
- delta_f.csv         the same trace as dF, in the movie's fluorescence units.
- roi_average_dff.csv the plain average of each ROI's pixels as dF/F0 on the same baseline, without demixing,
                      for comparison.
- rois.csv            each ROI's size, centre (column x and row y, in pixels from the top left, 0 = first
                      pixel) and the fit's outcome.
- summary.png         the ROIs on the mean image, and example traces (gray: plain ROI average; color: ASTRID).
- result.npz/.json    everything the command line writes, with the settings and the inputs used (see the ASTRID
                      README, "Outputs").
- viewer.npz          what the window's viewer shows (the mean image, the masks, the plain ROI averages).
- command.txt         the command line that repeats this fit.
"""
MARKER = "astrid-results.json"     # marks a folder as an ASTRID run's, with its recordings
OWN_FILES = ("job.json", "command.txt", "README.txt", "log.txt", MARKER)
PER_ROI = {"fitted": False, "converged": False, "iterations": -1, "stop": "", "error": "no pixels in the mask",
           "n_neighbours": 0, "n_unclassified": 0, "n_astro": 0, "pixels": 0, "seconds": 0.0}


# --------------------------------------------------------------------------------------------- the folder
def out_folder_problem(out: str | Path) -> str | None:
    """Why ``out`` cannot take a run's results, or None. It must be new, empty, or an earlier ASTRID run's folder
    (whose results are then replaced), so that no one's own files are overwritten."""
    p = Path(out)
    if not p.exists():
        return None
    if not p.is_dir():
        return f"{p} is a file, not a folder."
    if (p / MARKER).is_file() or not any(p.iterdir()):
        return None
    return (f"{p} already holds files that ASTRID did not make. Choose a new or empty folder (ASTRID makes it), "
            "or the folder of an earlier ASTRID run, whose results are then replaced.")


def earlier_results(out: str | Path) -> list[Path]:
    """What an earlier run wrote in ``out``, as its marker lists it: its recordings' folders, its own files and
    ``inputs``. Anything else in the folder is not ASTRID's and stays."""
    p = Path(out)
    try:
        marker = json.loads((p / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    names = [str(n) for n in marker.get("recordings", []) if str(n) and Path(str(n)).name == str(n)]
    found = [p / n for n in names if (p / n).is_dir() and n not in ("inputs", "..", ".")]
    found += [p / f for f in OWN_FILES if (p / f).is_file()]
    if (p / "inputs").is_dir():
        found.append(p / "inputs")
    return found


def remove_earlier_results(out: str | Path) -> None:
    for item in earlier_results(out):
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()


def write_marker(out: Path, job: Job, status: str) -> None:
    import astrid
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text(json.dumps({"astrid": astrid.__version__, "status": status,
                                          "recordings": [n for n, _ in recordings(job)]}, indent=1),
                              encoding="utf-8")


def roi_results(z: Any, n: int) -> dict[str, Any]:
    """The result's per-ROI arrays and the first recording's traces, for ``n`` masks. The command line leaves out
    the rows of empty masks at the end of the list (its rows go up to the last mask with pixels); they are added
    here, not fitted."""
    rec = str(z["recordings"][0])
    out: dict[str, Any] = {"recording": rec}
    for k, default in PER_ROI.items():
        a = np.asarray(z[k])
        if a.shape[0] < n:
            extra = np.array([default] * (n - a.shape[0]))
            a = np.concatenate([a, extra.astype(str) if a.dtype.kind == "U" else extra.astype(a.dtype)])
        out[k] = a
    for k in ("dff", "delta_f", "baseline", "ring"):
        a = np.asarray(z[f"{k}__{rec}"], dtype=np.float64)
        if a.shape[0] < n:
            a = np.vstack([a, np.full((n - a.shape[0], a.shape[1]), np.nan)])
        out[k] = a
    if out["dff"].shape[0] != n:
        raise RuntimeError(f"{out['dff'].shape[0]} traces for {n} masks")
    return out


# --------------------------------------------------------------------------------------------- running
def run(job: Job, emit: Emit = print) -> int:
    """Runs ``job`` into ``job.out``; 0 when every recording was fitted, 1 on an error (``@error`` says it)."""
    out = Path(job.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "log.txt", "a", encoding="utf-8") as log:
        def say(line: str) -> None:
            emit(line)
            if line != "@roi":
                log.write(f"{time.strftime('%H:%M:%S')} {line}\n")
                log.flush()                           # nothing buffered when a worker process forks
        say(f"@status ASTRID run started, results in {out}")
        try:
            _run(job, out, say)
        except BaseException as err:                  # noqa: BLE001 - every failure goes to the window
            if isinstance(err, KeyboardInterrupt):
                raise
            msg = (f"the command line refused the arguments (code {err.code})" if isinstance(err, SystemExit)
                   else f"{type(err).__name__}: {err}")
            log.write(traceback.format_exc())
            with contextlib.suppress(OSError):
                write_marker(out, job, "failed")
            say("@error " + " ".join(msg.split()))
            return 1
        write_marker(out, job, "done")
        say(f"@done {out}")
    return 0


def _run(job: Job, out: Path, say: Emit) -> None:
    problems = job.problems()
    if problems:
        raise ValueError(" ".join(problems))
    if not (out / MARKER).is_file():
        problem = out_folder_problem(out)
        if problem is not None and any(f.name != "log.txt" for f in out.iterdir()):
            raise ValueError(problem)
    write_marker(out, job, "running")
    job.save(out / "job.json")
    (out / "README.txt").write_text(OUTPUT_README, encoding="utf-8")
    recs = recordings(job)
    lines: list[str] = []
    program = command_prefix()
    windows = sys.platform == "win32"
    if job.source == "masks":
        say("@status Reading the ROI masks")
        shape = movie_shape(recs[0][1])[1:]
        for name, spec in recs[1:]:
            other = movie_shape(spec)[1:]
            if other != shape:
                raise ValueError(f"{name}: frames of {other[0]} x {other[1]} pixels, the first movie's "
                                 f"{shape[0]} x {shape[1]}; the movies must share one pixel grid")
        masks = read_masks(job.rois, shape)
        say(f"@status ROI masks: {masks.how}")
        inputs = out / "inputs"
        inputs.mkdir(exist_ok=True)
        rois_npz = inputs / "rois.npz"
        np.savez_compressed(rois_npz, rois=masks.masks, names=np.array(masks.names, dtype=str))
        terr_npz, terr_map = None, None
        if job.territory == "masks":
            terr = read_masks(job.territory_masks, shape)
            terr_npz = inputs / "territory.npz"
            np.savez_compressed(terr_npz, territory=terr.masks)
            terr_map = terr.masks.any(axis=0)
        elif job.territory == "aqua2":
            from astrid import aqua2
            terr_map = aqua2.territory(job.aqua2_files, min_events=job.min_events, gap=job.gap, shape=shape)
        shown = _as_fitted(masks, job.overlaps or "refuse")
        for i, (name, spec) in enumerate(recs):
            rec_dir = out / name
            args = command(job, spec, rec_dir, rois=f"{rois_npz}:rois",
                           territory=f"{terr_npz}:territory" if terr_npz is not None else None)
            _fit(args, i, len(recs), name, masks.masks.shape[0], say)
            _finish(rec_dir, shown, spec, terr_map, args, program, say)
            lines.append(shell_line(program, args, windows))
    else:
        from astrid import readers
        name, spec = recs[0]
        say("@status Reading the " + ("Suite2p folder" if job.source == "suite2p" else "CaImAn result"))
        if job.source == "suite2p":
            inp = readers.read_suite2p(spec, cells_only=not job.all_rois)
            names = [f"Suite2p ROI {int(k)}" for k in inp.index]
            rule = job.overlaps or "refuse"
        else:
            inp = readers.read_caiman(spec, movie=job.caiman_movie or None)
            names = [f"CaImAn component {int(k)}" for k in inp.index]
            rule = job.overlaps or "nearest"
        masks = Masks(np.asarray(inp.rois, dtype=bool), names, f"{len(names)} ROIs from {inp.source}")
        rec_dir = out / name
        args = command(job, spec, rec_dir)
        _fit(args, 0, 1, name, masks.masks.shape[0], say)
        _finish(rec_dir, _as_fitted(masks, rule), inp.movie, None, args, program, say)
        lines.append(shell_line(program, args, windows))
    (out / "command.txt").write_text(command_header(windows) + "\n".join(lines) + "\n", encoding="utf-8")


def _as_fitted(masks: Masks, rule: str) -> Masks:
    """The masks as the fit uses them: overlapping pixels given to the nearest centroid with ``nearest``."""
    if rule != "nearest":
        return masks
    from astrid.api import resolve_overlaps
    resolved, _ = resolve_overlaps(masks.masks)
    return Masks(resolved, masks.names, masks.how)


def _fit(args: list[str], i: int, k: int, name: str, n: int, say: Emit) -> None:
    from astrid import cli
    say(f"@recording {i + 1} {k} {name}")
    say(f"@status Recording {i + 1} of {k} ({name}): reading the movie and computing each pixel's baseline")
    say(f"@total {n}")
    t0 = time.time()
    with roi_ticks(say), contextlib.redirect_stdout(_Lines(say)):
        code = cli.main(args)
    if code:
        raise RuntimeError(f"the command line ended with code {code}")
    say(f"@status Recording {i + 1} of {k} ({name}) fitted in {time.time() - t0:.0f} s")


@contextlib.contextmanager
def roi_ticks(say: Emit) -> Iterator[None]:
    """``@roi`` after every ROI's fit. It wraps ``astrid.api.fit_roi``, which ``demix`` calls for each ROI;
    the result is passed on untouched. Fits in spawned worker processes (macOS and Windows, ``workers`` > 0)
    are not counted."""
    from astrid import api
    original = api.fit_roi

    def fit_roi(*args: Any, **kwargs: Any) -> Any:
        try:
            return original(*args, **kwargs)
        finally:
            say("@roi")
    api.fit_roi = fit_roi        # type: ignore[assignment]
    try:
        yield
    finally:
        api.fit_roi = original   # type: ignore[assignment]


class _Lines(io.TextIOBase):
    """A text stream that passes each complete line to ``say`` (the command line's own messages)."""

    def __init__(self, say: Emit) -> None:
        self.say, self.buf = say, ""

    def write(self, s: str) -> int:
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.strip():
                self.say(line)
        return len(s)


def python_exe() -> str:
    """The interpreter for the command lines: python.exe rather than pythonw.exe on Windows."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        return str(exe.parent / "python.exe")
    return str(exe)


def command_prefix() -> list[str]:
    """The program of the command lines: the app's own ``astrid`` command when the launcher made one (it stays
    valid when an update replaces the environment), else this Python with ``-m astrid``."""
    home = os.environ.get("ASTRID_APP_HOME")
    if home:
        shim = Path(home) / ("astrid.cmd" if sys.platform == "win32" else "astrid")
        if shim.is_file():
            return [str(shim)]
    return [python_exe(), "-m", "astrid"]


def command_header(windows: bool) -> str:
    import astrid
    mark = "rem" if windows else "#"
    return (f"{mark} Made by ASTRID {astrid.__version__}: the command that repeats each recording's fit. A later "
            f"version of ASTRID can give other numbers.\n")


# --------------------------------------------------------------------------------------------- outputs
def _finish(rec_dir: Path, masks: Masks, movie: Any, territory: np.ndarray | None, args: list[str],
            program: list[str], say: Emit) -> None:
    """The files for people in ``rec_dir`` (module docstring), from what the command line wrote there."""
    with np.load(rec_dir / "result.npz") as z:       # read whole and closed: Windows cannot delete an open file
        r = roi_results(z, masks.masks.shape[0])
    prov = json.loads((rec_dir / "result.json").read_text(encoding="utf-8"))
    rec = r["recording"]
    fps = float(prov["fps"])
    dff, delta_f, base = r["dff"], r["delta_f"], r["baseline"]
    say("@status Computing the plain ROI averages for comparison")
    plain = roi_average(movie, masks.masks)
    with np.errstate(divide="ignore", invalid="ignore"):
        plain_dff = (plain - base) / base
    t = np.arange(dff.shape[1]) / fps
    say("@status Writing the traces as CSV files")
    write_traces(rec_dir / "dff.csv", t, dff, masks.names)
    write_traces(rec_dir / "delta_f.csv", t, delta_f, masks.names)
    write_traces(rec_dir / "roi_average_dff.csv", t, plain_dff, masks.names)
    write_roi_table(rec_dir / "rois.csv", masks, r, float(prov["um_per_px"]))
    mean = mean_image(movie)
    np.savez_compressed(rec_dir / "viewer.npz", mean_image=mean, masks=masks.masks,
                        names=np.array(masks.names, dtype=str), roi_average_dff=plain_dff.astype(np.float32),
                        territory=territory if territory is not None else np.zeros((0, 0), dtype=bool),
                        fps=np.float64(fps))
    windows = sys.platform == "win32"
    (rec_dir / "command.txt").write_text(command_header(windows) + shell_line(program, args, windows) + "\n",
                                         encoding="utf-8")
    say("@status Drawing the summary picture")
    summary_figure(rec_dir / "summary.png", rec, mean, masks, t, dff, plain_dff, r["fitted"], territory)
    fitted = int(np.sum(r["fitted"]))
    say(f"@status {rec}: {fitted} of {dff.shape[0]} ROIs fitted; files in {rec_dir}")


def write_traces(path: Path, t: np.ndarray, traces: np.ndarray, names: list[str]) -> None:
    """One row per frame: the time (s), then one column per ROI; NaN (an ROI not fitted) is left empty."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_s", *names])
        cols = np.column_stack([t, np.asarray(traces, dtype=np.float64).T])
        for row in cols:
            w.writerow(["" if v != v else f"{v:.7g}" for v in row.tolist()])


def write_roi_table(path: Path, masks: Masks, z: dict[str, Any], um_per_px: float) -> None:
    keys = ("fitted", "converged", "iterations", "stop", "n_neighbours", "n_astro", "error")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["roi", "name", "pixels", "area_um2", "x", "y", "fitted", "converged", "iterations", "stop",
                    "neighbour_rois", "astrocyte_components", "not_fitted_because"])
        for i, m in enumerate(masks.masks):
            yy, xx = np.nonzero(m)
            c = {k: z[k][i] for k in keys}
            fitted = bool(c["fitted"])
            w.writerow([i + 1, masks.names[i], int(m.sum()), f"{m.sum() * um_per_px ** 2:.4g}",
                        f"{xx.mean():.1f}" if xx.size else "", f"{yy.mean():.1f}" if yy.size else "",
                        "yes" if fitted else "no", ("yes" if c["converged"] else "no") if fitted else "",
                        int(c["iterations"]) if fitted else "", str(c["stop"]) if fitted else "",
                        int(c["n_neighbours"]) if fitted else "", int(c["n_astro"]) if fitted else "",
                        "" if fitted else (str(c["error"]) or "not fitted")])


def outline_overlay(masks: np.ndarray, color: tuple[float, float, float] = (1.0, 0.85, 0.1)) -> np.ndarray:
    """(H, W, 4) RGBA image of every mask's outline (its pixels on the edge), for drawing over the mean image."""
    from scipy import ndimage as ndi
    edge = np.zeros(masks.shape[1:], dtype=bool)
    for m in masks:
        if m.any():
            edge |= m & ~ndi.binary_erosion(m)
    rgba = np.zeros((*edge.shape, 4))
    rgba[edge] = (*color, 1.0)
    return rgba


def image_limits(img: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(img, [1, 99.7]) if np.isfinite(img).any() else (0.0, 1.0)
    return float(lo), float(hi if hi > lo else lo + 1)


def summary_figure(path: Path, rec: str, mean: np.ndarray, masks: Masks, t: np.ndarray, dff: np.ndarray,
                   plain_dff: np.ndarray, fitted: np.ndarray, territory: np.ndarray | None) -> None:
    """The ROIs on the mean image, and up to ``MAX_SUMMARY_TRACES`` fitted ROIs' traces (gray: the plain ROI
    average; color: ASTRID), as dF/F0 in percent."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    import astrid
    shown = [i for i in range(dff.shape[0]) if fitted[i]][:MAX_SUMMARY_TRACES]
    fig = Figure(figsize=(13, 6.5), dpi=110, layout="constrained")
    FigureCanvasAgg(fig)
    sub = fig.subfigures(1, 2, width_ratios=[1, 1.35])
    ax = sub[0].subplots()
    lo, hi = image_limits(mean)
    ax.imshow(mean, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    if territory is not None and territory.size:
        over = np.zeros((*territory.shape, 4))
        over[territory] = (0.2, 0.9, 0.3, 0.28)
        ax.imshow(over, interpolation="nearest")
    ax.imshow(outline_overlay(masks.masks), interpolation="nearest")
    if masks.masks.shape[0] <= 200:
        for i, m in enumerate(masks.masks):
            yy, xx = np.nonzero(m)
            if xx.size:
                ax.text(xx.mean(), yy.mean(), str(i + 1), color="white" if i in shown else "0.75", fontsize=7,
                        ha="center", va="center")
    ax.set_title(f"{rec}: {int(np.sum(fitted))} of {dff.shape[0]} ROIs fitted"
                 + ("\ngreen: astrocyte territory" if territory is not None and territory.size else ""),
                 fontsize=10)
    ax.set_axis_off()
    if shown:
        axes = sub[1].subplots(len(shown), 1, sharex=True, squeeze=False)[:, 0]
        for a, i in zip(axes, shown, strict=True):
            a.plot(t, 100 * plain_dff[i], color="0.6", lw=0.6, label="plain ROI average")
            a.plot(t, 100 * dff[i], color="tab:red", lw=0.7, label="ASTRID")
            a.set_ylabel(f"ROI {i + 1}\n(%)", fontsize=8, rotation=0, ha="right", va="center")
            a.tick_params(labelsize=7)
            a.spines[["top", "right"]].set_visible(False)
        axes[0].legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
        axes[0].set_title(r"$\Delta F/F_0$ (%) of the first fitted ROIs", fontsize=10)
        axes[-1].set_xlabel("Time (s)", fontsize=9)
    fig.suptitle(f"ASTRID {astrid.__version__}", fontsize=8, x=0.99, ha="right")
    fig.savefig(path)


# --------------------------------------------------------------------------------------------- entry
def _stdout(line: str) -> None:
    stream = sys.__stdout__
    if stream is not None:
        stream.write(line + "\n")
        stream.flush()


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m astrid.gui.runner JOB.json", file=sys.stderr)
        return 2
    return run(Job.load(args[0]), emit=_stdout)


if __name__ == "__main__":       # the guard also keeps spawned worker processes from running a job
    raise SystemExit(main())
