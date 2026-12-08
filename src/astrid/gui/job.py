"""A run as the window describes it (``Job``) and the command-line arguments that make it (``command``).

The window never calls the fit itself: ``astrid.gui.runner`` runs ``astrid.cli.main`` with the arguments made
here, one command per movie (each recording fitted separately, as in the paper), so a run from the window gives
the command line's numbers, and the run's folder holds the commands to repeat it without the window.
"""

from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from astrid.gui.inputs import split_spec

SOURCES = ("masks", "suite2p", "caiman")
TERRITORY = ("none", "masks", "aqua2")
OVERLAPS = ("", "refuse", "nearest")      # "" = the command's default (refuse; nearest for CaImAn)

# The indicators' rise and decay time constants (s), as the paper used them (README, "Inputs").
INDICATORS: list[tuple[str, float | None, float | None]] = [
    ("GCaMP6f", 0.045, 0.142),
    ("GCaMP6m", 0.05, 0.4),
    ("GCaMP6s", 0.179, 0.550),
    ("jRGECO1a", 0.05, 0.4),
    ("Other (type the time constants)", None, None),
]
INDICATOR_NOTE = ("GCaMP6f and GCaMP6s: the values the paper used for them; GCaMP6m and jRGECO1a: the paper's values "
                  "on its datasets D1 and D6.")


@dataclass
class Job:
    """Everything the window's form holds. Paths are strings; a movie in an HDF5 file is ``file.h5:dataset``."""
    source: str = "masks"
    movies: list[str] = field(default_factory=list)
    rois: str = ""
    suite2p_folder: str = ""
    all_rois: bool = False
    caiman_file: str = ""
    caiman_movie: str = ""
    territory: str = "none"
    territory_masks: str = ""
    aqua2_files: list[str] = field(default_factory=list)
    min_events: int = 2
    gap: int | None = None
    fps: float | None = None
    um_per_px: float | None = None
    indicator: str = ""
    tau_r: float | None = None
    tau_d: float | None = None
    kappa_d: float | None = None          # None: the paper's default
    kappa_np: float | None = None
    kappa_a: float | None = None
    kappa_rho: float | None = None
    neuropil_cap: bool = True
    border_px: int = 0
    overlaps: str = ""
    workers: int = 0
    export_components: bool = False
    out: str = ""

    # ----------------------------------------------------------------------------------- saving
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Job:
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Job:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ----------------------------------------------------------------------------------- checks
    def problems(self) -> list[str]:
        """What is missing or wrong, in words for the window (empty when the job can run)."""
        out: list[str] = []
        if self.source not in SOURCES:
            out.append(f"unknown source {self.source!r}")
            return out
        if self.source == "masks":
            if not self.movies:
                out.append("Add at least one movie.")
            for m in self.movies:
                if not split_spec(m)[0].is_file():
                    out.append(f"Movie not found: {split_spec(m)[0]}")
            if not self.rois:
                out.append("Choose the ROI masks.")
            elif not split_spec(self.rois)[0].is_file():
                out.append(f"ROI masks not found: {split_spec(self.rois)[0]}")
            if self.fps is None or not self.fps > 0:
                out.append("Give the frame rate (frames per second, above 0).")
            if self.territory == "masks":
                if not self.territory_masks:
                    out.append("Choose the astrocyte territory file, or set the territory to None.")
                elif not split_spec(self.territory_masks)[0].is_file():
                    out.append(f"Territory file not found: {split_spec(self.territory_masks)[0]}")
            elif self.territory == "aqua2":
                if not self.aqua2_files:
                    out.append("Add AQuA2's result files, or set the territory to None.")
                for f in self.aqua2_files:
                    if not Path(f).is_file():
                        out.append(f"AQuA2 result not found: {f}")
            elif self.territory != "none":
                out.append(f"unknown territory choice {self.territory!r}")
        elif self.source == "suite2p":
            if not self.suite2p_folder or not (Path(self.suite2p_folder) / "ops.npy").is_file():
                out.append("Choose a Suite2p plane folder (the folder that holds ops.npy, stat.npy and data.bin).")
        elif not self.caiman_file or not Path(self.caiman_file).is_file():
            out.append("Choose CaImAn's result file (the .hdf5 file that cnm.save wrote).")
        if self.um_per_px is None:
            if self.source != "caiman":            # CaImAn's run records it
                out.append("Give the pixel size (micrometres per pixel).")
        elif not self.um_per_px > 0:
            out.append("The pixel size must be above 0.")
        if self.tau_r is None or self.tau_d is None:
            out.append("Give the indicator's rise and decay time constants (pick an indicator or type them).")
        elif not 0 < self.tau_r < self.tau_d:
            out.append("The rise time constant must be above 0 and below the decay time constant.")
        if self.border_px < 0:
            out.append("The border margin cannot be negative.")
        if self.workers < 0:
            out.append("The number of processes cannot be negative.")
        if self.overlaps not in OVERLAPS:
            out.append(f"unknown overlap rule {self.overlaps!r}")
        if not self.out:
            out.append("Choose the output folder.")
        return out


# --------------------------------------------------------------------------------------------- the commands
def number(x: float) -> str:
    """A float as the command line reads it back exactly."""
    return repr(float(x))


def recordings(job: Job) -> list[tuple[str, str]]:
    """(folder name, movie spec) per recording, in order: one per movie for masks, else the run's one movie.
    Folder names are the movies' file names without extension, made unique."""
    if job.source == "masks":
        specs = list(job.movies)
    elif job.source == "suite2p":
        specs = [job.suite2p_folder]
    else:
        specs = [job.caiman_file]
    names: list[str] = []
    for s in specs:
        p = split_spec(s)[0]
        base = p.name if job.source == "suite2p" else p.stem
        if job.source == "suite2p" and base.startswith("plane") and p.parent.parent.name:
            base = f"{p.parent.parent.name}_{base}"          # experiment/suite2p/plane0 -> experiment_plane0
        base = re.sub(r"[^\w.\-]+", "_", base).strip("._") or "recording"
        name, k = base, 2
        while name.lower() in (x.lower() for x in names):
            name, k = f"{base}_{k}", k + 1
        names.append(name)
    return list(zip(names, specs, strict=True))


def command(job: Job, movie: str, rec_dir: str | Path, rois: str | Path | None = None,
            territory: str | Path | None = None) -> list[str]:
    """The ``astrid`` command-line arguments (without the program name) that fit one recording of ``job`` into
    ``rec_dir``. For ROI masks, ``rois`` (and ``territory``) are the .npz files the runner wrote, which the
    command line reads whatever format the masks came in."""
    a: list[str]
    if job.source == "masks":
        if rois is None:
            raise ValueError("the masks' .npz file is needed for the command")
        a = ["aqua2" if job.territory == "aqua2" else "demix", "--movie", movie, "--rois", str(rois),
             "--fps", number(job.fps or 0), "--um-per-px", number(job.um_per_px or 0)]
        if job.territory == "masks":
            if territory is None:
                raise ValueError("the territory's .npz file is needed for the command")
            a += ["--territory", str(territory)]
        elif job.territory == "aqua2":
            a += ["--aqua2", *job.aqua2_files, "--min-events", str(int(job.min_events))]
            if job.gap is not None:
                a += ["--gap", str(int(job.gap))]
    elif job.source == "suite2p":
        a = ["suite2p", job.suite2p_folder, "--um-per-px", number(job.um_per_px or 0)]
        if job.all_rois:
            a.append("--all-rois")
    else:
        a = ["caiman", job.caiman_file]
        if job.caiman_movie:
            a += ["--movie-file", job.caiman_movie]
        if job.um_per_px is not None:
            a += ["--um-per-px", number(job.um_per_px)]
    a += ["--tau-r", number(job.tau_r or 0), "--tau-d", number(job.tau_d or 0)]
    for k in ("kappa_d", "kappa_np", "kappa_a", "kappa_rho"):
        v = getattr(job, k)
        if v is not None:
            a += [f"--{k.replace('_', '-')}", number(v)]
    if not job.neuropil_cap:
        a.append("--no-neuropil-cap")
    if job.border_px:
        a += ["--border-px", str(int(job.border_px))]
    if job.overlaps:
        a += ["--overlaps", job.overlaps]
    if job.workers:
        a += ["--workers", str(int(job.workers))]
    if job.export_components:
        a.append("--export-components")
    a += ["--out", str(rec_dir)]
    return a


CMD_SPECIAL = set("&()[]{}^=;!'+,`~%|<>")


def shell_line(program: list[str], args: list[str], windows: bool) -> str:
    """``program`` (e.g. ``[python, "-m", "astrid"]``) with ``args``, as one line to paste into a terminal: cmd.exe
    quoting on Windows (also an argument with &, ^, parentheses... is quoted), the shell's elsewhere."""
    argv = [*program, *args]
    if windows:
        import subprocess
        parts = []
        for a in argv:
            q = subprocess.list2cmdline([a])
            parts.append(f'"{a}"' if not q.startswith('"') and CMD_SPECIAL & set(a) else q)
        return " ".join(parts)
    import shlex
    return shlex.join(argv)
