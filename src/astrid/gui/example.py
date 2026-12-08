"""A small synthetic recording to try the window on (``make_example``), and the check that runs after an install
(``self_test``: the example fitted end to end, its traces compared with the known neuronal signals)."""

from __future__ import annotations

import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from astrid.gui.job import Job

FPS = 30.0
UM_PER_PX = 2.0
TAU_R, TAU_D = 0.05, 0.4           # the GCaMP6m preset


def disc(shape: tuple[int, int], cy: float, cx: float, r: float) -> np.ndarray:
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def scene(seed: int = 0, frames: int = 1200, shape: tuple[int, int] = (64, 72)) -> dict[str, np.ndarray]:
    """Five neurons with sparse transients, an astrocyte region with a slow signal reaching into the patches of the
    first two, a smooth neuropil that rises and falls, and noise on a baseline of 400 (uint16, as a camera)."""
    rng = np.random.default_rng(seed)
    centres = [(18, 18), (22, 40), (44, 22), (46, 50), (16, 58)]
    rois = np.stack([disc(shape, cy, cx, 3.2) for cy, cx in centres])
    lag = np.arange(int(3 * FPS)) / FPS
    kernel = np.exp(-lag / TAU_D) - np.exp(-lag / TAU_R)
    spikes = (rng.random((len(centres), frames)) < 0.012).astype(float) * rng.uniform(0.6, 1.4, (len(centres), frames))
    neurons = np.stack([np.convolve(s, kernel)[:frames] for s in spikes]) * 120.0
    territory = disc(shape, 21, 29, 7.5) & ~rois.any(axis=0)
    astro = 60.0 * np.sin(np.pi * np.arange(frames) / (frames / 2.5)) ** 2
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    neuropil_map = 0.6 + 0.4 * np.exp(-((yy - 32) ** 2 + (xx - 36) ** 2) / (2 * 22.0 ** 2))
    neuropil = 25.0 * (1 + np.sin(2 * np.pi * np.arange(frames) / (frames / 1.7)))
    mov = 400.0 + rng.normal(0, 6, (frames, *shape))
    mov += neuropil[:, None, None] * neuropil_map[None]
    mov += astro[:, None, None] * territory[None]
    for i in range(len(centres)):
        mov += neurons[i][:, None, None] * rois[i][None]
    return {"movie": np.clip(mov, 0, 65535).round().astype(np.uint16), "rois": rois, "neurons": neurons,
            "territory": territory, "astro": astro}


def make_example(folder: str | Path, frames: int = 1200) -> Job:
    """The example's files in ``folder`` (movie.tif, rois.tif as a label image, territory.tif, truth.npz) and a
    ``Job`` that fits it into ``folder/results``."""
    import tifffile
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    sc = scene(frames=frames)
    labels = np.zeros(sc["rois"].shape[1:], dtype=np.uint16)
    for i, m in enumerate(sc["rois"]):
        labels[m] = i + 1
    tifffile.imwrite(d / "movie.tif", sc["movie"])
    tifffile.imwrite(d / "rois.tif", labels)
    tifffile.imwrite(d / "territory.tif", (sc["territory"] * 255).astype(np.uint8))
    np.savez_compressed(d / "truth.npz", neurons=sc["neurons"], astro=sc["astro"])
    (d / "README.txt").write_text(
        "A synthetic recording to try ASTRID on: five neurons (rois.tif, a label image), an astrocyte region with a "
        "slow signal (territory.tif), a neuropil and noise; 30 frames per second, 2 micrometres per pixel, the "
        "transients of GCaMP6m. truth.npz holds the neurons' own signals.\n", encoding="utf-8")
    return Job(source="masks", movies=[str(d / "movie.tif")], rois=str(d / "rois.tif"), territory="masks",
               territory_masks=str(d / "territory.tif"), fps=FPS, um_per_px=UM_PER_PX, indicator="GCaMP6m",
               tau_r=TAU_R, tau_d=TAU_D, out=str(d / "results"))


MIN_CORRELATION = 0.75   # a check of the install, not of the method: a broken install gives noise or nothing


def self_test(keep: str | Path | None = None, emit: object = print) -> int:
    """The example fitted end to end as the window fits it (``astrid.gui.runner.run``, in this process), then
    checked: every ROI fitted, every file written, each demixed trace correlated with its neuron's own signal
    above ``MIN_CORRELATION`` (about 0.86 to 1.00 on this example). 0 when it passes."""
    from astrid.gui import runner
    say = emit if callable(emit) else print
    t0 = time.time()
    tmp = Path(keep) if keep else Path(tempfile.mkdtemp(prefix="astrid-self-test-"))
    try:
        job = make_example(tmp, frames=900)
        quiet: list[str] = []
        code = runner.run(job, emit=quiet.append)
        errors = [ln[7:] for ln in quiet if ln.startswith("@error")]
        if code or errors:
            say("ASTRID self-test FAILED: " + ("; ".join(errors) or f"exit code {code}"))
            return 1
        rec = Path(job.out) / "movie"
        missing = [f for f in ("result.npz", "result.json", "dff.csv", "delta_f.csv", "roi_average_dff.csv",
                               "rois.csv", "summary.png", "viewer.npz", "command.txt") if not (rec / f).is_file()]
        with np.load(rec / "result.npz") as z, np.load(tmp / "truth.npz") as t:     # closed: the folder is removed
            dff, fitted, truth = z["dff__movie"], z["fitted"], t["neurons"]
        r = [float(np.corrcoef(dff[i], truth[i])[0, 1]) if np.all(np.isfinite(dff[i])) else float("nan")
             for i in range(truth.shape[0])]
        ok = not missing and bool(fitted.all()) and all(v > MIN_CORRELATION for v in r)
        say(f"ASTRID self-test {'passed' if ok else 'FAILED'} in {time.time() - t0:.0f} s: "
            f"{int(fitted.sum())} of {truth.shape[0]} ROIs fitted, correlation with the true signals "
            + ", ".join(f"{v:.3f}" for v in r) + (f"; missing files {missing}" if missing else ""))
        return 0 if ok else 1
    finally:
        if keep is None:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(self_test(sys.argv[1] if len(sys.argv) > 1 else None))
