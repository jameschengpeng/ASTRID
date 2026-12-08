"""Tests of the window's parts (``astrid.gui``): the mask readers, the commands it builds, the runner against the
command line, the self-test, and the window itself where a display is available."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("tifffile")

from astrid import cli  # noqa: E402
from astrid.gui import example, inputs, runner  # noqa: E402
from astrid.gui.job import Job, command, number, recordings  # noqa: E402


# --------------------------------------------------------------------------------------------- masks
def test_label_image_binary_image_and_stack() -> None:
    lab = np.zeros((10, 12), dtype=np.uint16)
    lab[1:3, 1:3] = 7
    lab[5:8, 6:9] = 2
    m = inputs.array_masks(lab, "x")
    assert m.names == ["ROI 2", "ROI 7"]                    # by label value; absent labels make no mask
    assert m.masks[0].sum() == 9 and m.masks[1].sum() == 4
    binary = (lab > 0).astype(np.uint8) * 255                # 0/255: each 4-connected region one ROI
    b = inputs.array_masks(binary, "x")
    assert b.masks.shape[0] == 2 and "binary" in b.how
    diag = np.zeros((4, 4), dtype=bool)
    diag[0, 0] = diag[1, 1] = True                           # touching corners only: two regions
    assert inputs.array_masks(diag, "x").masks.shape[0] == 2
    stack = np.zeros((3, 10, 12), dtype=np.uint8)
    stack[0, :2, :2] = 1
    s = inputs.array_masks(stack, "x")
    assert s.masks.shape == (3, 10, 12) and s.names[2] == "ROI 3"
    with pytest.raises(ValueError, match="whole numbers"):
        inputs.array_masks(np.full((4, 4), 0.5), "x")
    with pytest.raises(ValueError, match="no ROI"):
        inputs.array_masks(np.zeros((4, 4), dtype=np.uint8), "x")


def test_read_masks_formats_agree(tmp_path) -> None:
    import tifffile
    lab = np.zeros((20, 24), dtype=np.uint16)
    lab[2:6, 3:7] = 1
    lab[10:15, 12:20] = 2
    tifffile.imwrite(tmp_path / "rois.tif", lab)
    np.save(tmp_path / "rois.npy", lab)
    np.savez(tmp_path / "rois.npz", rois=np.stack([lab == 1, lab == 2]))
    a = inputs.read_masks(tmp_path / "rois.tif", (20, 24))
    for other in ("rois.npy", "rois.npz:rois"):
        assert np.array_equal(inputs.read_masks(f"{tmp_path / other}", (20, 24)).masks, a.masks)
    assert np.array_equal(cli.load_masks(str(tmp_path / "rois.npy")), a.masks)     # the command line's own reader
    with pytest.raises(ValueError, match="pixels"):
        inputs.read_masks(tmp_path / "rois.tif", (20, 25))


def test_imagej_roi_set(tmp_path) -> None:
    roifile = pytest.importorskip("roifile")
    shape = (30, 40)
    rect = roifile.ImagejRoi(roitype=roifile.ROI_TYPE.RECT, top=2, left=3, bottom=6, right=9, name="rect")
    oval = roifile.ImagejRoi(roitype=roifile.ROI_TYPE.OVAL, top=10, left=10, bottom=20, right=20, name="oval")
    square = roifile.ImagejRoi.frompoints(np.array([[25, 5], [35, 5], [35, 12], [25, 12]]))   # corners, as traced
    square.roitype, square.name = roifile.ROI_TYPE.TRACED, "traced"
    roifile.roiwrite(tmp_path / "set.zip", [rect, oval, square])
    m = inputs.read_masks(tmp_path / "set.zip", shape)
    assert m.names == ["rect", "oval", "traced"]
    expect = np.zeros((3, *shape), dtype=bool)
    expect[0, 2:6, 3:9] = True                               # rows top..bottom-1, columns left..right-1
    yy, xx = np.mgrid[:shape[0], :shape[1]] + 0.5
    expect[1] = ((xx - 15) / 5) ** 2 + ((yy - 15) / 5) ** 2 < 1
    expect[2, 5:12, 25:35] = True                            # the pixels inside the traced outline
    assert np.array_equal(m.masks, expect)
    line = roifile.ImagejRoi(roitype=roifile.ROI_TYPE.LINE, x1=1, y1=1, x2=8, y2=8, name="a line")
    roifile.roiwrite(tmp_path / "bad.zip", [rect, line])
    with pytest.raises(ValueError, match="a line"):
        inputs.read_masks(tmp_path / "bad.zip", shape)
    with pytest.raises(ValueError, match="frame size"):
        inputs.read_masks(tmp_path / "set.zip")


def test_roi_average_and_mean_image() -> None:
    rng = np.random.default_rng(1)
    movie = rng.normal(100, 5, (50, 8, 9)).astype(np.float32)
    masks = np.zeros((2, 8, 9), dtype=bool)
    masks[0, :3, :3] = True
    masks[1, 4:, 5:] = True
    avg = inputs.roi_average(movie, masks, block=7)
    for i in range(2):
        np.testing.assert_allclose(avg[i], movie[:, masks[i]].astype(np.float64).mean(axis=1), rtol=1e-12)
    np.testing.assert_allclose(inputs.mean_image(movie, max_frames=1000), movie.mean(axis=0), rtol=1e-6)


# --------------------------------------------------------------------------------------------- commands
def test_commands() -> None:
    job = Job(movies=["a/one.tif", "b/one.tif", "c/data.h5:mov"], rois="r.zip", fps=30.9, um_per_px=1.0,
              tau_r=0.05, tau_d=0.4, kappa_np=0.3, neuropil_cap=False, border_px=5, overlaps="nearest", workers=2,
              out="out")
    assert [n for n, _ in recordings(job)] == ["one", "one_2", "data"]
    a = command(job, "c/data.h5:mov", "out/data", rois="out/inputs/rois.npz:rois")
    assert a[:2] == ["demix", "--movie"] and a[a.index("--fps") + 1] == "30.9"
    assert a[a.index("--kappa-np") + 1] == "0.3" and "--kappa-d" not in a
    for flag in ("--no-neuropil-cap", "--border-px", "--overlaps", "--workers"):
        assert flag in a
    assert cli.main.__module__ == "astrid.cli"
    job.territory, job.aqua2_files, job.gap = "aqua2", ["x.mat", "y.mat"], 3
    a = command(job, "a/one.tif", "out/one", rois="r.npz")
    assert a[0] == "aqua2" and a[a.index("--aqua2") + 1:a.index("--aqua2") + 3] == ["x.mat", "y.mat"]
    assert a[a.index("--gap") + 1] == "3"
    s2p = Job(source="suite2p", suite2p_folder="exp/suite2p/plane0", um_per_px=0.8, tau_r=0.045, tau_d=0.142)
    assert recordings(s2p)[0][0] == "exp_plane0"
    assert command(s2p, "exp/suite2p/plane0", "o")[:2] == ["suite2p", "exp/suite2p/plane0"]
    assert number(0.1 + 0.2) == repr(0.1 + 0.2)              # the command line reads back the very float


def test_job_problems_and_round_trip(tmp_path) -> None:
    assert len(Job().problems()) >= 4
    job = example.make_example(tmp_path / "ex", frames=60)
    assert job.problems() == []
    job.save(tmp_path / "job.json")
    assert Job.load(tmp_path / "job.json") == job
    job.tau_r = 1.0
    assert any("rise" in p for p in job.problems())


# --------------------------------------------------------------------------------------------- runs
def test_runner_is_the_command_line(tmp_path) -> None:
    """The runner (masks read from a TIFF label image, the progress hook on) gives the arrays of the command line
    run by itself on the same masks as a .npy label image, bitwise (the fit times apart)."""
    job = example.make_example(tmp_path / "ex", frames=600)
    lines: list[str] = []
    assert runner.run(job, emit=lines.append) == 0, lines
    assert lines.count("@roi") == 5 and lines[-1].startswith("@done")
    import tifffile
    np.save(tmp_path / "rois.npy", tifffile.imread(tmp_path / "ex" / "rois.tif"))
    np.save(tmp_path / "territory.npy", tifffile.imread(tmp_path / "ex" / "territory.tif") > 0)
    own = tmp_path / "own"
    assert cli.main(["demix", "--movie", job.movies[0], "--rois", str(tmp_path / "rois.npy"), "--territory",
                     str(tmp_path / "territory.npy"), "--fps", "30", "--um-per-px", "2", "--tau-r", "0.05",
                     "--tau-d", "0.4", "--out", str(own)]) == 0
    a = np.load(Path(job.out) / "movie" / "result.npz")
    b = np.load(own / "result.npz")
    assert sorted(a.files) == sorted(b.files)
    for k in a.files:
        if k != "seconds":
            assert np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f"), k
    rec = Path(job.out) / "movie"
    with open(rec / "dff.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["time_s", "ROI 1", "ROI 2", "ROI 3", "ROI 4", "ROI 5"]
    table = np.array([[float(v) for v in r] for r in rows[1:]])
    np.testing.assert_allclose(table[:, 1:].T, a["dff__movie"], rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(table[:, 0], np.arange(600) / 30.0, rtol=1e-6, atol=1e-9)
    prov = json.loads((rec / "result.json").read_text(encoding="utf-8"))
    assert prov["n_fitted"] == 5
    v = np.load(rec / "viewer.npz")
    base = a["baseline__movie"]
    plain = inputs.roi_average(job.movies[0], v["masks"])
    np.testing.assert_allclose(v["roi_average_dff"], ((plain - base) / base).astype(np.float32))
    line = (Path(job.out) / "command.txt").read_text(encoding="utf-8")
    assert "-m astrid demix" in line and "rois.npz:rois" in line


def test_progress_hook_restores_the_fit() -> None:
    from astrid import api
    original = api.fit_roi
    seen: list[str] = []
    with runner.roi_ticks(seen.append):
        assert api.fit_roi is not original
    assert api.fit_roi is original


def test_failure_is_reported(tmp_path) -> None:
    job = example.make_example(tmp_path / "ex", frames=60)
    job.rois = str(tmp_path / "missing.tif")
    lines: list[str] = []
    assert runner.run(job, emit=lines.append) == 1
    assert lines[-1].startswith("@error") and "missing.tif" in lines[-1]


def test_self_test(tmp_path) -> None:
    said: list[str] = []
    assert example.self_test(keep=tmp_path, emit=said.append) == 0, said
    assert said[-1].startswith("ASTRID self-test passed")


# --------------------------------------------------------------------------------------------- the window
def test_window_builds_the_job(tmp_path, monkeypatch) -> None:
    tk = pytest.importorskip("tkinter")
    monkeypatch.setenv("ASTRID_APP_HOME", str(tmp_path / "home"))
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        from astrid.gui.app import App
        app = App(root)
        job = example.make_example(tmp_path / "ex", frames=60)
        app.set_job(job)
        back, problems = app.job()
        assert problems == [] and back == job
        app.v["tau_r"].set("0.06")                         # a typed time constant: the indicator becomes "Other"
        assert app.v["indicator"].get().startswith("Other")
        app.v["fps"].set("thirty")
        assert app.job()[0] is None and any("Frame rate" in p for p in app.job()[1])
    finally:
        root.destroy()


# --------------------------------------------------------------------------------------------- the review's cases
def test_caiman_through_the_runner(tmp_path) -> None:
    """CaImAn's memmap reads only slices of frames: the mean image and the check read it so."""
    from test_inputs import write_caiman
    from test_package import scene
    path, _ = write_caiman(tmp_path, scene(t=300))
    job = Job(source="caiman", caiman_file=str(path), tau_r=0.05, tau_d=0.4, out=str(tmp_path / "out"))
    lines: list[str] = []
    assert runner.run(job, emit=lines.append) == 0, lines
    rec = tmp_path / "out" / "cnm"
    for f in ("dff.csv", "rois.csv", "viewer.npz", "summary.png"):
        assert (rec / f).is_file()
    tk = pytest.importorskip("tkinter")
    del tk
    from astrid.gui.app import check
    report = check(job)
    assert report["masks"].masks.shape[0] == 2 and report["image"].shape == (40, 48)


def test_empty_masks_at_the_end(tmp_path) -> None:
    """The command line's rows stop at the last mask with pixels; the runner adds the others as not fitted."""
    job = example.make_example(tmp_path / "ex", frames=300)
    import tifffile
    labels = tifffile.imread(job.rois)
    stack = np.stack([labels == v for v in range(1, 6)] + [np.zeros_like(labels, dtype=bool)])
    np.save(tmp_path / "stack.npy", stack)
    job.rois = str(tmp_path / "stack.npy")
    lines: list[str] = []
    assert runner.run(job, emit=lines.append) == 0, lines
    rec = Path(job.out) / "movie"
    with open(rec / "rois.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["fitted"] for r in rows] == ["yes"] * 5 + ["no"]
    assert rows[5]["not_fitted_because"] == "no pixels in the mask"
    with open(rec / "dff.csv", newline="", encoding="utf-8") as f:
        first = next(iter(list(csv.reader(f))[1:]))
    assert first[6] == "" and first[5] != ""


def test_output_folder_rule(tmp_path) -> None:
    mine = tmp_path / "data"
    mine.mkdir()
    (mine / "notes.txt").write_text("mine", encoding="utf-8")
    assert runner.out_folder_problem(mine) is not None                 # someone's own files: refused
    assert runner.out_folder_problem(tmp_path / "new") is None
    job = example.make_example(tmp_path / "ex", frames=300)
    job.out = str(mine)
    assert runner.run(job, emit=[].append) == 1                         # the runner refuses it too
    assert (mine / "notes.txt").read_text(encoding="utf-8") == "mine"
    job.out = str(tmp_path / "run")
    assert runner.run(job, emit=[].append) == 0
    (Path(job.out) / "my_notes.txt").write_text("keep", encoding="utf-8")
    assert runner.out_folder_problem(job.out) is None                  # an earlier run's folder
    gone = runner.earlier_results(job.out)
    assert {g.name for g in gone} >= {"movie", "inputs", "job.json", "astrid-results.json"}
    runner.remove_earlier_results(job.out)
    assert sorted(f.name for f in Path(job.out).iterdir()) == ["my_notes.txt"]


def test_command_lines_quote_cmd_specials() -> None:
    from astrid.gui.job import shell_line
    line = shell_line([r"C:\A&B\astrid.cmd"], ["demix", "--movie", r"C:\x (1)\m.tif", "--out", r"C:\r^s"], True)
    assert line == r'"C:\A&B\astrid.cmd" demix --movie "C:\x (1)\m.tif" --out "C:\r^s"'
    assert shell_line(["astrid"], ["demix", "a b"], False) == "astrid demix 'a b'"


def test_mean_image_of_a_slice_only_reader() -> None:
    class Slices:
        def __init__(self, a: np.ndarray) -> None:
            self.a, self.shape = a, a.shape

        def __getitem__(self, key):  # type: ignore[no-untyped-def]
            if not isinstance(key, slice):
                raise TypeError("slices only")
            return self.a[key]
    movie = np.arange(5 * 3 * 4, dtype=np.float32).reshape(5, 3, 4)
    np.testing.assert_allclose(inputs.mean_image(Slices(movie)), movie.mean(axis=0))
    assert inputs.movie_shape(Slices(movie)) == (5, 3, 4)


def test_tiff_read_from_its_pages(tmp_path) -> None:
    import tifffile
    movie = np.arange(7 * 5 * 6, dtype=np.uint16).reshape(7, 5, 6)
    tifffile.imwrite(tmp_path / "m.tif", movie, compression="zlib")      # cannot be memory-mapped
    assert inputs.movie_shape(str(tmp_path / "m.tif")) == (7, 5, 6)
    np.testing.assert_allclose(inputs.mean_image(str(tmp_path / "m.tif")), movie.mean(axis=0), rtol=1e-6)


def test_window_check() -> None:
    tk = pytest.importorskip("tkinter")
    try:
        tk.Tk().destroy()
    except tk.TclError:
        pytest.skip("no display")
    from astrid.gui import window_check
    assert window_check() == 0
