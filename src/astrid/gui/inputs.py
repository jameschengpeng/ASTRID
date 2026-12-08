"""The window's inputs: ROI masks in the formats labs have them, a movie's shape and mean image for the check view,
and the plain ROI average of a movie, to compare with ASTRID's trace.

ROI masks (``read_masks``):
- an ImageJ/Fiji ROI set (``.zip`` from the ROI Manager, or one ``.roi``): rectangles, ovals, polygons, freehand
  and traced ROIs. A pixel belongs to an ROI when its centre lies inside the ROI's outline (ImageJ's own rule for
  filling a polygon; on a slanted edge the two may differ by a pixel). Lines, points, text and composite ROIs are
  refused, naming them, so that the ROI numbers stay those of the ROI Manager.
- an image (``.tif``, or ``.npy``/``.npz``/``.mat`` as the command line reads them): a 2-D label image (each
  nonzero value one ROI, named by its value; Cellpose, StarDist and most segmentation tools write these), a 2-D
  binary image (each 4-connected region one ROI), or an (n, H, W) stack of masks (MATLAB's (H, W, n) FinalMasks
  turned as the command line turns them).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

MOVIE_TYPES = [("Movies", "*.tif *.tiff *.h5 *.hdf5 *.npy *.mat"), ("All files", "*.*")]
MASK_TYPES = [("ROI masks", "*.zip *.roi *.tif *.tiff *.npy *.npz *.mat"), ("All files", "*.*")]
MAX_MASKS = 20000          # more planes than this in a "mask stack" is a movie
FOUR = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


@dataclass
class Masks:
    """(n, H, W) boolean masks, one name per mask, and a sentence on how the file was read."""
    masks: np.ndarray
    names: list[str]
    how: str

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.masks.shape[1]), int(self.masks.shape[2]))


def split_spec(spec: str) -> tuple[Path, str | None]:
    """``file.h5:dataset`` -> (path, dataset), as the command line splits it (a drive letter is not a dataset)."""
    s = str(spec)
    drive = len(s) > 1 and s[1] == ":"
    if s.count(":") > (1 if drive else 0):
        path, key = s.rsplit(":", 1)
        return Path(path), key
    return Path(s), None


# --------------------------------------------------------------------------------------------- masks
def read_masks(spec: str | Path, shape: tuple[int, int] | None = None) -> Masks:
    """The masks of ``spec`` (module docstring). ``shape`` is the movie's (H, W), needed for an ImageJ ROI set
    (its file does not hold the image size) and checked against the others."""
    p, key = split_spec(str(spec))
    if not p.exists():
        raise FileNotFoundError(f"{p}: no such file")
    suffix = p.suffix.lower()
    if suffix in (".zip", ".roi"):
        if shape is None:
            raise ValueError("an ImageJ ROI set needs the movie's frame size: add the movie first")
        m = imagej_masks(p, shape)
    elif suffix in (".tif", ".tiff"):
        import tifffile
        m = array_masks(np.asarray(tifffile.imread(p)), p.name)
    elif suffix in (".npy", ".npz", ".mat"):
        from astrid.cli import load_array
        m = array_masks(np.asarray(load_array(str(spec))), p.name)
    else:
        raise ValueError(f"{p.name}: unknown mask format (use an ImageJ ROI set .zip/.roi, .tif, .npy, .npz or .mat)")
    if shape is not None and m.shape != tuple(shape):
        raise ValueError(f"{p.name}: the masks are {m.shape[0]} x {m.shape[1]} pixels (height x width), the movie's "
                         f"frames {shape[0]} x {shape[1]}")
    if m.masks.shape[0] == 0:
        raise ValueError(f"{p.name}: no ROI found")
    return m


def array_masks(a: np.ndarray, what: str) -> Masks:
    """Masks from a label image, a binary image or a mask stack (module docstring)."""
    a = np.squeeze(a)
    if a.ndim == 3:
        if a.shape[0] > MAX_MASKS:
            raise ValueError(f"{what}: {a.shape[0]} planes; this looks like a movie, not ROI masks")
        return Masks(a != 0, [f"ROI {i + 1}" for i in range(a.shape[0])], f"a stack of {a.shape[0]} masks")
    if a.ndim != 2:
        raise ValueError(f"{what}: masks must be an image (H, W) or a stack (n, H, W), got shape {a.shape}")
    if a.dtype == bool:
        return _regions(a, what)
    if not np.issubdtype(a.dtype, np.integer):
        if not np.all(np.isfinite(a)) or not np.all(a == np.round(a)):
            raise ValueError(f"{what}: a mask image must hold whole numbers (labels) or 0 and 1")
        a = a.astype(np.int64)
    if a.min() < 0:
        raise ValueError(f"{what}: negative values in a label image")
    values = np.unique(a[a != 0])
    if values.size == 0:
        raise ValueError(f"{what}: the image holds no ROI (all zero)")
    if values.size == 1:
        return _regions(a != 0, what)
    masks = np.stack([a == v for v in values])
    return Masks(masks, [f"ROI {int(v)}" for v in values], f"a label image with {values.size} ROIs")


def _regions(b: np.ndarray, what: str) -> Masks:
    lab, n = ndi.label(b, structure=FOUR)
    if n == 0:
        raise ValueError(f"{what}: the image holds no ROI (all zero)")
    masks = np.stack([lab == v for v in range(1, n + 1)])
    return Masks(masks, [f"ROI {i + 1}" for i in range(n)],
                 f"a binary image: {n} separate region{'s' if n > 1 else ''}, one ROI each")


def imagej_masks(path: str | Path, shape: tuple[int, int]) -> Masks:
    """The ROIs of an ImageJ/Fiji ROI set, in the ROI Manager's order (module docstring)."""
    import roifile
    rois = roifile.roiread(path)
    rois = rois if isinstance(rois, list) else [rois]
    masks, names, problems = [], [], []
    for i, r in enumerate(rois):
        name = (r.name or "").strip() or f"ROI {i + 1}"
        try:
            m = imagej_mask(r, shape)
        except ValueError as err:
            problems.append(f"{name} (number {i + 1}): {err}")
            continue
        masks.append(m)
        names.append(name)
    if problems:
        shown = "\n  ".join(problems[:10]) + ("\n  ..." if len(problems) > 10 else "")
        raise ValueError(f"{Path(path).name}: {len(problems)} of its {len(rois)} ROIs cannot be used as areas:\n  "
                         f"{shown}\nRemove or replace them in Fiji's ROI Manager and save the set again.")
    stack = np.stack(masks) if masks else np.zeros((0, *shape), dtype=bool)
    return Masks(stack, names, f"an ImageJ ROI set of {len(masks)} ROIs")


def imagej_mask(r: Any, shape: tuple[int, int]) -> np.ndarray:
    """One ImageJ ROI as an (H, W) mask: the pixels whose centre lies inside it."""
    import roifile
    kind, sub = roifile.ROI_TYPE, roifile.ROI_SUBTYPE
    h, w = shape
    if getattr(r, "composite", False) or r.multi_coordinates is not None:
        raise ValueError("a composite ROI (split it into simple ROIs)")
    if r.roitype in (kind.LINE, kind.POLYLINE, kind.FREELINE, kind.ANGLE, kind.POINT, kind.NOROI):
        raise ValueError(f"a {kind(r.roitype).name.lower()} ROI, not an area")
    if r.subtype in (sub.TEXT, sub.ARROW, sub.IMAGE):
        raise ValueError(f"a {sub(r.subtype).name.lower()} overlay, not an area")
    if r.roitype in (kind.RECT, kind.OVAL):
        if r.roitype == kind.RECT and r.rounded_rect_arc_size:
            raise ValueError("a rounded rectangle (use a plain rectangle or a polygon)")
        if r.subpixelrect:
            x0, y0, x1, y1 = r.xd, r.yd, r.xd + r.widthd, r.yd + r.heightd
        else:
            x0, y0, x1, y1 = r.left, r.top, r.right, r.bottom
        cy, cx = np.mgrid[:h, :w] + 0.5
        if r.roitype == kind.RECT:
            m = (cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1)
        else:
            rx, ry = (x1 - x0) / 2, (y1 - y0) / 2
            if rx <= 0 or ry <= 0:
                raise ValueError("an empty oval")
            m = ((cx - (x0 + rx)) / rx) ** 2 + ((cy - (y0 + ry)) / ry) ** 2 < 1
    else:
        xy = np.asarray(r.coordinates(), dtype=float)
        if xy.ndim != 2 or xy.shape[0] < 3:
            raise ValueError("an outline without at least three points")
        m = polygon_mask(xy, shape)
    if not m.any():
        raise ValueError("no pixel of the image lies inside it")
    return m


def polygon_mask(xy: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """(H, W) mask of the pixels whose centre lies inside the polygon ``xy`` ((N, 2) x, y in pixel units, the
    origin at the image's top left corner, as ImageJ's coordinates)."""
    from matplotlib.path import Path as Outline
    h, w = shape
    m = np.zeros(shape, dtype=bool)
    x0, x1 = max(int(np.floor(xy[:, 0].min())), 0), min(int(np.ceil(xy[:, 0].max())), w)
    y0, y1 = max(int(np.floor(xy[:, 1].min())), 0), min(int(np.ceil(xy[:, 1].max())), h)
    if x1 <= x0 or y1 <= y0:
        return m
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = Outline(xy).contains_points(np.column_stack([xx.ravel() + 0.5, yy.ravel() + 0.5]))
    m[y0:y1, x0:x1] = inside.reshape(yy.shape)
    return m


def overlap_pixels(masks: np.ndarray) -> int:
    """How many pixels belong to more than one mask."""
    return int((np.asarray(masks, dtype=bool).sum(axis=0) > 1).sum())


# --------------------------------------------------------------------------------------------- movies
def h5_movies(path: str | Path) -> list[tuple[str, tuple[int, ...]]]:
    """The 3-D datasets of an HDF5 file (also a MATLAB v7.3 file), with their shapes."""
    import h5py
    found: list[tuple[str, tuple[int, ...]]] = []
    with h5py.File(path, "r") as f:
        def visit(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset) and len(obj.shape) == 3:
                found.append((name, tuple(int(x) for x in obj.shape)))
        f.visititems(visit)
    return found


def open_movie(movie: Any) -> Any:
    """The package's lazy ``Movie`` for a path spec (``file.h5:dataset``, ``.npy``, ``.tif``) or an array-like."""
    from astrid.api import as_movie
    return as_movie(movie, "movie")


def _tiff_frames(movie: Any) -> tuple[Path, tuple[int, int, int]] | None:
    """For a TIFF stored one page per frame: its path and (T, H, W), read from the file's header alone (the package's
    reader loads a TIFF that cannot be memory-mapped whole, e.g. a compressed one, just to give its shape)."""
    if not isinstance(movie, (str, Path)):
        return None
    p, _ = split_spec(str(movie))
    if p.suffix.lower() not in (".tif", ".tiff"):
        return None
    import tifffile
    with tifffile.TiffFile(p) as tf:
        shape = tuple(int(x) for x in tf.series[0].shape)
        if len(shape) != 3 or len(tf.pages) != shape[0]:
            return None
    return p, shape  # type: ignore[return-value]


def movie_shape(movie: Any) -> tuple[int, int, int]:
    """(T, H, W) of a movie."""
    tiff = _tiff_frames(movie)
    return tiff[1] if tiff is not None else open_movie(movie).shape()


def mean_image(movie: Any, max_frames: int = 300) -> np.ndarray:
    """(H, W) mean of up to ``max_frames`` frames spread evenly over the movie."""
    tiff = _tiff_frames(movie)
    if tiff is not None:
        import tifffile
        t = tiff[1][0]
        idx = np.unique(np.linspace(0, t - 1, min(t, max_frames)).round().astype(int))
        frames = np.asarray(tifffile.imread(tiff[0], key=[int(i) for i in idx]), dtype=np.float64)
        return frames.reshape(-1, *tiff[1][1:]).mean(axis=0).astype(np.float32)
    mv = open_movie(movie)
    with mv._open() as d:
        t = int(d.shape[0])
        idx = np.unique(np.linspace(0, t - 1, min(t, max_frames)).round().astype(int))
        acc = np.zeros(tuple(int(x) for x in d.shape[1:]), dtype=np.float64)
        for i in idx:                       # a one-frame slice: some readers (CaImAn's memmap) take only slices
            acc += np.asarray(d[int(i):int(i) + 1], dtype=np.float64)[0]
    return (acc / idx.size).astype(np.float32)


def roi_average(movie: Any, masks: np.ndarray, block: int = 256) -> np.ndarray:
    """(n, T) the mean of each mask's pixels in every frame, read in blocks of frames (memory stays small)."""
    from scipy import sparse
    m = np.asarray(masks, dtype=bool)
    n, h, w = m.shape
    flat = m.reshape(n, -1)
    pix = np.flatnonzero(flat.any(axis=0))
    sizes = flat.sum(axis=1).astype(np.float64)
    weight = sparse.csr_matrix(flat[:, pix].astype(np.float64) / np.maximum(sizes, 1)[:, None])
    mv = open_movie(movie)
    with mv._open() as d:
        t = int(d.shape[0])
        if tuple(int(x) for x in d.shape[1:]) != (h, w):
            raise ValueError(f"movie frames are {tuple(d.shape[1:])}, the masks ({h}, {w})")
        out = np.empty((n, t), dtype=np.float64)
        for s in range(0, t, block):
            b = np.asarray(d[s:s + block])
            vals = b.reshape(b.shape[0], -1)[:, pix].astype(np.float64)
            out[:, s:s + b.shape[0]] = (weight @ vals.T)
    out[sizes == 0] = np.nan
    return out
