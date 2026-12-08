"""The cases that TUnCaT + terr. and CNMF + terr. could not process, and the pairing of their comparisons with
ASTRID (Methods, "Statistics"; Supplementary, "The peers given the astrocyte territory").

Given the astrocyte territory over their whole crop (``cases``), the two "+ terr." variants could not process a few
cases:
- TUnCaT + terr. has no trace where the territory's pieces leave the target no outside region. TUnCaT widens a
  circle around each mask until the pixels in it that lie outside the masks of the mask's neighbours number half the
  mask's area; with the territory covering most of the crop, that never happens (``peers.tuncat_target``: a NaN
  trace, ``target_stuck`` 1 in ``tuncat_astro_info``).
- CNMF + terr. cannot be fitted where the target, its neighbours and the territory's pieces leave fewer pixels
  outside every seed than background components, from which CaImAn estimates its background
  (``peers.cnmf_target``: a NaN trace, -2 for the target's component in ``cnmf_astro_info``).
The cases of a base (an injection site, a leakage target, a D6 ROI) share its masks, so a flag holds for all of them
(checked).

**The rule.** Such cases are left out of that method's scores and of its comparisons with ASTRID, whose scores for
those comparisons are taken over the same cases, before each unit's median over its cases (``stats``: the column's
``paired``); a unit with none of that method's cases left drops out of its comparisons. Every other method and
comparison keeps every case. These cases are neither D7's failures (scored as the raw ROI average) nor D6's (leakage
1 and r 0). On D6 a case is left out if the method could not process it on either movie.

``collect`` reads the flags from the peers' results into one table (``COLUMNS``), the input of the statistics'
``--flags`` (``stats d1``, ``d7``, ``d6`` and ``nesting``); without it every case is kept:
    python -m astrid_repro.pairing --d1 <root> --d7 <root> --d6 <root> --out flags.csv
D1's and D7's roots hold ``astrid_repro.d1``'s and ``d7``'s run folders with the peers' results in
``compare/results/``; D6's, ``astrid_repro.d6``'s with them in ``M/peers/`` and ``R/peers/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from astrid_repro.peers import TUNCAT_INFO, base_of

PAIRED = ("tuncat_astro", "cnmf_astro")
COLUMNS = ("dataset", "movie", "location", "recording", "base", "method", "reason", "cases")
TUNCAT_STUCK = TUNCAT_INFO.index("target_stuck")
CNMF_NO_FIT = -2.0                     # cnmf_astro_info[2], the target's component, when CaImAn was not fitted
REASONS = {"tuncat_astro": "no outside region for the target (TUnCaT)",
           "cnmf_astro": "fewer free pixels than background components (CaImAn)"}
__all__ = ["PAIRED", "base_of", "case_flags", "collect", "keys", "load", "mask"]


def case_flags(results: Path, methods: Iterable[str] = PAIRED) -> dict[tuple[str, str], list[bool]]:
    """{(base, method): one flag per case} over a results folder's files (``peers.RESULT_KEYS``)."""
    out: dict[tuple[str, str], list[bool]] = {}
    for f in sorted(results.glob("*.npz")):
        with np.load(f) as z:
            for m in methods:
                if m not in z.files:
                    continue
                info = f"{m}_info"
                if m == "tuncat_astro":
                    flag = info in z.files and float(z[info][TUNCAT_STUCK]) == 1.0
                else:
                    flag = info in z.files and float(z[info][2]) == CNMF_NO_FIT
                if flag and np.isfinite(z[m]).any():
                    raise SystemExit(f"{f}: {m} is flagged yet has a trace")
                out.setdefault((base_of(f.stem), m), []).append(bool(flag))
    return out


def rows_of(flags: dict[tuple[str, str], list[bool]], dataset: str, movie: str, location: str, recording: str,
            where: Path) -> list[dict[str, object]]:
    """The flagged bases of one results folder, each with all of its cases flagged (else an error)."""
    rows = []
    for (base, m), fl in sorted(flags.items()):
        if any(fl) and not all(fl):
            raise SystemExit(f"{where}: base {base} has {m} flagged in {sum(fl)} of its {len(fl)} cases")
        if all(fl):
            rows.append({"dataset": dataset, "movie": movie, "location": location, "recording": recording,
                         "base": base, "method": m, "reason": REASONS[m], "cases": len(fl)})
    return rows


def collect(d1: Path | None = None, d7: Path | None = None, d6: Path | None = None) -> pd.DataFrame:
    """Every flagged base of the given roots (module docstring): D1's and D6's location and recording from each
    run's ``run.json``, D7's from the run folder's name ``<location>_<k>`` (recording ``<location>/<k>``, as
    ``stats.d7_tables`` names it)."""
    rows: list[dict[str, object]] = []
    if d1 is not None:
        for res in sorted(d1.glob("*/compare/results")):
            info = json.loads((res.parent.parent / "run.json").read_text(encoding="utf-8"))
            rows += rows_of(case_flags(res), "D1", "", info["location"], str(info["recording"]), res)
    if d7 is not None:
        for res in sorted(d7.glob("*/compare/results")):
            location, k = res.parent.parent.name.rsplit("_", 1)
            rows += rows_of(case_flags(res), "D7", "", location, f"{location}/{k}", res)
    if d6 is not None:
        for res in sorted(d6.glob("*/*/peers")):
            info = json.loads((res.parent.parent / "run.json").read_text(encoding="utf-8"))
            rows += rows_of(case_flags(res), "D6", res.parent.name, info["location"], str(info["recording"]), res)
    return pd.DataFrame(rows, columns=list(COLUMNS))


def load(path: Path | None) -> pd.DataFrame:
    """The flags table (``collect``'s, as written by this module); None gives an empty one: every case kept."""
    if path is None:
        return pd.DataFrame(columns=list(COLUMNS))
    return pd.read_csv(path, dtype={"movie": str, "recording": str, "location": str}, keep_default_na=False)


def keys(flags: pd.DataFrame, dataset: str, method: str, movie: str | None = "") -> set[tuple[str, str, str]]:
    """The (location, recording, base) of the cases that ``method`` leaves out in one dataset: of one movie, or of
    either movie (D6) with ``movie`` None."""
    f = flags[(flags.dataset == dataset) & (flags.method == method)]
    if movie is not None:
        f = f[f.movie.astype(str) == movie]
    return set(zip(f.location.astype(str), f.recording.astype(str), f.base.astype(str), strict=True))


def mask(t: pd.DataFrame, left_out: set[tuple[str, str, str]], base_col: str | None = None,
         case_col: str | None = None) -> np.ndarray:
    """Per row of a per-case table (with ``location`` and ``recording``), whether its (location, recording, base) is
    in ``left_out``; the base is ``base_col``'s, or that of ``case_col``'s case names."""
    if not left_out:
        return np.zeros(len(t), dtype=bool)
    bases = t[base_col].astype(str) if base_col is not None else t[case_col].astype(str).map(base_of)
    keys_ = zip(t.location.astype(str), t.recording.astype(str), bases, strict=True)
    return np.fromiter((k in left_out for k in keys_), dtype=bool, count=len(t))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--d1", type=Path, help="D1's root (astrid_repro.d1's run folders)")
    ap.add_argument("--d7", type=Path, help="D7's root (astrid_repro.d7's run folders)")
    ap.add_argument("--d6", type=Path, help="D6's root (astrid_repro.d6's run folders)")
    ap.add_argument("--out", type=Path, required=True, help="the flags table (csv)")
    a = ap.parse_args(argv)
    if a.d1 is None and a.d7 is None and a.d6 is None:
        ap.error("give --d1, --d7 and/or --d6")
    t = collect(a.d1, a.d7, a.d6)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out, index=False)
    if t.empty:
        print("no case left out")
    else:
        print(t.groupby(["dataset", "movie", "method"]).agg(bases=("base", "size"), cases=("cases", "sum"))
              .to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
