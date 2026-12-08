"""The statistics and tables of D1, D6, D7 and the ablations (``reproduce/astrid_repro/stats.py``) on small
synthetic score tables: each unit's median, the paired tests, Holm's families, the failure rules and the
commands."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import wilcoxon

pd = pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduce"))
from astrid_repro import metrics, pairing, peers, stats  # noqa: E402

METHODS = ("demix", "tuncat", "tuncat_astro", "fissa", "cnmf", "cnmf_astro", "ring", "suite2p", "roi")
WORSE = {"demix": 0.0, "tuncat": 0.02, "tuncat_astro": 0.1, "fissa": 0.2, "cnmf": 0.3, "cnmf_astro": 0.25,
         "ring": 0.15, "suite2p": 0.12, "roi": 0.5}


LEVELS = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0)


def d1_tables(n_loc: int = 8, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Pooled per-case scores of every method: ``n_loc`` locations (three mice), two recordings each, three
    injection sites and two leakage targets at the six amplitudes, with each case's difficulty ratio; every
    comparator is worse than ASTRID on average."""
    rng = np.random.default_rng(seed)
    inj, leak = [], []
    for i in range(n_loc):
        loc = f"m{i % 3}_loc{i:02d}"
        for rec in ("r1", "r2"):
            for j in range(3):
                site = "astro" if j % 2 == 0 else "control"
                ratio = rng.uniform(0.3, 1.5)
                for scale in LEVELS:
                    base = rng.uniform(0.3, 0.8) / scale
                    for m in METHODS:
                        err = base + WORSE[m] + rng.normal(0, 0.05)
                        inj.append({"case": f"inj{j:02d}-{site}-x{scale:g}", "site": site, "scale": scale,
                                    "method": m, "corr": 0.9, "gain": 1 + WORSE[m] + rng.normal(0, 0.05),
                                    "err_raw": 2 * err, "err_2hz": 1.5 * err, "err_05hz": err,
                                    "sbr": ratio * scale, "location": loc, "recording": rec})
            for target in ("M-001", "M-002"):
                ratio = rng.uniform(0.2, 1.0)
                for scale in LEVELS:
                    base = rng.uniform(0.2, 0.5)
                    for m in METHODS:
                        lk = 1.0 if m == "roi" else base + WORSE[m] + rng.normal(0, 0.05)
                        leak.append({"target": target, "scale": scale, "method": m, "leak": lk, "leak_05hz": lk,
                                     "kept_corr": 0.95 - WORSE[m] + rng.normal(0, 0.02), "arr": ratio * scale,
                                     "location": loc, "recording": rec})
    return {"injection": pd.DataFrame(inj), "leakage": pd.DataFrame(leak)}


def location_medians(t: pd.DataFrame, value: str, scale: float, method: str) -> pd.Series:
    g = t[(t.scale == scale) & (t.method == method)]
    return g.groupby("location")[value].median()


def test_d1_levels_curves_and_holm_over_seven() -> None:
    tables = d1_tables()
    t = tables["injection"]
    t.loc[(t.method == "demix") & (t.scale == 1.0) & (t.location == "m0_loc00"), "gain"] = 0.2   # 6 low gains
    rec = stats.d1(tables)
    prim, sec = rec["primary"], rec["secondary"]
    assert rec["unit"] == "location"
    assert list(prim) == [*(f"error x{s:g}" for s in LEVELS), "error curve",
                          *(f"leakage x{s:g}" for s in LEVELS), "leakage curve"]
    c = prim["error x1"]
    assert c["units"] == sorted({f"m{i % 3}_loc{i:02d}" for i in range(8)}) and c["scale"] == 1.0
    assert c["mouse"] == [s.split("_")[0] for s in c["units"]]
    assert c["recordings"] == [2] * 8 and c["cases"] == [6] * 8              # 3 sites x 2 recordings per level
    ours = location_medians(t, "err_05hz", 1.0, "demix")
    np.testing.assert_array_equal(c["scores"]["demix"], ours.to_numpy())
    raw = {}
    for m in stats.COMPARED:                                              # Suite2p among the seven
        d = ours.to_numpy() - location_medians(t, "err_05hz", 1.0, m).to_numpy()
        s = c["stats"][m]
        assert s["p"] == wilcoxon(d).pvalue and s["mean_diff"] == d.mean() and s["wins"] == int((d < 0).sum())
        raw[m] = s["p"]
    assert {m: c["stats"][m]["p_holm"] for m in stats.COMPARED} == metrics.holm(raw)
    assert "roi" not in c["stats"] and c["scores"]["roi"]                 # roi: a reference, no test
    x = t[(t.scale == 1.0) & (t.method == "demix")].sbr.to_numpy()
    assert c["ratio"] == {"name": "sbr", "cases": x.size, "median": float(np.median(x)),
                          "q25": float(np.percentile(x, 25)), "q75": float(np.percentile(x, 75))}
    assert prim["leakage x5"]["ratio"]["name"] == "arr"
    curve = prim["error curve"]                                           # each location's mean of its six levels
    expect = sum(pd.DataFrame(prim[f"error x{s:g}"]["scores"], index=c["units"]) for s in LEVELS) / len(LEVELS)
    np.testing.assert_array_equal(curve["scores"]["fissa"], expect["fissa"].to_numpy())
    assert curve["scale"] is None and "ratio" not in curve and curve["mouse"] == c["mouse"]
    d = np.asarray(curve["scores"]["demix"]) - np.asarray(curve["scores"]["tuncat"])
    assert curve["stats"]["tuncat"]["p"] == wilcoxon(d).pvalue
    # the secondary measures: per level and per curve
    names = {"gain deviation", "kept correlation", "error, astrocyte sites", "error, control sites"}
    assert set(sec) == {f"{n} {lv}" for n in names for lv in (*(f"x{s:g}" for s in LEVELS), "curve")} | {"low gain"}
    gd = t.assign(gain_dev=(t.gain - 1).abs())
    d = (location_medians(gd, "gain_dev", 1.0, "demix") - location_medians(gd, "gain_dev", 1.0, "cnmf")).to_numpy()
    g = sec["gain deviation x1"]["stats"]["cnmf"]
    assert g["p"] == wilcoxon(d).pvalue and g["wins"] == int((d < 0).sum())
    k = sec["kept correlation x1"]
    assert k["better"] == "higher" and k["ratio"]["name"] == "arr"
    assert k["stats"]["fissa"]["wins"] == k["stats"]["fissa"]["n"]
    a = sec["error, astrocyte sites x2"]
    assert a["cases"] == [4] * 8 and a["ratio"]["cases"] == 8 * 4          # sites 0 and 2, two recordings
    assert sec["low gain"]["x1"]["demix"] == 6 and sec["low gain"]["x1"]["cases"] == 8 * 6
    assert sec["low gain"]["x2"]["demix"] == 0
    text = stats.d1_markdown(rec)
    assert "| error curve | 8 |" in text and "TUnCaT + terr." in text and "Suite2p" in text


def test_d1_refuses_a_unit_without_a_method_and_a_missing_level() -> None:
    tables = d1_tables()
    t = tables["injection"]
    gap = {**tables, "injection": t[~((t.location == "m0_loc00") & (t.method == "fissa") & (t.scale == 1.0))]}
    with pytest.raises(SystemExit, match="lacks a method"):
        stats.d1(gap)
    with pytest.raises(SystemExit, match="not the grid's"):
        stats.d1({**tables, "injection": t[t.scale != 4.0]})


def test_one_wilcoxon_with_its_method() -> None:
    d = np.array([0.0, 0.0, 0.3, -0.1, 0.2, 0.25, 0.4, 0.05, -0.02, 0.15, 0.3, 0.12, 0.07, 0.22, 0.31, 0.09])
    assert metrics.wilcoxon_p(d) == wilcoxon(d).pvalue                      # SciPy's default: zeros, n > 13
    assert metrics.wilcoxon_p(d, "exact") == wilcoxon(d, method="exact").pvalue
    assert metrics.wilcoxon_p(d) != metrics.wilcoxon_p(d, "exact")          # the two differ with zeros
    assert metrics.wilcoxon_p(np.zeros(5), "exact") == 1.0
    with pytest.raises(ValueError, match="method"):
        metrics.wilcoxon_p(d, "asymptotic")


def test_ablations_levels_curves_holm_over_three_and_the_same_cases() -> None:
    full = d1_tables(seed=1)
    ours = {k: v[v.method == "demix"] for k, v in full.items()}
    worse = {k: v.assign(err_05hz=v.get("err_05hz", 0) + 0.1, leak=v.get("leak", 0) + 0.1) for k, v in ours.items()}
    low = ours["injection"].copy()
    x3 = low.index[low.scale == 3.0][:5]
    low.loc[x3, "gain"] = 0.1                                             # five x3 gains below 0.5
    variants = {"I": worse, "II": ours, "III": {**ours, "injection": low}}
    rec = stats.ablations(full, variants)
    assert [c for c in rec if not c.startswith("_")] == [c[0] for c in stats.ABLATION_COLUMNS]
    assert {"error curve", "leakage curve", "error x0.5", "gain deviation x5", "error x4, control sites"} <= set(rec)
    s = rec["error x1"]["stats"]
    assert s["II"]["p"] == 1.0 and s["II"]["n_nonzero"] == 0 and s["II"]["wins"] == 0  # identical: no test
    d = np.asarray(rec["error x1"]["scores"]["full"]) - np.asarray(rec["error x1"]["scores"]["I"])
    assert s["I"]["p"] == wilcoxon(d).pvalue and s["I"]["wins"] == s["I"]["n"] == 8
    assert {v: s[v]["p_holm"] for v in stats.VARIANTS} == metrics.holm({v: s[v]["p"] for v in stats.VARIANTS})
    c = rec["error curve"]                                                # each location's mean of its six levels
    expect = sum(np.asarray(rec[f"error x{lv:g}"]["scores"]["full"]) for lv in LEVELS) / len(LEVELS)
    np.testing.assert_allclose(c["scores"]["full"], expect, rtol=1e-15)
    assert c["scale"] is None and c["cases"] == [6 * 6] * 8                  # every level's cases
    assert rec["kept correlation x1"]["better"] == "higher" and not rec["kept correlation x1"]["primary"]
    assert rec["_descriptive"]["n_cases"] == int((low.scale == 3).sum())
    assert rec["_descriptive"]["counts"]["III"] == 5 and rec["_descriptive_levels"]["x3"]["counts"]["III"] == 5
    assert rec["_descriptive_levels"]["x1"]["counts"]["III"] == 0
    assert "I, no astrocyte components" in stats.ablation_markdown(rec)
    with pytest.raises(SystemExit, match="cases differ"):
        stats.ablations(full, {**variants, "III": {**ours, "injection": low.iloc[1:]}})
    with pytest.raises(ValueError):
        stats.ablations(full, {"I": worse, "II": ours})


def d6_recording(root: Path, name: str, location: str, T: int = 240) -> Path:
    """A D6 recording folder (``stats.d6_scores``' layout) with two cases: ASTRID removes the astrocyte
    channel, the ring half of it, TUnCaT none (it is the raw ROI); CNMF's trace is constant on M (a failure)
    and Suite2p's is missing for the second case."""
    rng = np.random.default_rng(len(name))
    run = root / name
    for movie in ("M", "R"):
        for sub in ("compare", "ours", "peers", "suite2p"):
            (run / movie / sub).mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"location": location, "recording": name}))
    index = [{"spec": f"M-00{k}", "label": k, "territory": cls, "territory_share": share, "neighbours": 1,
              "atoms": 1} for k, cls, share in ((1, "in", 0.6), (2, "out", 0.0))]
    (run / "M" / "compare" / "index.json").write_text(json.dumps(index))
    t = np.arange(T)
    for c in index:
        neuron = 50 + rng.normal(size=T)
        astro = 3 * np.sin(2 * np.pi * t / 80)                              # slow, inside both bands
        roi = {"M": neuron + astro, "R": neuron}
        for movie in ("M", "R"):
            np.savez(run / movie / "compare" / f"{c['spec']}.npz", roi_mean=roi[movie])
            ring = roi[movie] - (0.5 * astro if movie == "M" else 0)
            if movie == "R":                                                # the per-recording layout
                np.savez(run / movie / "ours" / f"{c['spec']}.npz", delivered__n=1, delivered__r0=neuron - 50,
                         ring_trace__n=1, ring_trace__r0=ring)
            else:
                np.savez(run / movie / "ours" / f"{c['spec']}.npz", delivered=(neuron - 50)[None],
                         ring_trace=ring[None])
            cnmf = np.zeros(T) if movie == "M" else neuron
            np.savez(run / movie / "peers" / f"{c['spec']}.npz", tuncat=roi[movie], tuncat_astro=roi[movie],
                     tuncat_raw_roi=roi[movie], fissa=roi[movie], cnmf=cnmf, cnmf_astro=neuron)
            if c["spec"] == "M-001":
                np.savez(run / movie / "suite2p" / f"{c['spec']}.npz", suite2p=neuron)
    return run


def test_d6_scores_measures_and_failures(tmp_path: Path) -> None:
    run = d6_recording(tmp_path, "rec1", "A-M1_loc01")
    s = stats.d6_scores(run).set_index(["case", "method"])
    assert list(s.columns[:7]) == ["location", "recording", "label", "territory", "territory_share",
                                   "neighbours", "atoms"]
    for case in ("M-001", "M-002"):
        assert s.loc[(case, "demix"), "leak_5hz"] == 0.0 and s.loc[(case, "demix"), "status"] == "ok"
        assert s.loc[(case, "roi"), "leak_5hz"] == 1.0 and s.loc[(case, "tuncat"), "leak_05hz"] == 1.0
        assert abs(s.loc[(case, "ring"), "leak_5hz"] - 0.5) < 1e-9
        assert s.loc[(case, "demix"), "r_5hz"] == pytest.approx(1.0)
        c = s.loc[(case, "cnmf")]                                    # constant on M: leakage 1, r 0
        assert (c["status"], c["leak_5hz"], c["leak_05hz"], c["r_5hz"], c["r_05hz"]) == ("unusable", 1, 1, 0, 0)
    assert s.loc[("M-001", "suite2p"), "status"] == "ok"
    assert tuple(s.loc[("M-002", "suite2p"), ["status", "leak_5hz", "r_5hz"]]) == ("missing", 1.0, 0.0)
    x, y = (np.load(run / m / "peers" / "M-001.npz")["fissa"] for m in ("M", "R"))
    astro = np.load(run / "M" / "compare" / "M-001.npz")["roi_mean"] - np.load(run / "R" / "compare" /
                                                                                "M-001.npz")["roi_mean"]
    assert s.loc[("M-001", "fissa"), "leak_05hz"] == metrics.leakage(x, y, astro, stats.D6_FPS, 0.5)


def d6_score_rows(seed: int = 2) -> list[pd.DataFrame]:
    """Score tables of five locations (one recording each; two location names of one mouse)."""
    rng = np.random.default_rng(seed)
    out = []
    for i, loc in enumerate(("A-M1_loc01", "A-M2_loc02", "B_loc03", "B_loc04", "C_loc05")):
        rows = []
        for k, cls in enumerate(("in", "in", "out", "between")):
            for m in stats.METHODS:
                lk = 0.5 + WORSE[m] + rng.normal(0, 0.05)
                rows.append({"location": loc, "recording": f"rec{i}", "case": f"M-{k:03d}", "territory": cls,
                             "method": m, "status": "failure" if (m == "cnmf" and k == 0) else "ok",
                             "r_5hz": 0.9 - WORSE[m], "r_05hz": 0.8, "leak_5hz": lk, "leak_05hz": lk / 2})
        out.append(pd.DataFrame(rows))
    return out


def test_d6_tables() -> None:
    parts = d6_score_rows()
    rec = stats.d6_tables(parts)
    assert rec["recordings"] == 5 and rec["primary"] == "leakage in territory"
    col = rec["columns"]["leakage in territory"]
    assert col["mouse"] == ["A", "A", "B", "B", "C"] and col["cases"] == [2] * 5 and col["recordings"] == [1] * 5
    t = pd.concat(parts)
    med = t[(t.territory == "in") & (t.method == "demix")].groupby("location").leak_5hz.median()
    np.testing.assert_array_equal(col["scores"]["demix"], med.to_numpy())
    raw = {m: col["stats"][m]["p"] for m in stats.COMPARED}
    assert {m: col["stats"][m]["p_holm"] for m in stats.COMPARED} == metrics.holm(raw)
    r = rec["columns"]["r in territory (trace kept)"]
    assert not r["lower_is_better"] and r["stats"]["fissa"]["wins"] == 5           # higher r is better
    assert len(rec["columns"]["leakage, all cases"]["locations"]) == 5
    assert rec["failures"]["cnmf"] == 5 and rec["failures"]["demix"] == 0
    assert rec["cases_by_class"] == {"in": 10, "out": 5, "between": 5}
    assert "2 mice" not in stats.d6_markdown(rec) and "3 mice" in stats.d6_markdown(rec)


def d7_recording(root: Path, name: str, seed: int, scored: bool = True, folder: str = "scores") -> None:
    """A D7 recording folder (``stats.d7_tables``' layout): two injected sites and one leakage target (with its
    x0 case, not scored) at the six amplitudes, scored in ``folder``."""
    rng = np.random.default_rng(seed)
    d = root / name
    (d / "compare").mkdir(parents=True, exist_ok=True)
    (d / folder).mkdir()
    index = [{"spec": f"inj0{j}-astro-x{s:g}", "base": f"inj0{j}-astro", "test": "injection", "scale": float(s),
              "site": "astro" if j == 0 else "control"} for j in range(2) for s in LEVELS]
    index += [{"spec": f"M-007-astro-x{s:g}", "base": "M-007", "test": "leakage", "scale": float(s), "site": ""}
              for s in (0.0, *LEVELS)]
    (d / "compare" / "index.json").write_text(json.dumps(index))
    inj, leak = [], []
    for c in index[:12]:
        for m in stats.METHODS:
            err = 0.3 + WORSE[m] + rng.normal(0, 0.02)
            inj.append({"case": c["spec"], "site": c["site"], "scale": c["scale"], "method": m, "corr": 0.9,
                        "gain": 1.0, "err_raw": err, "err_2hz": err, "err_05hz": err, "sbr": 2 * c["scale"]})
    for s in LEVELS:
        for m in stats.METHODS:
            leak.append({"target": "M-007", "scale": s, "method": m, "leak": 0.2 + WORSE[m], "leak_05hz": 0.1,
                         "kept_corr": 0.9, "arr": s})
    inj_t, leak_t = pd.DataFrame(inj), pd.DataFrame(leak)
    if seed == 0:                       # failures: CNMF missing on one case, FISSA's NaN correlation, a NaN leak
        inj_t = inj_t[~((inj_t.case == "inj00-astro-x1") & (inj_t.method == "cnmf"))].copy()
        inj_t.loc[(inj_t.case == "inj01-astro-x1") & (inj_t.method == "fissa"), "corr"] = np.nan
        leak_t.loc[(leak_t.scale == 1.0) & (leak_t.method == "tuncat"), "leak"] = np.nan
    inj_t.to_csv(d / folder / "injection_scores.csv", index=False)
    leak_t.to_csv(d / folder / "leakage_scores.csv", index=False)
    if scored:
        (d / folder / "summary.txt").write_text("scored\n")


def test_d7_failure_rule_units_and_locations(tmp_path: Path) -> None:
    for name, seed in (("loc1_data1", 0), ("loc1_data2", 1), ("loc2_data1", 2), ("loc2_data3", 3)):
        d7_recording(tmp_path, name, seed)
    d7_recording(tmp_path, "loc2_data9", 9, scored=False)                  # no summary.txt: not counted
    rec = stats.d7(tmp_path)
    assert rec["recordings"] == 4 and rec["unit"] == "recording" and rec["baseline"] == "reported"
    col = rec["primary"]["error x1"]
    assert col["units"] == ["loc1/data1", "loc1/data2", "loc2/data1", "loc2/data3"]
    assert col["location"] == ["loc1", "loc1", "loc2", "loc2"] and col["cases"] == [2] * 4
    assert col["ratio"] == {"name": "sbr", "cases": 8, "median": 2.0, "q25": 2.0, "q75": 2.0}
    s = pd.read_csv(tmp_path / "loc1_data1" / "scores" / "injection_scores.csv").set_index(["case", "method"])
    roi = s.loc[("inj00-astro-x1", "roi"), "err_05hz"]
    other = s.loc[("inj01-astro-x1", "cnmf"), "err_05hz"]
    assert col["scores"]["cnmf"][0] == np.median([roi, other])               # the missing row: the raw ROI's
    assert rec["failures"]["injection"]["cnmf"] == 1 and rec["failures"]["injection"]["fissa"] == 1
    assert rec["failures"]["leakage"]["tuncat"] == 1 and rec["failures"]["leakage"]["cases"] == 4 * 6
    assert rec["primary"]["leakage x1"]["scores"]["tuncat"][0] == 1.0       # a failed leakage scores 1
    assert rec["primary"]["leakage x1"]["ratio"]["median"] == 1.0           # arr
    assert set(rec["locations"]["error curve"]) == {"loc1", "loc2"}
    assert rec["locations"]["error x1"]["loc1"]["n"] == 2
    raw = {m: col["stats"][m]["p"] for m in stats.COMPARED}
    assert {m: col["stats"][m]["p_holm"] for m in stats.COMPARED} == metrics.holm(raw)
    assert rec["failures"]["injection"]["cases"] == 4 * 12                  # 4 recordings x 12 injected cases
    assert {"error, astrocyte sites curve", "error, control sites x5", "gain deviation curve"} <= set(rec["secondary"])
    text = stats.d7_markdown(rec)
    assert "Failures (injection, 48 cases" in text and "imaging locations apart" in text
    for name, seed in (("loc1_data1", 0), ("loc2_data1", 2)):              # another scoring, its own folder
        d7_recording(tmp_path, name, seed + 10, folder="scores_without_added")
    other = stats.d7(tmp_path, "without_added")
    assert other["recordings"] == 2 and other["baseline"] == "without_added"
    with pytest.raises(ValueError, match="baseline"):
        stats.d7(tmp_path, "equal")


def test_commands(tmp_path: Path) -> None:
    tables = d1_tables()
    scores = tmp_path / "pooled"
    scores.mkdir()
    for k, t in tables.items():
        t.to_csv(scores / f"{k}_scores_8loc.csv", index=False)
    out = tmp_path / "out"
    assert stats.main(["d1", "--scores", str(scores), "--suffix", "8loc", "--out", str(out)]) == 0
    for f in ("d1.json", "d1.md"):
        assert (out / f).exists()
    d1 = json.loads((out / "d1.json").read_text())
    assert d1["unit"] == "location" and "error curve" in d1["primary"] and "low gain" in d1["secondary"]
    with pytest.raises(SystemExit):
        stats.main(["ablations", "--full", str(scores), "--variant", f"I={scores}", f"II={scores}",
                    "--out", str(out)])
    assert stats.main(["ablations", "--full", str(scores), "--suffix", "8loc", "--variant", f"I={scores}",
                       f"II={scores}", f"III={scores}", "--out", str(out)]) == 0
    assert json.loads((out / "ablation_stats.json").read_text())["leakage curve"]["stats"]["I"]["p"] == 1.0
    run = d6_recording(tmp_path / "d6", "rec1", "A_loc01")
    assert stats.main(["d6-scores", "--run", str(run)]) == 0 and (run / "scores.csv").exists()
    for k in range(3):
        d7_recording(tmp_path / "d7", f"loc1_data{k}", k + 1)
        d7_recording(tmp_path / "d7", f"loc1_data{k}", k + 4, folder="scores_without_added")
    assert stats.main(["d7", "--root", str(tmp_path / "d7"), "--out", str(out)]) == 0
    assert json.loads((out / "d7.json").read_text())["recordings"] == 3
    assert stats.main(["d7", "--root", str(tmp_path / "d7"), "--baseline", "without_added", "--out", str(out),
                       "--name", "d7_wa"]) == 0
    assert json.loads((out / "d7_wa.json").read_text())["baseline"] == "without_added"


def test_error_split_parts_add_up() -> None:
    rng = np.random.default_rng(5)
    t = np.arange(600) / 20.0
    q = np.sin(2 * np.pi * 0.1 * t) + 0.3 * np.sin(2 * np.pi * 0.03 * t)
    y = 0.8 * q + 0.2 * np.sin(2 * np.pi * 0.2 * t) + rng.normal(0, 0.1, t.size)
    s = stats.error_split(y, q, 20.0)
    assert s["err05"] ** 2 == pytest.approx(s["gain_part"] + s["resid_part"], rel=1e-12)
    assert s["err05"] == metrics.error(y, q, 20.0) and 0.7 < s["g05"] < 0.9
    assert s["g_raw"] == pytest.approx(metrics.gain(y, q), rel=1e-12)
    exact = stats.error_split(2 * q, q, 20.0)
    assert exact["g05"] == pytest.approx(2.0) and exact["resid_part"] == pytest.approx(0.0, abs=1e-20)


def nesting_records(folder: Path, seed: int = 6) -> tuple[Path, Path, Path]:
    """Small records of stats d1, d6 and d7: D1 with 4 mice of 3 locations, ASTRID lower than every method in
    three mice; D6 with 2 mice; D7 with 2 locations."""
    rng = np.random.default_rng(seed)
    locs = [f"{m}_loc{k}" for m in ("A", "B", "C", "D") for k in range(3)]
    ours = rng.uniform(0.3, 0.5, len(locs))
    worse = {m: ours + rng.uniform(0.05, 0.2, len(locs)) * np.where(np.arange(len(locs)) < 9, 1, -1)
             for m in stats.COMPARED}
    scores = {"demix": ours.tolist(), **{m: worse[m].tolist() for m in stats.COMPARED}}
    col = {"units": locs, "mouse": [s.split("_")[0] for s in locs], "scores": scores,
           "stats": {m: {"p_holm": 0.01} for m in stats.COMPARED}}
    stats.write_json(folder / "d1.json", {"unit": "location", "primary": {c: col for c in stats.NEST_GRID_COLUMNS}})
    six = {"locations": locs[:6], "mouse": ["A"] * 3 + ["B"] * 3,
           "scores": {m: (ours[:6] if m == "demix" else worse[m][:6]).tolist() for m in ("demix", *stats.COMPARED)},
           "stats": {m: {"p_holm": 0.03} for m in stats.COMPARED}}
    stats.write_json(folder / "d6.json", {"columns": {"leakage in territory": six}})
    seven = {"units": [f"L{i % 2}/r{i}" for i in range(6)], "location": [f"L{i % 2}" for i in range(6)],
             "scores": six["scores"], "stats": six["stats"]}
    stats.write_json(folder / "d7.json", {"unit": "recording", "primary": {c: seven for c in stats.NEST_GRID_COLUMNS}})
    return folder / "d1.json", folder / "d6.json", folder / "d7.json"


def test_nesting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stats, "NEST_BOOT", 300)                        # fewer resamples, for speed
    d1, d6, d7 = nesting_records(tmp_path)
    rec = stats.nesting(d1, d6, d7, mixed_model=False)
    assert [(r["dataset"], r["column"]) for r in rec["results"]] == [
        ("D1", "error curve"), ("D1", "leakage curve"), ("D6", "leakage in territory"), ("D7", "error curve"),
        ("D7", "leakage curve")]
    first = rec["results"][0]
    assert first["units_per_mouse"] == {"A": 3, "B": 3, "C": 3, "D": 3}
    row = next(r for r in first["rows"] if r["comparison"] == "fissa")
    per = row["A"]["per_mouse"]
    assert all(per[m]["mean"] < 0 for m in "ABC") and per["D"]["mean"] > 0 and per["D"]["n_negative"] == 0
    assert not row["A"]["agrees_in_every_mouse"] and row["significant"] and row["direction"] == -1
    c = row["C"]
    assert c["ci_low"] < c["ci_high"] and c["n_boot"] == stats.NEST_BOOT and 0 < c["p_holm"] <= 1
    assert stats.nesting_bootstrap(pd.Series([-1.0, -2.0, 1.0]), pd.Series(["a", "a", "b"])) == \
        stats.nesting_bootstrap(pd.Series([-1.0, -2.0, 1.0]), pd.Series(["a", "a", "b"]))   # seeded
    raw = {r["comparison"]: r["C"]["p"] for r in first["rows"]}
    assert {r["comparison"]: r["C"]["p_holm"] for r in first["rows"]} == metrics.holm(raw)
    assert "B" not in row and "C" not in rec["results"][2]["rows"][0] and "C" not in rec["results"][3]["rows"][0]
    assert rec["results"][3]["units_per_mouse"] == {"L0": 3, "L1": 3}       # D7: the location as the mouse
    assert stats.main(["nesting", "--d1", str(d1), "--d6", str(d6), "--d7", str(d7), "--no-mixed-model",
                       "--out", str(tmp_path / "out")]) == 0


def test_nesting_mixed_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("statsmodels")
    monkeypatch.setattr(stats, "NEST_BOOT", 50)
    rec = stats.nesting(*nesting_records(tmp_path), mixed_model=True)
    b = rec["results"][0]["rows"][0]["B"]
    assert b["df_t"] == 3 and {"p_t_holm", "p_z_holm", "singular", "var_mouse"} <= set(b)
    assert b["intercept"] == pytest.approx(rec["results"][0]["rows"][0]["mean_d"], abs=0.05)


# --------------------------------------------------------------- the cases a "+ terr." variant could not process

def flags_table(rows: list[tuple[str, str, str, str, str, str]]) -> pd.DataFrame:
    """A flags table (``pairing.COLUMNS``) from (dataset, movie, location, recording, base, method) rows."""
    return pd.DataFrame([{"dataset": d, "movie": mv, "location": loc, "recording": rec, "base": b, "method": m,
                          "reason": pairing.REASONS[m], "cases": 1} for d, mv, loc, rec, b, m in rows],
                        columns=list(pairing.COLUMNS))


def peer_results(folder: Path, cases: dict[str, tuple[bool, bool]]) -> None:
    """A results folder of the peers (``peers.RESULT_KEYS``): per case whether TUnCaT + terr.'s target was stuck
    and whether CNMF + terr. could not be fitted (a NaN trace and the flag), else a trace."""
    folder.mkdir(parents=True)
    for case, (stuck, no_fit) in cases.items():
        info_t = np.zeros(len(peers.TUNCAT_INFO))
        info_t[pairing.TUNCAT_STUCK] = float(stuck)
        np.savez(folder / f"{case}.npz", tuncat_astro=np.full(50, np.nan) if stuck else np.ones(50),
                 tuncat_astro_info=info_t, cnmf_astro=np.full(50, np.nan) if no_fit else np.ones(50),
                 cnmf_astro_info=np.array([3.0, 0.0, -2.0 if no_fit else 0.0, 0.0, 0.0]))


def test_pairing_collect_keys_and_mask(tmp_path: Path) -> None:
    d1 = tmp_path / "d1" / "locA_r1"
    d1.mkdir(parents=True)
    (d1 / "run.json").write_text(json.dumps({"location": "locA", "recording": "r1"}))
    peer_results(d1 / "compare" / "results", {
        "inj00-astro-x1": (True, True), "inj00-astro-x2": (True, True),      # a base flagged for both
        "inj01-ctrl-x1": (False, False), "M-007-astro-x0": (True, False), "M-007-astro-x1": (True, False)})
    peer_results(tmp_path / "d7" / "loc1_data2" / "compare" / "results", {"M-003-astro-x1": (False, True)})
    run6 = tmp_path / "d6" / "B_loc03_rec9"
    run6.mkdir(parents=True)
    (run6 / "run.json").write_text(json.dumps({"location": "B_loc03", "recording": "rec9"}))
    peer_results(run6 / "M" / "peers", {"M-002": (True, False), "M-005": (False, False)})
    peer_results(run6 / "R" / "peers", {"M-002": (False, False), "M-005": (False, True)})
    t = pairing.collect(tmp_path / "d1", tmp_path / "d7", tmp_path / "d6")
    got = {(r.dataset, r.movie, r.location, r.recording, r.base, r.method, r.cases) for r in t.itertuples()}
    assert got == {("D1", "", "locA", "r1", "inj00-astro", "tuncat_astro", 2),
                   ("D1", "", "locA", "r1", "inj00-astro", "cnmf_astro", 2),
                   ("D1", "", "locA", "r1", "M-007", "tuncat_astro", 2),
                   ("D7", "", "loc1", "loc1/data2", "M-003", "cnmf_astro", 1),
                   ("D6", "M", "B_loc03", "rec9", "M-002", "tuncat_astro", 1),
                   ("D6", "R", "B_loc03", "rec9", "M-005", "cnmf_astro", 1)}
    f = tmp_path / "flags.csv"
    assert pairing.main(["--d1", str(tmp_path / "d1"), "--d6", str(tmp_path / "d6"), "--d7", str(tmp_path / "d7"),
                         "--out", str(f)]) == 0
    back = pairing.load(f)
    assert pairing.keys(back, "D1", "tuncat_astro") == {("locA", "r1", "inj00-astro"), ("locA", "r1", "M-007")}
    assert pairing.keys(back, "D6", "cnmf_astro", movie="M") == set()
    assert pairing.keys(back, "D6", "cnmf_astro", movie=None) == {("B_loc03", "rec9", "M-005")}  # either movie
    inj = pd.DataFrame({"location": ["locA", "locA", "locA", "locB"], "recording": ["r1", "r1", "r2", "r1"],
                        "case": ["inj00-astro-x1", "inj01-ctrl-x1", "inj00-astro-x1", "inj00-astro-x1"]})
    got_mask = pairing.mask(inj, {("locA", "r1", "inj00-astro")}, case_col="case").tolist()
    assert got_mask == [True, False, False, False]
    assert pairing.load(None).empty
    bad = tmp_path / "bad" / "locA_r2"                                   # a base flagged in one case of two
    bad.mkdir(parents=True)
    (bad / "run.json").write_text(json.dumps({"location": "locA", "recording": "r2"}))
    peer_results(bad / "compare" / "results", {"inj00-astro-x1": (True, False), "inj00-astro-x2": (False, False)})
    with pytest.raises(SystemExit, match="flagged in 1 of its 2"):
        pairing.collect(tmp_path / "bad")
    odd = tmp_path / "odd" / "results"                                   # flagged, yet with a trace
    odd.mkdir(parents=True)
    np.savez(odd / "inj00-astro-x1.npz", tuncat_astro=np.ones(5), tuncat_astro_info=np.ones(len(peers.TUNCAT_INFO)))
    with pytest.raises(SystemExit, match="flagged yet has a trace"):
        pairing.case_flags(odd)


def test_d1_pairing() -> None:
    tables = d1_tables()
    plain = stats.d1(tables)
    assert json.dumps(stats.d1(tables, flags_table([]))) == json.dumps(plain)      # no flags: every case kept
    # TUnCaT + terr. leaves out one site of one recording; CNMF + terr. every site of location m1_loc01
    rows = [("D1", "", "m0_loc00", "r1", "inj00-astro", "tuncat_astro"),
            ("D1", "", "m0_loc00", "r1", "M-001", "tuncat_astro")]
    rows += [("D1", "", "m1_loc01", r, f"inj{j:02d}-{'astro' if j % 2 == 0 else 'control'}", "cnmf_astro")
             for r in ("r1", "r2") for j in range(3)]
    rec = stats.d1(tables, flags_table(rows))
    t = tables["injection"]
    c, p = rec["primary"]["error x1"], plain["primary"]["error x1"]
    out = (t.location == "m0_loc00") & (t.recording == "r1") & t.case.str.startswith("inj00-astro")
    g = t[(t.scale == 1.0) & ~out]
    loc = c["units"].index("m0_loc00")
    theirs = g[(g.method == "tuncat_astro") & (g.location == "m0_loc00")].err_05hz.median()
    ours = g[(g.method == "demix") & (g.location == "m0_loc00")].err_05hz.median()
    assert c["scores"]["tuncat_astro"][loc] == theirs and c["paired"]["tuncat_astro"]["ours"][loc] == ours
    assert c["scores"]["demix"] == p["scores"]["demix"]                   # ASTRID's own scores keep every case
    assert c["left_out"] == {"tuncat_astro": 1, "cnmf_astro": 6}          # one site at x1; three sites x two
    for m in ("tuncat", "fissa", "cnmf", "ring", "suite2p", "roi"):       # every other method: unchanged
        assert c["scores"][m] == p["scores"][m] and (m == "roi" or c["stats"][m]["p"] == p["stats"][m]["p"])
    d = np.asarray(c["paired"]["tuncat_astro"]["ours"]) - np.asarray(c["scores"]["tuncat_astro"])
    assert c["stats"]["tuncat_astro"]["p"] == wilcoxon(d).pvalue and c["stats"]["tuncat_astro"]["n"] == 8
    gone = c["units"].index("m1_loc01")                                   # no CNMF + terr. case left there
    assert np.isnan(c["scores"]["cnmf_astro"][gone]) and np.isnan(c["paired"]["cnmf_astro"]["ours"][gone])
    assert c["stats"]["cnmf_astro"]["n"] == 7 and c["paired"]["cnmf_astro"]["units"] == 7
    assert c["mean"]["cnmf_astro"] == pytest.approx(np.nanmean(c["scores"]["cnmf_astro"]))
    curve = rec["primary"]["error curve"]
    pc = pd.DataFrame({s: rec["primary"][f"error x{s:g}"]["paired"]["tuncat_astro"]["ours"] for s in LEVELS})
    np.testing.assert_allclose(curve["paired"]["tuncat_astro"]["ours"], pc.mean(axis=1).to_numpy(), rtol=0,
                               atol=1e-15)
    assert curve["left_out"]["tuncat_astro"] == 6                         # one site at each of six levels
    lk = rec["primary"]["leakage x2"]
    assert lk["left_out"] == {"tuncat_astro": 1} and "cnmf_astro" not in lk.get("paired", {})
    low = rec["secondary"]["low gain"]["x1"]
    assert low["cases_of"] == {"tuncat_astro": 47, "cnmf_astro": 42} and low["cases"] == 48
    assert "ASTRID on its cases" in stats.d1_markdown(rec) and "(of 47)" in stats.d1_markdown(rec)


def test_d7_pairing_is_not_a_failure(tmp_path: Path) -> None:
    for name, seed in (("loc1_data1", 0), ("loc1_data2", 1), ("loc2_data1", 2), ("loc2_data3", 3)):
        d7_recording(tmp_path, name, seed)
    plain = stats.d7(tmp_path)
    flags = flags_table([("D7", "", "loc1", "loc1/data2", "inj00-astro", "cnmf_astro"),
                         ("D7", "", "loc1", "loc1/data2", "M-007", "cnmf_astro")])
    rec = stats.d7(tmp_path, flags=flags)
    assert rec["failures"]["injection"]["left_out"] == {"tuncat_astro": 0, "cnmf_astro": 6}
    assert rec["failures"]["leakage"]["left_out"]["cnmf_astro"] == 6
    assert rec["failures"]["injection"]["cnmf"] == plain["failures"]["injection"]["cnmf"]
    assert rec["failures"]["injection"]["cnmf_astro"] == 0
    c = rec["primary"]["error x1"]
    assert c["paired"]["cnmf_astro"]["units"] == 4 and c["left_out"] == {"cnmf_astro": 1}
    s = pd.read_csv(tmp_path / "loc1_data2" / "scores" / "injection_scores.csv").set_index(["case", "method"])
    assert c["scores"]["cnmf_astro"][1] == s.loc[("inj01-astro-x1", "cnmf_astro"), "err_05hz"]   # the other site
    assert c["paired"]["cnmf_astro"]["ours"][1] == s.loc[("inj01-astro-x1", "demix"), "err_05hz"]
    lk = rec["primary"]["leakage x1"]
    assert np.isnan(lk["scores"]["cnmf_astro"][1]) and lk["stats"]["cnmf_astro"]["n"] == 3   # no case left there
    assert "cnmf_astro" in rec["locations"]["leakage x1"]["loc1"]["ours_mean"]
    assert "Left out (injection" in stats.d7_markdown(rec)
    assert "left_out" not in plain["failures"]["injection"]


def test_d6_pairing() -> None:
    parts = d6_score_rows()
    plain = stats.d6_tables(parts)
    assert json.dumps(stats.d6_tables(parts, flags_table([]))) == json.dumps(plain)
    flags = flags_table([("D6", "R", "B_loc03", "rec2", "M-000", "tuncat_astro"),     # R only: out on both
                         ("D6", "M", "C_loc05", "rec4", "M-000", "tuncat_astro"),
                         ("D6", "M", "C_loc05", "rec4", "M-001", "tuncat_astro")])    # all of C_loc05's "in"
    rec = stats.d6_tables(parts, flags)
    assert rec["left_out"] == {"tuncat_astro": 3} and rec["failures"] == plain["failures"]
    col = rec["columns"]["leakage in territory"]
    t = pd.concat(parts)
    b = col["locations"].index("B_loc03")
    keep = (t.territory == "in") & (t.location == "B_loc03") & (t.case != "M-000")
    assert col["scores"]["tuncat_astro"][b] == t[keep & (t.method == "tuncat_astro")].leak_5hz.median()
    assert col["paired"]["tuncat_astro"]["ours"][b] == t[keep & (t.method == "demix")].leak_5hz.median()
    assert np.isnan(col["scores"]["tuncat_astro"][col["locations"].index("C_loc05")])
    assert col["stats"]["tuncat_astro"]["n"] == 4 and col["paired"]["tuncat_astro"]["left_out"] == 3
    assert col["stats"]["fissa"] == plain["columns"]["leakage in territory"]["stats"]["fissa"]
    out = rec["columns"]["leakage outside territory"]                     # no "out" case left out
    assert out["paired"]["tuncat_astro"]["left_out"] == 0
    assert out["stats"]["tuncat_astro"] == plain["columns"]["leakage outside territory"]["stats"]["tuncat_astro"]
    assert "Left out (cases the variant could not process" in stats.d6_markdown(rec)


def test_nesting_pairs_astrid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stats, "NEST_BOOT", 50)
    d1, d6, d7 = nesting_records(tmp_path)
    rec1 = json.loads(d1.read_text())
    col = rec1["primary"]["error curve"]
    units = col["units"]
    ours = [s - 1.0 for s in col["scores"]["demix"]]                      # ASTRID far better on its cases
    ours[0] = float("nan")                                                # a unit without the variant's cases
    for c in rec1["primary"].values():
        c["paired"] = {"tuncat_astro": {"ours": ours, "ours_mean": float(np.nanmean(ours)), "units": len(units) - 1}}
    stats.write_json(d1, rec1)
    rec = stats.nesting(d1, d6, d7, mixed_model=False)
    row = next(r for r in rec["results"][0]["rows"] if r["comparison"] == "tuncat_astro")
    d = np.asarray(ours[1:]) - np.asarray(col["scores"]["tuncat_astro"][1:])
    assert row["n"] == len(units) - 1 and row["mean_d"] == pytest.approx(d.mean())
    assert sum(v["n"] for v in row["A"]["per_mouse"].values()) == len(units) - 1
    other = next(r for r in rec["results"][0]["rows"] if r["comparison"] == "fissa")
    assert other["n"] == len(units)
    six = next(r for r in rec["results"][2]["rows"] if r["comparison"] == "tuncat_astro")
    assert six["n"] == 6                                                  # D6's column has no paired scores
    assert "none" not in stats.nesting_markdown(rec)
    for c in rec1["primary"].values():                                    # a whole mouse without the variant
        c["paired"]["tuncat_astro"]["ours"] = [float("nan")] * 3 + ours[3:]
    stats.write_json(d1, rec1)
    rec = stats.nesting(d1, d6, d7, mixed_model=False)
    row = next(r for r in rec["results"][0]["rows"] if r["comparison"] == "tuncat_astro")
    assert "A" not in row["A"]["per_mouse"] and row["n"] == len(units) - 3
    assert "| none |" in stats.nesting_markdown(rec)
