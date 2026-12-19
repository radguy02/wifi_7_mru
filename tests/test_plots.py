"""Tests for the paper figures and tables (PLAN M8), on small hand-made results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from mrucora import plots
from mrucora.config import config_to_dict, load_config
from mrucora.eval.stats import mean_ci, paired_gain

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _cfg(**over: Any) -> dict[str, Any]:
    d = config_to_dict(load_config(CONFIGS / "base_enterprise.yaml"))
    d["topology"]["n_stas"] = 8
    for k, v in over.items():
        sec, key = k.split(".")
        d[sec][key] = v
    return d


def _write(dir_: Path, rows: list[dict[str, Any]], points: list[dict[str, Any]]) -> Path:
    dir_.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(dir_ / "results.csv", index=False)
    (dir_ / "points.yaml").write_text(yaml.safe_dump(points))
    return dir_


@pytest.fixture
def results(tmp_path: Path) -> Path:
    r = tmp_path / "results"
    # E1: two topologies per bandwidth; MRU-CoRA worst station 10/12, without MRU 8/10.
    e1 = []
    for bw in (160, 320):
        for i, (a, b) in enumerate(((10.0, 8.0), (12.0, 10.0))):
            for s, v in (("mrucora", a), ("co_ofdma_no_mru", b), ("mrucora_no_phase3", a),
                         ("mrucora_proportional", b)):  # fmt: skip
                e1.append({"phy.bandwidth_mhz": bw, "index": i, "scheme": s, "min_mbps": v,
                           "total_mbps": 40 * v, "jain": 0.9})  # fmt: skip
    _write(r / "e1_mru_gain", e1,
           [{"point": {"phy.bandwidth_mhz": bw}, "config": _cfg(**{"phy.bandwidth_mhz": bw})}
            for bw in (160, 320)])  # fmt: skip
    # E2: two overheads; coordinated schemes scale with (T - o) / T.
    e2 = []
    coord = {"mrucora": True, "co_ofdma_no_mru": True, "per_ap_mru": False, "equal_split": False,
             "greedy": True}  # fmt: skip
    base = {"mrucora": 20.0, "co_ofdma_no_mru": 15.0, "per_ap_mru": 12.0, "equal_split": 8.0,
            "greedy": 15.5}  # fmt: skip
    for o in (0.0, 0.5):
        for i in range(2):
            for s, v in base.items():
                f = (5.484 - o) / 5.484 if coord[s] else 1.0
                e2.append({"traffic.coord_overhead_ms": o, "index": i, "scheme": s,
                           "coordinated": coord[s], "min_mbps": (v + i) * f,
                           "total_mbps": 50 * (v + i) * f, "jain": 0.8})  # fmt: skip
    _write(r / "e2_coord_gain", e2,
           [{"point": {"traffic.coord_overhead_ms": o},
             "config": _cfg(**{"traffic.coord_overhead_ms": o, "phy.bandwidth_mhz": 160})}
            for o in (0.0, 0.5)])  # fmt: skip
    # G3, N <= 16: ILP planning optimum 10 on two instances. Realized: MRU-CoRA 10/10, no-MRU
    # 8/10 (planned 10/10: the table must use realized rates), the ILP's own allocation 10/9.
    gap = []
    for i in range(2):
        for s, v, real, t in (("ilp", 10.0, 10.0 if i == 0 else 9.0, 200.0),
                              ("mrucora", 10.0, 10.0, 7.0),
                              ("co_ofdma_no_mru", 10.0, 8.0 if i == 0 else 10.0, 5.0),
                              ("proportional_split", 5.0, 5.0, 2.0)):  # fmt: skip
            gap.append({"scenario": "enterprise", "bandwidth_mhz": 80, "n_aps": 4, "n_stas": 16,
                        "index": i, "seed": 2026, "scheme": s, "status": "OPTIMAL",
                        "min_mbps": v, "sum_mbps": 4 * v, "real_min_mbps": real,
                        "real_sum_mbps": 4 * real, "time_ms": t})  # fmt: skip
    (r / "m4_gap").mkdir(parents=True)
    pd.DataFrame(gap).to_csv(r / "m4_gap" / "gap_eval.csv", index=False)
    # G3, N = 32.
    big, timing = [], []
    for bw in (160, 320):
        for i in range(2):
            for s, v, t in (("ilp", 30.0, 7000.0), ("mrucora", 30.0, 40.0),
                            ("co_ofdma_no_mru", 24.0, 30.0)):  # fmt: skip
                status = "OPTIMAL" if s == "ilp" else "OK"
                big.append({"phy.bandwidth_mhz": bw, "index": i, "scheme": s, "status": status,
                            "plan_min_mbps": v, "min_mbps": v})  # fmt: skip
                timing.append({"phy.bandwidth_mhz": bw, "index": i, "scheme": s, "time_ms": t})
    # Interference: 2 loads x 2 spacings x 2 topologies. At 20 m sharing helps (12 vs 10 and 10
    # vs 10), naive sharing collapses; per-AP MRU leaves 1 station unserved in one topology.
    inter = []
    for n in (32, 48):
        for d in (10.0, 20.0):
            for i in range(2):
                vals = {"mrucora": 10.0, "mrucora_no_reuse": 10.0, "mrucora_naive_reuse": 10.0,
                        "co_ofdma_no_mru": 8.0, "per_ap_mru": 6.0, "greedy": 7.0,
                        "equal_split": 4.0}  # fmt: skip
                if d == 20.0:
                    vals.update(mrucora=12.0 if i == 0 else 10.0, mrucora_naive_reuse=3.0)
                for s, v in vals.items():
                    served = n - 1 if (s == "per_ap_mru" and i == 0) else n
                    inter.append({"topology.ap_spacing_m": d, "topology.n_stas": n, "index": i,
                                  "scheme": s, "min_mbps": v, "n_served": served})  # fmt: skip
    _write(r / "interference", inter,
           [{"point": {"topology.ap_spacing_m": d, "topology.n_stas": n},
             "config": _cfg(**{"topology.ap_spacing_m": d, "topology.n_stas": n,
                               "phy.bandwidth_mhz": 160})}
            for d in (10.0, 20.0) for n in (32, 48)])  # fmt: skip
    (r / "g3_optimality_n32").mkdir(parents=True)
    pd.DataFrame(big).to_csv(r / "g3_optimality_n32" / "results.csv", index=False)
    pd.DataFrame(timing).to_csv(r / "g3_optimality_n32" / "timing.csv", index=False)
    return r


def test_stats() -> None:
    m, h = mean_ci(pd.Series([10.0, 12.0]))
    assert m == 11.0 and h == pytest.approx(1.96)  # std 1.414 / sqrt(2) = 1
    g = paired_gain(pd.Series([10.0, 12.0, 5.0]), pd.Series([8.0, 10.0, 5.0]))
    assert (g.n, g.better, g.equal, g.worse) == (3, 2, 1, 0)
    assert g.diff == pytest.approx(4 / 3) and g.rel_pct == pytest.approx(100 * (4 / 3) / (23 / 3))


def test_make_all_writes_every_file(results: Path, tmp_path: Path) -> None:
    files = plots.make_all(results, tmp_path / "out")
    names = sorted(f.name for f in files)
    assert names == sorted([
        "fig_layout.pdf", "fig_layout.png", "fig_e1_mru_gain.pdf", "fig_e1_mru_gain.png",
        "fig_e1_cdf.pdf", "fig_e1_cdf.png", "fig_e2_overhead.pdf", "fig_e2_overhead.png",
        "fig_interference.pdf", "fig_interference.png",
        "tab_params.tex", "tab_optimality.tex", "tab_e1.tex", "tab_e2.tex",
        "tab_interference.tex",
        "tab_params.csv", "tab_optimality.csv", "tab_e1.csv", "tab_e2.csv",
        "tab_interference.csv"])  # fmt: skip
    assert all(f.stat().st_size > 0 for f in files)


def test_output_is_byte_identical_on_rerun(results: Path, tmp_path: Path) -> None:
    a = plots.make_all(results, tmp_path / "a")
    b = plots.make_all(results, tmp_path / "b")
    for fa, fb in zip(a, b, strict=True):
        assert fa.read_bytes() == fb.read_bytes(), fa.name
    pdf = (tmp_path / "a" / "fig_e1_cdf.pdf").read_bytes()
    assert b"CreationDate" not in pdf
    assert b"Type3" not in pdf  # TrueType fonts (IEEE PDF eXpress rejects Type 3)


def test_tables_hold_the_numbers_of_the_csvs(results: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    e1 = plots.tab_e1(results / "e1_mru_gain", out).read_text()
    assert "MRU-CoRA & 11.0 $\\pm$ 2.0 & 440 $\\pm$ 78" in e1  # mean of 10, 12
    assert "+22.2\\% (better in 2/2)" in e1  # paired gain 2 / mean 9
    e2 = plots.tab_e2(results / "e2_coord_gain", out).read_text()
    assert "Per-AP MRU & no & 12.5" in e2
    # break-even o = T (1 - p / c) with c = 20.5, p = 12.5 (worst station)
    assert f"$o$ = {5.484 * (1 - 12.5 / 20.5):.2f}\\,ms (worst station)" in e2
    opt = plots.tab_optimality(results / "m4_gap" / "gap_eval.csv",
                               results / "g3_optimality_n32", out).read_text()  # fmt: skip
    assert "MRU-CoRA & 100.0 & 0.00 & 7.0 & 100.0 & 0.00 & 40 & 100.0 & 0.00 & 40" in opt
    assert "Co-OFDMA w/o MRU & 50.0 & 10.00" in opt  # one of two at the optimum, gaps 20 and 0
    assert "Proportional split & 0.0 & 50.00 & 2.0 & -- & -- & --" in opt
    assert "ILP & 50.0 & 5.00 & 200 & 100.0 & 0.00 & 7.0\\,s" in opt  # realized 10 and 9 of 10
    assert "ILP proven optimal in 100\\% ($N \\le 16$) and 100\\% ($N = 32$)" in opt
    assert "\\begin{table*}" in opt
    params = plots.tab_params(results / "e1_mru_gain", results / "e2_coord_gain", out).read_text()
    assert "160/320\\,MHz (E1), 160\\,MHz (E2)" in params and "0/0.5\\,ms" in params
    assert "Stations & 8, uniform" in params


def test_interference_table(results: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    tex = plots.tab_interference(results / "interference", out).read_text()
    # 20 m: MRU-CoRA 11 vs no sharing 10 -> +10.0 %, lower in 0 topologies; unserved (1 + 0) / 2
    assert "32 & 20 & 11.0 & 10.0 & 3.0 & 8.0 & 6.0 & 7.0 & 4.0 & +10.0\\% (0) & 0.50" in tex
    assert "48 & 10 & 10.0 & 10.0 & 10.0 & 8.0 & 6.0 & 7.0 & 4.0 & +0.0\\% (0) & 0.50" in tex
    assert "\\begin{table*}" in tex
    csv = pd.read_csv(out / "tab_interference.csv", nrows=4)
    row = csv[(csv.Stations == 32) & (csv["AP spacing (m)"] == 20)].iloc[0]
    assert row["MRU-CoRA: worst station mean (Mb/s)"] == 11.0
    assert row["Sharing gain over no sharing (%)"] == 10.0
    assert row["Per-AP MRU unserved stations (mean)"] == 0.5
    params = plots.tab_params(results / "e1_mru_gain", results / "e2_coord_gain", out,
                              results / "interference").read_text()  # fmt: skip
    assert "AP spacing 10/20\\,m, 32/48 stations, 160\\,MHz" in params


def test_csv_copies_hold_the_same_numbers(results: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    plots.make_all(results, out)
    for name in ("tab_params", "tab_optimality", "tab_e1", "tab_e2", "tab_interference"):
        text = (out / f"{name}.csv").read_text(encoding="ascii")
        assert "\\" not in text and "$" not in text, name  # no LaTeX left
    e1 = pd.read_csv(out / "tab_e1.csv", nrows=8)
    row = e1[(e1["Bandwidth (MHz)"] == 160) & (e1.Scheme == "MRU-CoRA")].iloc[0]
    assert (row["Worst station mean (Mb/s)"], row["Worst station 95% CI (+/- Mb/s)"]) == (11.0, 2.0)
    assert row["Total mean (Mb/s)"] == 440 and row["Jain index (mean)"] == 0.9
    assert "+22.2% (better in 2/2)" in (out / "tab_e1.csv").read_text()
    e2 = pd.read_csv(out / "tab_e2.csv", nrows=5).set_index("Scheme")
    assert e2.loc["Per-AP MRU", "Coordinated"] == "no"
    assert e2.loc["Per-AP MRU", "Worst station mean (Mb/s)"] == 12.5
    opt = pd.read_csv(out / "tab_optimality.csv", nrows=4, dtype=str).set_index("Scheme")
    assert opt.loc["ILP", "N = 32, 160 MHz: median time (ms)"] == "7000"
    assert opt.loc["ILP", "N <= 16 (80/160 MHz): mean gap (%)"] == "5.00"
    assert opt.loc["Proportional split", "N = 32, 320 MHz: optimal (%)"] == "not run"
    assert opt.loc["MRU-CoRA", "N <= 16 (80/160 MHz): median time (ms)"] == "7.0"
    assert opt.loc["Co-OFDMA w/o MRU", "N <= 16 (80/160 MHz): mean gap (%)"] == "10.00"
    params = (out / "tab_params.csv").read_text()
    assert "160/320 MHz (E1), 160 MHz (E2)" in params and "12.8 us + 0.8 us" in params


def test_cli(results: Path, tmp_path: Path) -> None:
    plots.main(["--results", str(results), "--out", str(tmp_path / "cli")])
    assert (tmp_path / "cli" / "fig_e2_overhead.pdf").exists()
