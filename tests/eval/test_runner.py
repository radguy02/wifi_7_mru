"""Tests for the experiment runner (PLAN 6.2)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from mrucora.config import ConfigError
from mrucora.eval.runner import ExperimentError, expand, run_experiment
from mrucora.run import main

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def _write(tmp: Path, body: str) -> Path:
    path = tmp / "exp.yaml"
    path.write_text(body.replace("BASE", str(CONFIGS / "base_enterprise.yaml")))
    return path


SMALL = """
extends: BASE
name: runner_test
schemes: [ilp, mrucora, equal_split, per_ap_mru]
topology: {n_stas: 6}
sweep:
  phy.bandwidth_mhz: [80, 160]
  traffic.coord_overhead_ms: [0.0, 0.5]
"""


def test_expand_builds_valid_configs(tmp_path: Path) -> None:
    keys, points = expand(_write(tmp_path, SMALL))
    assert keys == ["phy.bandwidth_mhz", "traffic.coord_overhead_ms"]
    assert [p for p, _ in points] == [
        {"phy.bandwidth_mhz": 80, "traffic.coord_overhead_ms": 0.0},
        {"phy.bandwidth_mhz": 80, "traffic.coord_overhead_ms": 0.5},
        {"phy.bandwidth_mhz": 160, "traffic.coord_overhead_ms": 0.0},
        {"phy.bandwidth_mhz": 160, "traffic.coord_overhead_ms": 0.5},
    ]
    cfg = points[3][1]
    assert cfg.phy.bandwidth_mhz == 160 and cfg.topology.n_stas == 6 and cfg.name == "runner_test"
    assert cfg.topology.ap_placement == "cell_center"  # inherited from the base


def test_rerun_reproduces_results_exactly(tmp_path: Path) -> None:
    exp = _write(tmp_path, SMALL)
    a = run_experiment(exp, tmp_path / "a", procs=1, n_topologies=2)
    b = run_experiment(exp, tmp_path / "b", procs=2, n_topologies=2)
    assert a.read_bytes() == b.read_bytes()
    rows = list(csv.DictReader(a.open()))
    assert len(rows) == 4 * 2 * 4  # points x topologies x schemes
    for r in rows:  # 6 stations over 4 APs
        assert 2 <= int(r["max_stas_per_ap"]) <= 6 and 0 <= int(r["min_stas_per_ap"]) <= 1
    for r in rows:
        gap = float(r["gap_to_ilp_pct"])
        assert gap == 0.0 if r["scheme"] == "ilp" else gap >= -1e-9
    # Overhead lowers the coordinated schemes only, and only their realized throughput.
    get = {(r["phy.bandwidth_mhz"], r["traffic.coord_overhead_ms"], r["index"], r["scheme"]): r
           for r in rows}  # fmt: skip
    for scheme, coordinated in (("mrucora", True), ("equal_split", False)):
        r0, r5 = get["80", "0.0", "0", scheme], get["80", "0.5", "0", scheme]
        ratio = float(r5["total_mbps"]) / float(r0["total_mbps"])
        assert ratio == pytest.approx((5.484 - 0.5) / 5.484 if coordinated else 1.0)
        assert r5["plan_min_mbps"] == r0["plan_min_mbps"]
    assert (tmp_path / "a" / "timing.csv").exists() and (tmp_path / "a" / "points.yaml").exists()


def test_sweeping_the_base(tmp_path: Path) -> None:
    other = tmp_path / "base_other.yaml"  # a second base: the enterprise one with 6 dB walls
    other.write_text((CONFIGS / "base_enterprise.yaml").read_text().replace(
        "wall_loss_db: 7.0", "wall_loss_db: 6.0"))  # fmt: skip
    body = SMALL.replace("sweep:", f"sweep:\n  extends: [{other}, BASE]").replace(
        "BASE", str(CONFIGS / "base_enterprise.yaml"))  # fmt: skip
    (tmp_path / "exp.yaml").write_text(body)
    _, points = expand(tmp_path / "exp.yaml")
    assert {c.topology.wall_loss_db for _, c in points} == {6.0, 7.0}


@pytest.mark.parametrize(
    ("body", "err"),
    [
        (SMALL.replace("equal_split", "nonsense"), KeyError),
        (SMALL.replace("phy.bandwidth_mhz", "phy.bandwith_mhz"), ExperimentError),
        (SMALL.replace("[80, 160]", "[80, 100]"), ConfigError),
        (SMALL.replace("[80, 160]", "[]"), ExperimentError),
    ],
)
def test_bad_experiments_fail_before_running(tmp_path: Path, body: str, err: type) -> None:
    with pytest.raises(err):
        expand(_write(tmp_path, body))


def test_cli(tmp_path: Path) -> None:
    exp = _write(tmp_path, SMALL)
    main(["--config", str(exp), "--out", str(tmp_path / "cli"), "--procs", "1",
          "--topologies", "1"])  # fmt: skip
    assert len(list(csv.DictReader((tmp_path / "cli" / "results.csv").open()))) == 4 * 4
    with pytest.raises(SystemExit):  # refuses to overwrite existing results
        main(["--config", str(exp), "--out", str(tmp_path / "cli"), "--procs", "1",
              "--topologies", "1"])  # fmt: skip
