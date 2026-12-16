"""Every shipped config loads (experiment files: every sweep point); thresholds match sources."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from mrucora.config import ExperimentCfg, load_config
from mrucora.eval.runner import expand
from mrucora.net.topology import build_topology
from mrucora.phy.mcs import sinr_thresholds_from_sensitivity

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))


def test_configs_exist() -> None:
    assert CONFIGS


def _configs(path: Path) -> list[ExperimentCfg]:
    """A base config, or every sweep point of an experiment file (one with extends/sweep)."""
    data = yaml.safe_load(path.read_text())
    if "extends" in data or "sweep" in data:
        return [cfg for _, cfg in expand(path)[1]]
    return [load_config(path)]


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_config_loads_and_builds(path: Path) -> None:
    for cfg in _configs(path):
        _check(cfg)


def _check(cfg: ExperimentCfg) -> None:
    if "Table 36-67" in cfg.phy.mcs_sinr_source:
        expected = sinr_thresholds_from_sensitivity(cfg.phy.noise_figure_db)
        assert cfg.phy.mcs_min_sinr_db == pytest.approx(expected, abs=1e-9)
    topo = build_topology(cfg, 0)
    assert topo.n_aps == cfg.topology.n_aps
    assert topo.n_stas == cfg.topology.n_stas
