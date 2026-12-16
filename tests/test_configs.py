"""Every shipped config loads, and its MCS thresholds match their stated derivation."""

from __future__ import annotations

from pathlib import Path

import pytest

from mrucora.config import load_config
from mrucora.net.topology import build_topology
from mrucora.phy.mcs import sinr_thresholds_from_sensitivity

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))


def test_configs_exist() -> None:
    assert CONFIGS


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_config_loads_and_builds(path: Path) -> None:
    cfg = load_config(path)
    if "Table 36-67" in cfg.phy.mcs_sinr_source:
        expected = sinr_thresholds_from_sensitivity(cfg.phy.noise_figure_db)
        assert cfg.phy.mcs_min_sinr_db == pytest.approx(expected, abs=1e-9)
    topo = build_topology(cfg, 0)
    assert topo.n_aps == cfg.topology.n_aps
    assert topo.n_stas == cfg.topology.n_stas
