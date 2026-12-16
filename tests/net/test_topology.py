"""Tests for mrucora.net.topology (PLAN tasks 2.1 and 0.3)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mrucora.config import ExperimentCfg, config_from_dict
from mrucora.net.topology import associate, build_topology, cell_origins, grid_shape


def _cfg(cfg_dict: dict[str, Any], **topo: Any) -> ExperimentCfg:
    cfg_dict["topology"].update(topo)
    return config_from_dict(cfg_dict)


@pytest.mark.parametrize(
    ("m", "shape"), [(1, (1, 1)), (2, (1, 2)), (3, (1, 3)), (4, (2, 2)), (5, (2, 3)), (6, (2, 3))]
)
def test_grid_shape(m: int, shape: tuple[int, int]) -> None:
    assert grid_shape(m) == shape


def test_enterprise_aps_on_tgax_ceiling_grid(cfg_dict: dict[str, Any]) -> None:
    # TGax enterprise office: APs at (5,5), (15,5), (5,15), (15,15), z = 3 m.
    cfg = _cfg(cfg_dict, n_aps=4)
    topo = build_topology(cfg, 0)
    assert topo.ap_xyz_m.tolist() == [[5, 5, 3], [15, 5, 3], [5, 15, 3], [15, 15, 3]]
    assert np.all(topo.sta_xyz_m[:, 2] == 1.0)


def test_residential_aps_random_inside_their_apartment(cfg_dict: dict[str, Any]) -> None:
    cfg = _cfg(cfg_dict, scenario="residential", n_aps=6, ap_placement="random_in_cell",
               ap_height_m=1.5, sta_height_m=1.5)  # fmt: skip
    topo = build_topology(cfg, 3)
    origins = cell_origins(cfg.topology)
    rel = topo.ap_xyz_m[:, :2] - origins
    assert np.all((rel >= 0) & (rel < cfg.topology.ap_spacing_m))


def test_stations_inside_occupied_cells(cfg_dict: dict[str, Any]) -> None:
    cfg = _cfg(cfg_dict, n_aps=3, n_stas=200)  # 1 x 3 grid of 10 m cells
    xy = build_topology(cfg, 0).sta_xyz_m[:, :2]
    assert np.all((xy[:, 0] >= 0) & (xy[:, 0] < 30) & (xy[:, 1] >= 0) & (xy[:, 1] < 10))


def test_every_station_associated_to_strongest_ap(cfg_dict: dict[str, Any]) -> None:
    cfg = _cfg(cfg_dict, n_aps=4, n_stas=40)
    topo = build_topology(cfg, 5)
    assert topo.assoc.shape == (40,)
    assert set(topo.assoc.tolist()) <= set(range(4))
    assert np.array_equal(topo.assoc, np.argmax(topo.gain_db, axis=0))
    assert sum(len(topo.stations_of(m)) for m in range(4)) == 40


def test_associate_picks_max() -> None:
    g = np.array([[-60.0, -80.0], [-70.0, -65.0]])
    assert associate(g).tolist() == [0, 1]


def test_same_config_and_seed_same_topology(cfg_dict: dict[str, Any]) -> None:
    # PLAN 0.3 acceptance: same config + seed gives the identical topology twice.
    cfg = _cfg(cfg_dict, n_aps=4, n_stas=20)
    a, b = build_topology(cfg, 7), build_topology(cfg, 7)
    for name in ("ap_xyz_m", "sta_xyz_m", "gain_db", "assoc"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    c = build_topology(cfg, 8)
    assert not np.array_equal(a.sta_xyz_m, c.sta_xyz_m)


def test_topology_is_read_only(cfg_dict: dict[str, Any]) -> None:
    topo = build_topology(config_from_dict(cfg_dict), 0)
    with pytest.raises(ValueError):
        topo.gain_db[0, 0] = 0.0


def test_fixed_seed_snapshot(cfg_dict: dict[str, Any]) -> None:
    # Guards against silent changes to placement, shadowing or seeding (regenerate on purpose only).
    cfg = _cfg(cfg_dict, n_aps=2, n_stas=4)
    topo = build_topology(cfg, 0)
    np.testing.assert_allclose(topo.sta_xyz_m, SNAPSHOT_STA_XYZ, atol=1e-9)
    np.testing.assert_allclose(topo.gain_db, SNAPSHOT_GAIN_DB, atol=1e-9)
    assert topo.assoc.tolist() == SNAPSHOT_ASSOC


# Recorded 2026-12-16 (seed 12345, index 0, enterprise fixture). Station 0's link to AP 0 has a
# +12.5 dB shadowing draw; checked by hand: d = 4.172 m, PL = 60.417 dB, gain = -72.952 dB.
SNAPSHOT_STA_XYZ = [
    [1.949046127, 2.974887584, 1.0],
    [12.66061865, 5.906206974, 1.0],
    [12.475704622, 1.026458953, 1.0],
    [4.925570095, 1.615578682, 1.0],
]
SNAPSHOT_GAIN_DB = [
    [-72.952487445, -62.87149914, -72.461233264, -59.501541514],
    [-74.654896432, -55.036376218, -60.976781175, -72.360523266],
]
SNAPSHOT_ASSOC = [0, 1, 1, 0]
