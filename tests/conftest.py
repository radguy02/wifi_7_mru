"""Shared test fixtures."""

from __future__ import annotations

import copy
from typing import Any

import pytest

# Placeholder numbers for exercising the config machinery only. They are NOT cited values and must
# never be copied into configs/: real thresholds and path-loss parameters need a source.
_VALID_CFG: dict[str, Any] = {
    "name": "test",
    "seed": 12345,
    "n_topologies": 3,
    "schemes": ["ilp", "mrucora"],
    "phy": {
        "bandwidth_mhz": 80,
        "carrier_freq_ghz": 6.0,
        "ap_tx_power_dbm": 20.0,
        "noise_figure_db": 7.0,
        "nss": 1,
        "mcs_min_sinr_db": [float(2 * i) for i in range(14)],
        "mcs_sinr_source": "TEST FIXTURE - not real data",
        "conflict_rule": "rate_gain",
        "reuse_rate": "interference_free",
    },
    "topology": {
        "scenario": "enterprise",
        "n_aps": 2,
        "n_stas": 6,
        "ap_spacing_m": 10.0,
        "ap_placement": "cell_center",
        "ap_height_m": 3.0,
        "sta_height_m": 1.0,
        "breakpoint_m": 10.0,
        "wall_spacing_m": 20.0,
        "wall_loss_db": 7.0,
        "shadowing_sigma_db": 5.0,
        "pathloss_source": "TEST FIXTURE - not real data",
    },
    "traffic": {"model": "full_buffer", "txop_ms": 5.484, "coord_overhead_ms": 0.0},
    "alloc": {"objective": "sum"},
}


@pytest.fixture
def cfg_dict() -> dict[str, Any]:
    """A fresh, valid experiment config as a plain dict (safe to mutate)."""
    return copy.deepcopy(_VALID_CFG)
