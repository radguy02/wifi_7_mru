"""Shared test fixtures (``cfg_dict``; ``phy`` and ``toy`` for hand-made allocation problems)."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import networkx as nx
import numpy as np
import pytest

from mrucora.alloc.model import Problem
from mrucora.config import PhyCfg, config_from_dict
from mrucora.net.topology import Topology
from mrucora.phy.patterns import load_patterns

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


def toy_problem(
    phy: PhyCfg,
    assoc: list[int],
    per_tone_bps: list[float],
    edges: tuple[tuple[int, int], ...] = (),
    bw_mhz: int = 80,
    backlog_bits: list[float] | None = None,
    qos_min_bps: list[float] | None = None,
    txop_s: float = 1e-3,
    **_: Any,
) -> Problem:
    """Problem with given associations and rate = per_tone_bps[n] * data tones of the pattern."""
    n_aps = max(assoc) + 1
    n = len(assoc)
    gain = np.full((n_aps, n), -120.0)
    gain[assoc, np.arange(n)] = -60.0
    topo = Topology(np.zeros((n_aps, 3)), np.zeros((n, 3)), gain, np.array(assoc))
    patterns = load_patterns(bw_mhz)
    tones = np.array([p.data_tones for p in patterns], dtype=float)
    rate = np.outer(per_tone_bps, tones)
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges)
    return Problem(
        topology=topo,
        patterns=patterns,
        rate_bps=rate,
        rate_reuse_bps=rate.copy(),
        conflict=graph,
        backlog_bits=np.full(n, np.inf) if backlog_bits is None else np.array(backlog_bits),
        weights=np.ones(n),
        qos_min_bps=None if qos_min_bps is None else np.array(qos_min_bps),
        txop_s=txop_s,
        phy=phy,
    )


# Table 36-67 thresholds with NF 7 dB (same as the base configs).
THR = [11.99, 14.99, 16.99, 19.99, 23.99, 27.99, 28.99, 29.99, 34.99, 36.99, 39.99, 41.99, 44.99,
       47.99]  # fmt: skip


@pytest.fixture
def phy(cfg_dict: dict[str, Any]) -> PhyCfg:
    """80 MHz PHY with the real MCS thresholds."""
    cfg_dict["phy"]["mcs_min_sinr_db"] = THR
    return config_from_dict(cfg_dict).phy


@pytest.fixture
def toy(phy: PhyCfg) -> Callable[..., Problem]:
    """``toy(assoc, per_tone_bps, edges=(), ...)`` -> hand-made Problem (see toy_problem)."""

    def make(*args: Any, **kwargs: Any) -> Problem:
        return toy_problem(phy, *args, **kwargs)

    return make
