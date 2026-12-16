"""Tests for mrucora.net.conflict (PLAN task 2.3)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from mrucora.config import PhyCfg, config_from_dict
from mrucora.net.conflict import channel_noise_dbm, conflict_graph, pairwise_sinr_db
from mrucora.net.topology import Topology, build_topology


def _topo(gain_db: list[list[float]]) -> Topology:
    g = np.array(gain_db, dtype=float)
    m, n = g.shape
    return Topology(
        ap_xyz_m=np.zeros((m, 3)),
        sta_xyz_m=np.zeros((n, 3)),
        gain_db=g,
        assoc=np.argmax(g, axis=0),
    )


@pytest.fixture
def phy(cfg_dict: dict[str, Any]) -> PhyCfg:
    cfg_dict["phy"].update(conflict_rule="sinr_threshold", target_sinr_db=10.0)
    return config_from_dict(cfg_dict).phy  # 80 MHz, 20 dBm, NF 7 dB


def test_far_apart_aps_have_no_edges(phy: PhyCfg) -> None:
    # Each station hears its own AP at -60 dB and the other AP at -130 dB.
    topo = _topo([[-60, -60, -130, -130], [-130, -130, -60, -60]])
    assert conflict_graph(topo, phy).number_of_edges() == 0


def test_co_located_aps_conflict_everywhere(phy: PhyCfg) -> None:
    # Own and other AP almost equally strong: SINR ~ 0 dB < 10 dB for every cross pair.
    topo = _topo([[-60, -60, -60.5, -60.5], [-60.5, -60.5, -60, -60]])
    g = conflict_graph(topo, phy)
    assert sorted(g.edges) == [(0, 2), (0, 3), (1, 2), (1, 3)]


def test_no_edges_inside_one_ap(phy: PhyCfg) -> None:
    topo = _topo([[-60, -61, -62, -90], [-90, -91, -92, -60]])
    g = conflict_graph(topo, phy)
    assert not g.has_edge(0, 1) and not g.has_edge(0, 2) and not g.has_edge(1, 2)


def test_edge_if_only_one_side_suffers(phy: PhyCfg) -> None:
    # Station 0 (AP 0) is hit hard by AP 1; station 1 (AP 1) barely hears AP 0. One side suffices.
    topo = _topo([[-60, -120], [-62, -60]])
    s = pairwise_sinr_db(topo, phy)
    assert s[0, 1] < 10.0 < s[1, 0]
    assert conflict_graph(topo, phy).has_edge(0, 1)


def test_pairwise_sinr_hand_calc(phy: PhyCfg) -> None:
    topo = _topo([[-60, -80], [-75, -55]])
    noise_mw = 10 ** (channel_noise_dbm(phy) / 10)  # -174 + 79.03 + 7 = -87.97 dBm
    rx0_own, rx0_other = 10 ** (-40 / 10), 10 ** (-55 / 10)  # 20 dBm + gain
    expected = 10 * math.log10(rx0_own / (noise_mw + rx0_other))
    s = pairwise_sinr_db(topo, phy)
    assert s[0, 1] == pytest.approx(expected)
    assert s[0, 0] == pytest.approx(10 * math.log10(rx0_own / noise_mw))  # SNR in own column


def test_real_topology_graph_properties(cfg_dict: dict[str, Any]) -> None:
    cfg_dict["topology"].update(n_aps=4, n_stas=24)
    cfg = config_from_dict(cfg_dict)
    topo = build_topology(cfg, 0)
    g = conflict_graph(topo, cfg.phy)
    assert set(g.nodes) == set(range(24))
    assert all(topo.assoc[i] != topo.assoc[j] for i, j in g.edges)


# ---- rate_gain rule -------------------------------------------------------------------------
# Real thresholds (Table 36-67, NF 7 dB) so the bit counts below follow the 802.11be MCS table.
THR = [11.99, 14.99, 16.99, 19.99, 23.99, 27.99, 28.99, 29.99, 34.99, 36.99, 39.99, 41.99, 44.99,
       47.99]  # fmt: skip


@pytest.fixture
def phy_rate(cfg_dict: dict[str, Any]) -> PhyCfg:
    cfg_dict["phy"].update(conflict_rule="rate_gain", mcs_min_sinr_db=THR)
    return config_from_dict(cfg_dict).phy  # noise over 80 MHz: -87.97 dBm


def test_rate_gain_far_apart_no_edges(phy_rate: PhyCfg) -> None:
    topo = _topo([[-60, -60, -130, -130], [-130, -130, -60, -60]])
    assert conflict_graph(topo, phy_rate).number_of_edges() == 0


def test_rate_gain_co_located_all_edges(phy_rate: PhyCfg) -> None:
    topo = _topo([[-60, -60, -60.5, -60.5], [-60.5, -60.5, -60, -60]])
    assert conflict_graph(topo, phy_rate).number_of_edges() == 4


def test_rate_gain_hand_example(phy_rate: PhyCfg) -> None:
    # SNR = 20 dBm - 60 dB + 87.97 dB = 47.97 dB -> MCS 12 alone (9 bits/tone).
    # 30 dB isolation: SINR ~ 30 dB -> MCS 7 (5 bits) each; 5 + 5 = 10 >= 9 -> may share.
    ok = _topo([[-60, -90], [-90, -60]])
    assert not conflict_graph(ok, phy_rate).has_edge(0, 1)
    # 25 dB isolation: SINR ~ 25 dB -> MCS 4 (3 bits) each; 3 + 3 = 6 < 9 -> conflict.
    bad = _topo([[-60, -85], [-85, -60]])
    assert conflict_graph(bad, phy_rate).has_edge(0, 1)


def test_rate_gain_stricter_than_mcs0_gamma(cfg_dict: dict[str, Any]) -> None:
    cfg_dict["topology"].update(n_aps=4, n_stas=24)
    cfg_dict["phy"].update(mcs_min_sinr_db=THR, conflict_rule="rate_gain")
    rate = config_from_dict(cfg_dict)
    cfg_dict["phy"].update(conflict_rule="sinr_threshold", target_sinr_db=THR[0])
    gamma = config_from_dict(cfg_dict)
    for index in range(10):
        topo = build_topology(rate, index)
        e_rate = set(conflict_graph(topo, rate.phy).edges)
        e_gamma = set(conflict_graph(topo, gamma.phy).edges)
        assert e_gamma <= e_rate  # sharing that loses MCS 0 never increases carried bits


def test_rate_gain_requires_both_to_decode(phy_rate: PhyCfg) -> None:
    # Station 0 is weak and loses MCS 0 under AP 1; station 1 (strong) is unaffected by AP 0.
    # Carried bits would not drop (station 1 alone carries the max), but station 0 gets nothing.
    topo = _topo([[-95, -140], [-100, -60]])
    s = pairwise_sinr_db(topo, phy_rate)
    assert s[0, 1] < THR[0] <= s[0, 0]
    assert conflict_graph(topo, phy_rate).has_edge(0, 1)
