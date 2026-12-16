"""Tests for mrucora.phy.channel (PLAN task 2.2)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from mrucora.config import config_from_dict
from mrucora.phy.channel import gain_db_matrix, pathloss_db, sinr_db, walls_between

FC = 6.0
FREQ_TERM = 20 * math.log10(6.0 / 2.4)  # 7.9588 dB


def test_pathloss_at_5m_breakpoint_hand_calc() -> None:  # formula check, d_BP = 5 m
    # 40.05 + 20 log10(6/2.4) + 20 log10(5) = 40.05 + 7.9588 + 13.9794 = 61.988 dB
    assert float(pathloss_db(5.0, FC, 5.0)) == pytest.approx(61.988, abs=1e-3)


def test_pathloss_at_enterprise_breakpoint_hand_calc() -> None:
    # 40.05 + 7.9588 + 20 log10(10) = 68.009 dB
    assert float(pathloss_db(10.0, FC, 10.0)) == pytest.approx(68.009, abs=1e-3)


def test_pathloss_beyond_breakpoint() -> None:
    # 20 m with d_BP = 5 m: 61.988 + 35 log10(20/5) = 61.988 + 21.072 = 83.060 dB
    assert float(pathloss_db(20.0, FC, 5.0)) == pytest.approx(83.060, abs=1e-3)
    assert float(pathloss_db(20.0, FC, 5.0)) == pytest.approx(
        40.05 + FREQ_TERM + 20 * math.log10(5) + 35 * math.log10(4)
    )


def test_pathloss_minimum_distance_and_walls() -> None:
    assert float(pathloss_db(0.3, FC, 5.0)) == float(pathloss_db(1.0, FC, 5.0))
    assert float(pathloss_db(8.0, FC, 5.0, walls=2, wall_loss_db=5.0)) == pytest.approx(
        float(pathloss_db(8.0, FC, 5.0)) + 10.0
    )


def test_pathloss_increases_with_distance() -> None:
    d = np.linspace(1, 60, 200)
    assert np.all(np.diff(pathloss_db(d, FC, 5.0)) > 0)


def test_walls_between() -> None:
    a = np.array([[5.0, 5.0]])
    b = np.array([[7.0, 9.0], [15.0, 5.0], [15.0, 15.0], [35.0, 5.0]])
    assert walls_between(a, b, 10.0).tolist() == [[0, 1, 2, 3]]
    assert walls_between(a, b, 20.0).tolist() == [[0, 0, 0, 1]]


def test_sinr_drops_when_interferer_added() -> None:
    rx = np.array([-50.0, -60.0, -70.0])
    noise = -90.0
    snr = sinr_db(rx, 0, [], noise)
    assert snr == pytest.approx(40.0, abs=1e-3)
    one = sinr_db(rx, 0, [1], noise)
    two = sinr_db(rx, 0, [1, 2], noise)
    assert snr > one > two
    assert one == pytest.approx(10 * math.log10(1e-5 / (1e-9 + 1e-6)), abs=1e-9)
    assert sinr_db(rx, 0, [0], noise) == snr  # the serving AP is never its own interferer


def test_gain_matrix_shadowing(cfg_dict: dict[str, Any]) -> None:
    cfg = config_from_dict(cfg_dict)
    ap = np.array([[5.0, 5.0, 3.0], [15.0, 5.0, 3.0]])
    sta = np.tile([[9.0, 6.0, 1.0]], (4000, 1))
    g = gain_db_matrix(ap, sta, cfg.phy, cfg.topology, np.random.default_rng(1))
    d0 = math.dist(ap[0], sta[0])
    expected = -float(pathloss_db(d0, cfg.phy.carrier_freq_ghz, 10.0))
    assert g.shape == (2, 4000)
    assert g[0].mean() == pytest.approx(expected, abs=0.3)
    assert g[0].std() == pytest.approx(5.0, abs=0.2)

    cfg_dict["topology"]["shadowing_sigma_db"] = 0.0
    flat = config_from_dict(cfg_dict)
    g0 = gain_db_matrix(ap, sta[:1], flat.phy, flat.topology, np.random.default_rng(1))
    assert g0[0, 0] == pytest.approx(expected)
