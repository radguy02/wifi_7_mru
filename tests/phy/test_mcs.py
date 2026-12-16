"""Tests for mrucora.phy.mcs (PLAN task 1.4)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from mrucora.phy.mcs import (
    MCS_TABLE,
    RX_SENSITIVITY_DBM,
    SYMBOL_US,
    best_mcs,
    best_mcs_array,
    noise_power_dbm,
    rate_bps,
    rate_from_sinr_bps,
    sinr_thresholds_from_sensitivity,
)

# Placeholder thresholds (0, 2, 4, ... 26 dB) to test the lookup logic only; not cited values.
THR = [2.0 * i for i in range(14)]

RU242_DATA_TONES = 234  # CLAUDE.md §5.2
RU2X996_DATA_TONES = 1960


def test_table_shape() -> None:
    assert [e.index for e in MCS_TABLE] == list(range(14))
    assert MCS_TABLE[0].bits_per_symbol == 1
    assert MCS_TABLE[13].bits_per_symbol == 12


def test_symbol_time() -> None:
    assert math.isclose(SYMBOL_US, 13.6)


def test_rate_ru242_mcs11_one_stream_hand_computed() -> None:
    # 234 tones * 10 bits * 5/6 / 13.6 us = 1950 bits / 13.6 us = 143.382... Mb/s
    assert rate_bps(RU242_DATA_TONES, 11, 1) == pytest.approx(1950 / 13.6e-6)
    assert rate_bps(RU242_DATA_TONES, 11, 1) / 1e6 == pytest.approx(143.38, abs=0.01)


def test_rate_320mhz_mcs13_and_nss_scaling() -> None:
    # 1960 * 12 * 5/6 / 13.6 us = 1441.18 Mb/s per stream
    one = rate_bps(RU2X996_DATA_TONES, 13, 1)
    assert one / 1e6 == pytest.approx(1441.18, abs=0.01)
    assert rate_bps(RU2X996_DATA_TONES, 13, 2) == pytest.approx(2 * one)


@pytest.mark.parametrize(
    ("sinr", "expected"),
    [(-0.1, None), (0.0, 0), (1.9, 0), (2.0, 1), (25.9, 12), (26.0, 13), (60.0, 13)],
)
def test_best_mcs(sinr: float, expected: int | None) -> None:
    assert best_mcs(sinr, THR) == expected


def test_best_mcs_array_matches_scalar() -> None:
    sinrs = np.linspace(-5, 40, 91)
    arr = best_mcs_array(sinrs, THR)
    scalar = [best_mcs(float(s), THR) for s in sinrs]
    assert [None if a < 0 else int(a) for a in arr] == scalar


def test_below_mcs0_gives_zero_rate() -> None:
    assert rate_from_sinr_bps(RU242_DATA_TONES, -3.0, THR, 1) == 0.0
    assert rate_from_sinr_bps(RU242_DATA_TONES, 22.0, THR, 1) == rate_bps(RU242_DATA_TONES, 11, 1)


def test_bad_inputs() -> None:
    with pytest.raises(ValueError):
        best_mcs(10.0, THR[:-1])
    with pytest.raises(ValueError):
        rate_bps(0, 3, 1)
    with pytest.raises(ValueError):
        rate_bps(234, 3, 0)
    for bad_mcs in (-1, 14):  # -1 is best_mcs_array's "no MCS" marker; must not index MCS 13
        with pytest.raises(ValueError):
            rate_bps(234, bad_mcs, 1)


def test_noise_floor() -> None:
    # -174 + 10 log10(20e6) + 7 = -93.99 dBm
    assert noise_power_dbm(20e6, 7.0) == pytest.approx(-93.99, abs=0.005)


def test_thresholds_from_table_36_67() -> None:
    thr = sinr_thresholds_from_sensitivity(7.0)
    assert len(thr) == 14
    assert thr[0] == pytest.approx(11.99, abs=0.01)  # BPSK 1/2: -82 dBm - (-93.99 dBm)
    assert thr[13] == pytest.approx(47.99, abs=0.01)  # 4096-QAM 5/6: -46 dBm
    assert all(a < b for a, b in itertools.pairwise(thr))


@pytest.mark.parametrize("bw", [40, 80, 160, 320])
def test_thresholds_independent_of_bandwidth(bw: int) -> None:
    # Sensitivity rises 3 dB per bandwidth doubling, like the noise power (up to rounding of 3.01).
    base = [s - noise_power_dbm(20e6, 7.0) for s in RX_SENSITIVITY_DBM[20]]
    wide = [s - noise_power_dbm(bw * 1e6, 7.0) for s in RX_SENSITIVITY_DBM[bw]]
    for a, b in zip(base, wide, strict=True):
        assert b == pytest.approx(a, abs=0.1)
