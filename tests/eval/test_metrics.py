"""Tests for eval/metrics.py (PLAN 6.1), checked by hand on a toy allocation."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

from mrucora.alloc.model import Allocation, Problem
from mrucora.eval.metrics import compute_metrics, jain_index, overhead_factor

Toy = Callable[..., Problem]


def _alloc(prob: Problem) -> Allocation:
    pid = {p.name: p.id for p in prob.patterns}
    return Allocation.from_dict({0: pid["RU484#1"], 1: pid["RU484#2"], 2: pid["RU996#1"]})


def test_toy_allocation_by_hand(toy: Toy) -> None:
    # Stations 0, 1 on AP 0 (RU484#1, RU484#2), station 2 on AP 1 reusing RU996 (no conflict).
    # Own AP at -60 dB, other AP at -120 dB, 20 dBm: received -40 dBm, interference -100 dBm,
    # noise -174 + 10 log10(80e6) + 7 = -88 dBm -> SINR 47.73 dB -> MCS 12 (4096-QAM 3/4,
    # 9 info bits per tone per 13.6 us) for all three stations.
    prob = toy([0, 0, 1], [1000.0, 2000.0, 3000.0], txop_s=1e-3)
    per_tone = 9 / 13.6e-6 / 1e6  # Mb/s per data tone
    a, b = 468 * per_tone, 980 * per_tone
    m = compute_metrics(prob, _alloc(prob), coordinated=False, overhead_ms=0.1)
    assert m.min_mbps == pytest.approx(a)
    assert m.total_mbps == pytest.approx(2 * a + b)
    assert m.mean_mbps == pytest.approx((2 * a + b) / 3)
    assert m.jain == pytest.approx((2 * a + b) ** 2 / (3 * (2 * a * a + b * b)))
    assert m.spectrum_util == pytest.approx((468 + 468 + 980) / 980)  # reuse counted per AP
    assert m.occupancy == 1.0
    assert m.n_served == 3
    assert m.plan_min_mbps == pytest.approx(468 * 1000 / 1e6)  # toy planning rates
    assert m.plan_total_mbps == pytest.approx((468 * 1000 + 468 * 2000 + 980 * 3000) / 1e6)


def test_overhead_scales_coordinated_schemes_only(toy: Toy) -> None:
    prob = toy([0, 0, 1], [1000.0, 2000.0, 3000.0], txop_s=1e-3)
    free = compute_metrics(prob, _alloc(prob), coordinated=False, overhead_ms=0.1)
    coord = compute_metrics(prob, _alloc(prob), coordinated=True, overhead_ms=0.1)
    assert coord.total_mbps == pytest.approx(0.9 * free.total_mbps)
    assert coord.jain == pytest.approx(free.jain)
    assert coord.plan_total_mbps == free.plan_total_mbps  # planning metrics: no overhead
    assert overhead_factor(5.484e-3, 0.5, True) == pytest.approx((5.484 - 0.5) / 5.484)
    assert overhead_factor(5.484e-3, 0.5, False) == 1.0


def test_unserved_stations_count_as_zero(toy: Toy) -> None:
    prob = toy([0, 0, 1], [1000.0, 2000.0, 3000.0], txop_s=1e-3)
    pid = {p.name: p.id for p in prob.patterns}
    m = compute_metrics(prob, Allocation.from_dict({0: pid["RU242#1"]}), False, 0.0)
    assert m.min_mbps == 0.0 and m.n_served == 1
    assert m.mean_mbps == pytest.approx(m.total_mbps / 3)
    assert m.jain == pytest.approx(1 / 3)  # one of three stations gets everything
    assert m.occupancy == pytest.approx(9 / 36)


def test_jain_edge_cases() -> None:
    assert jain_index(np.array([5.0, 5.0, 5.0])) == pytest.approx(1.0)
    assert math.isnan(jain_index(np.zeros(3)))
