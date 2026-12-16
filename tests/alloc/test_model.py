"""Tests for Allocation, validate(), objective() and realized rates (PLAN task 3.1)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from mrucora.alloc.model import (
    Allocation,
    AllocationError,
    Problem,
    objective,
    realized_rates_bps,
    validate,
    violations,
)
from mrucora.phy.patterns import PatternSet

Toy = Callable[..., Problem]


def pid(ks: PatternSet, kind: str, label: str, index: int) -> int:
    return next(p.id for p in ks if (p.kind, p.label, p.index) == (kind, label, index))


def test_empty_and_valid_allocations(toy: Toy) -> None:
    prob = toy([0, 0, 1], [1.0, 2.0, 3.0])
    ks = prob.patterns
    validate(prob, Allocation(()))
    validate(prob, Allocation.from_dict({0: pid(ks, "RU", "484", 1), 1: pid(ks, "RU", "484", 2)}))


def test_invalid_pattern_or_station(toy: Toy) -> None:
    prob = toy([0, 1], [1.0, 1.0])
    for pairs in (((0, 10_000),), ((5, 0),), ((0, -1),)):
        with pytest.raises(AllocationError, match="invalid"):
            validate(prob, Allocation(pairs))


def test_c1_one_pattern_per_station(toy: Toy) -> None:
    prob = toy([0, 1], [1.0, 1.0])
    ks = prob.patterns
    alloc = Allocation(((0, pid(ks, "RU", "242", 1)), (0, pid(ks, "RU", "242", 2))))
    with pytest.raises(AllocationError, match="C1"):
        validate(prob, alloc)


def test_c2_no_unit_twice_inside_an_ap(toy: Toy) -> None:
    prob = toy([0, 0], [1.0, 1.0])
    ks = prob.patterns
    alloc = Allocation.from_dict({0: pid(ks, "RU", "484", 1), 1: pid(ks, "RU", "242", 2)})
    with pytest.raises(AllocationError, match="C2"):
        validate(prob, alloc)


def test_c3_conflicting_stations_never_share(toy: Toy) -> None:
    ks_alloc = {0: ("RU", "996", 1), 1: ("RU", "242", 4)}
    free = toy([0, 1], [1.0, 1.0])
    alloc = Allocation.from_dict({n: pid(free.patterns, *v) for n, v in ks_alloc.items()})
    validate(free, alloc)  # different APs, no edge: reuse allowed
    edged = toy([0, 1], [1.0, 1.0], edges=((0, 1),))
    with pytest.raises(AllocationError, match="C3"):
        validate(edged, alloc)


def test_c4_qos_minimum(toy: Toy) -> None:
    prob = toy([0, 0], [1.0, 1.0], qos_min_bps=[100.0, 100.0])
    ks = prob.patterns
    ok = Allocation.from_dict({0: pid(ks, "RU", "242", 1), 1: pid(ks, "RU", "242", 2)})
    validate(prob, ok)  # 234 b/s each
    short = Allocation.from_dict({0: pid(ks, "RU", "996", 1)})  # station 1 unserved
    assert [v for v in violations(prob, short) if v.startswith("C4")]
    with pytest.raises(AllocationError, match="C4"):
        validate(prob, short)


def test_objective_hand_calc_two_aps_three_stations(toy: Toy) -> None:
    # Stations 0, 1 on AP 0 and station 2 on AP 1; 1, 2, 3 b/s per data tone; no conflicts.
    prob = toy([0, 0, 1], [1.0, 2.0, 3.0])
    ks = prob.patterns
    alloc = Allocation.from_dict(
        {0: pid(ks, "RU", "484", 1), 1: pid(ks, "RU", "484", 2), 2: pid(ks, "RU", "996", 1)}
    )
    validate(prob, alloc)  # station 2 reuses the whole band
    assert objective(prob, alloc, "sum") == pytest.approx(468 * 1 + 468 * 2 + 980 * 3)  # 4344
    assert objective(prob, alloc, "maxmin") == pytest.approx(468.0)
    assert objective(prob, Allocation.from_dict({0: 0}), "maxmin") == 0.0  # others unserved


def test_objective_backlog_cap(toy: Toy) -> None:
    # r~ = min(r, Q/T): station 2 has 1 bit queued over a 1 ms TXOP -> at most 1000 b/s.
    prob = toy([0, 0, 1], [1.0, 2.0, 3.0], backlog_bits=[np.inf, np.inf, 1.0], txop_s=1e-3)
    ks = prob.patterns
    alloc = Allocation.from_dict(
        {0: pid(ks, "RU", "484", 1), 1: pid(ks, "RU", "484", 2), 2: pid(ks, "RU", "996", 1)}
    )
    assert objective(prob, alloc, "sum") == pytest.approx(468 + 936 + 1000)


def test_realized_rates(toy: Toy) -> None:
    # Gains: own AP -60 dB, other AP -120 dB -> SNR 47.97 dB (MCS 12), SINR with reuse ~ 47.97 dB.
    prob = toy([0, 1], [1.0, 1.0])
    ks = prob.patterns
    full = pid(ks, "RU", "996", 1)
    alone = realized_rates_bps(prob, Allocation.from_dict({0: full}))
    assert alone[0] > 0 and alone[1] == 0
    both = realized_rates_bps(prob, Allocation.from_dict({0: full, 1: full}))
    assert both[0] <= alone[0]
    # Make AP 1 loud at station 0: sharing now costs station 0 most of its rate.
    loud = toy([0, 1], [1.0, 1.0])
    gain = loud.topology.gain_db.copy()
    gain[1, 0] = -62.0
    object.__setattr__(loud.topology, "gain_db", gain)
    shared = realized_rates_bps(loud, Allocation.from_dict({0: full, 1: full}))
    split = realized_rates_bps(
        loud, Allocation.from_dict({0: pid(ks, "RU", "484", 1), 1: pid(ks, "RU", "484", 2)})
    )
    assert shared[0] < split[0]
