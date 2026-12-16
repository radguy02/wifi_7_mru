"""Tests for MRU-CoRA (PLAN tasks 4.1-4.5)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import networkx as nx
import numpy as np
import pytest

from mrucora.alloc.heuristic.common import demand_tones, servable
from mrucora.alloc.heuristic.mrucora import solve_mrucora
from mrucora.alloc.heuristic.phase1_coloring import colour_classes, dsatur
from mrucora.alloc.heuristic.phase2_split_dp import phase2, split_band
from mrucora.alloc.heuristic.phase3_merge import merge_leftovers
from mrucora.alloc.ilp import solve_ilp
from mrucora.alloc.model import (
    Allocation,
    Problem,
    objective,
    station_rates_bps,
    validate,
)
from mrucora.config import AllocCfg

Toy = Callable[..., Problem]
CFG = AllocCfg(objective="maxmin", ilp_time_limit_s=60.0)
C = 1000.0


def random_toy(toy: Toy, seed: int, n_max: int = 6, bw: int = 80) -> Problem:
    """Random small instance: 2-3 APs, 2..n_max stations, random rates and conflict edges."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, n_max + 1))
    m = int(rng.integers(2, 4))
    assoc = rng.integers(0, m, size=n).tolist()
    assoc[0], assoc[1] = 0, 1  # at least two APs
    per_tone = (rng.integers(1, 11, size=n) * C).tolist()
    edges = tuple(
        (i, j) for i in range(n) for j in range(i + 1, n)
        if assoc[i] != assoc[j] and rng.random() < 0.6
    )  # fmt: skip
    return toy(assoc, per_tone, edges=edges, bw_mhz=bw)


# ---------------------------------------------------------------- 4.1 Phase 1


def test_dsatur_no_edge_inside_a_class() -> None:
    g = nx.gnp_random_graph(30, 0.3, seed=1)
    classes = colour_classes(g, g.nodes, dict.fromkeys(g.nodes, 1.0))
    for cls in classes:
        assert not any(g.has_edge(i, j) for i in cls for j in cls)
    assert sorted(n for c in classes for n in c) == list(range(30))


def test_reuse_groups_hold_one_station_per_ap() -> None:
    g = nx.gnp_random_graph(20, 0.3, seed=2)
    assoc = [n % 4 for n in range(20)]
    for cls in colour_classes(g, g.nodes, dict.fromkeys(g.nodes, 1.0), assoc):
        assert not any(g.has_edge(i, j) for i in cls for j in cls)
        assert len({assoc[n] for n in cls}) == len(cls)


def test_dsatur_ties_go_to_higher_demand() -> None:
    g = nx.Graph([(0, 1)])  # same saturation and degree: demand decides who is coloured first
    assert dsatur(g, [0, 1], {0: 1.0, 1: 5.0}) == {1: 0, 0: 1}
    assert dsatur(g, [0, 1], {0: 5.0, 1: 1.0}) == {0: 0, 1: 1}


# ---------------------------------------------------------------- 4.2 Phase 2a


def test_proportional_blocks_disjoint_contiguous_and_cover_band() -> None:
    blocks = split_band(36, [3.0, 1.0, 1.0, 0.5], [2, 1, 1, 3])
    assert sum(len(b) for b in blocks) == 36
    assert all(b.isdisjoint(o) for i, b in enumerate(blocks) for o in blocks[i + 1 :])
    for b in blocks:
        assert sorted(b) == list(range(min(b), max(b) + 1))
    assert [len(b) for b in blocks][3] >= 3  # minimum respected
    assert len(blocks[0]) > len(blocks[1])  # proportional to need


@pytest.mark.parametrize("seed", range(10))
def test_packed_blocks_are_disjoint_unions_of_patterns(toy: Toy, seed: int) -> None:
    prob = random_toy(toy, seed, n_max=8)
    st = servable(prob)
    d = demand_tones(prob, "maxmin")
    classes = colour_classes(prob.conflict, st, {n: float(d[n]) for n in st},
                             prob.topology.assoc.tolist())  # fmt: skip
    assign, blocks = phase2(prob, classes, d, "maxmin")
    assert all(b.isdisjoint(o) for i, b in enumerate(blocks) for o in blocks[i + 1 :])
    assert all(u < prob.patterns.n_units for b in blocks for u in b)
    for cls, block in zip(classes, blocks, strict=True):
        assert all(prob.patterns[assign[n]].units <= block for n in cls if n in assign)
    validate(prob, Allocation.from_dict(assign))


# ---------------------------------------------------------------- 4.3 Phase 2b


def _ru_only(prob: Problem) -> Problem:
    """Same instance with every MRU removed from the rate table (ILP over single RUs)."""
    rate = prob.rate_bps.copy()
    for p in prob.patterns:
        if p.kind == "MRU":
            rate[:, p.id] = 0.0
    return dataclasses.replace(prob, rate_bps=rate, rate_reuse_bps=rate.copy())


@pytest.mark.parametrize("seed", range(12))
def test_single_ap_single_ru_cut_is_optimal(toy: Toy, seed: int) -> None:
    # One AP, N <= 5, single RUs only: Phase 2 alone must match the exact optimum.
    rng = np.random.default_rng(100 + seed)
    n = int(rng.integers(1, 6))
    prob = toy([0] * n, (rng.integers(1, 11, size=n) * C).tolist())
    h = solve_mrucora(prob, "maxmin", phase3=False, mru=False)
    validate(prob, h.allocation)
    assert all(prob.patterns[k].kind == "RU" for _, k in h.allocation.pairs)
    best = solve_ilp(_ru_only(prob), CFG, "maxmin").objective_bps
    assert objective(prob, h.allocation, "maxmin") == pytest.approx(best)


# ---------------------------------------------------------------- 4.4 Phase 3


def test_phase3_forms_484_plus_242(toy: Toy) -> None:
    # Station 0 (AP 0) holds RU484#1; station 1 (AP 1, in conflict) holds RU242#4. The only
    # free spectrum is RU242#3, and 484#1 + 242#3 is MRU484+242#4 (units 0-26).
    prob = toy([0, 1], [C, C], edges=((0, 1),))
    ks = prob.patterns
    pid = {p.name: p.id for p in ks}
    start = {0: pid["RU484#1"], 1: pid["RU242#4"]}
    out, merges = merge_leftovers(prob, start, [0, 1], "sum")
    assert ks[out[0]].name == "MRU484+242#4" and merges == 1
    validate(prob, Allocation.from_dict(out))


@pytest.mark.parametrize("kind", ["sum", "maxmin"])
@pytest.mark.parametrize("seed", range(10))
def test_phase3_never_lowers_any_rate(toy: Toy, seed: int, kind: str) -> None:
    prob = random_toy(toy, seed, n_max=8)
    before = solve_mrucora(prob, kind, phase3=False)  # type: ignore[arg-type]
    after = solve_mrucora(prob, kind)  # type: ignore[arg-type]
    validate(prob, after.allocation)
    r0 = station_rates_bps(prob, before.allocation)
    r1 = station_rates_bps(prob, after.allocation)
    assert np.all(r1 >= r0 - 1e-9)


# ---------------------------------------------------------------- 4.5 wrapper


@pytest.mark.parametrize("seed", range(50))
def test_heuristic_valid_and_never_beats_ilp(toy: Toy, seed: int) -> None:
    prob = random_toy(toy, seed, bw=80 if seed % 2 else 160)
    for kind in ("maxmin", "sum"):
        h = solve_mrucora(prob, kind)  # type: ignore[arg-type]
        validate(prob, h.allocation)
        best = solve_ilp(prob, CFG, kind).objective_bps  # type: ignore[arg-type]
        assert objective(prob, h.allocation, kind) <= best + 1e-6  # type: ignore[arg-type]
    assert len(h.phase_s) == 3 and h.total_s >= 0


def test_ablations_valid(toy: Toy) -> None:
    prob = random_toy(toy, 3, n_max=8)
    for kw in ({"split": "proportional"}, {"mru": False, "phase3": False}):
        h = solve_mrucora(prob, "maxmin", **kw)  # type: ignore[arg-type]
        validate(prob, h.allocation)
    no_mru = solve_mrucora(prob, "maxmin", mru=False, phase3=False)
    assert all(prob.patterns[k].kind == "RU" for _, k in no_mru.allocation.pairs)
