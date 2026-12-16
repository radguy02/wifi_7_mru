"""Tests for the baselines (PLAN 5.1-5.4)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from mrucora.alloc.baselines import equal_split, greedy, no_mru, per_ap_mru
from mrucora.alloc.baselines.blocks import equal_ap_blocks
from mrucora.alloc.model import Problem, build_problem, objective, validate
from mrucora.config import AllocCfg, load_config

Toy = Callable[..., Problem]
CFG = AllocCfg(objective="maxmin")
C = 1000.0
SCHEMES = [no_mru, per_ap_mru, equal_split, greedy]
CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def random_toy(toy: Toy, seed: int) -> Problem:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 13))
    m = int(rng.integers(2, 5))
    assoc = rng.integers(0, m, size=n).tolist()
    assoc[0], assoc[1] = 0, 1
    per_tone = (rng.integers(1, 11, size=n) * C).tolist()
    edges = tuple(
        (i, j) for i in range(n) for j in range(i + 1, n)
        if assoc[i] != assoc[j] and rng.random() < 0.6
    )  # fmt: skip
    return toy(assoc, per_tone, edges=edges, bw_mhz=80 if seed % 2 else 160)


@pytest.mark.parametrize("seed", range(50))
@pytest.mark.parametrize("scheme", SCHEMES, ids=lambda s: s.NAME)
def test_valid_on_random_instances(toy: Toy, scheme: object, seed: int) -> None:
    prob = random_toy(toy, seed)
    validate(prob, scheme.allocate(prob, CFG))  # type: ignore[attr-defined]


@pytest.mark.parametrize("scheme", SCHEMES, ids=lambda s: s.NAME)
def test_valid_on_base_instances(scheme: object) -> None:
    for scenario in ("residential", "enterprise"):
        cfg = load_config(CONFIGS / f"base_{scenario}.yaml")
        for i in range(3):
            prob = build_problem(cfg, i)
            validate(prob, scheme.allocate(prob, cfg.alloc))  # type: ignore[attr-defined]


def test_equal_ap_blocks(toy: Toy) -> None:
    prob = toy([0, 1, 2, 3], [C] * 4)  # 80 MHz, M = 4: one 20 MHz channel (9 units) each
    blocks = equal_ap_blocks(prob)
    assert [sorted(b) for b in blocks] == [list(range(9 * m, 9 * m + 9)) for m in range(4)]
    prob3 = toy([0, 1, 2], [C] * 3)
    assert [len(b) for b in equal_ap_blocks(prob3)] == [12, 12, 12]


def _shares_units(prob: Problem, assign: dict[int, int]) -> bool:
    units = [prob.patterns[k].units for k in assign.values()]
    return any(not a.isdisjoint(b) for i, a in enumerate(units) for b in units[i + 1 :])


def test_equal_split_same_ru_size_per_ap(toy: Toy) -> None:
    # AP 0: 4 stations in 9 units -> four RU52; AP 1: 1 station -> RU242; no reuse, no MRU.
    prob = toy([0, 0, 0, 0, 1, 2, 3], [C, 2 * C, 3 * C, 4 * C, C, C, C])
    assign = equal_split.allocate(prob, CFG).assign
    labels = {n: prob.patterns[k].label for n, k in assign.items()}
    assert [labels[n] for n in range(4)] == ["52"] * 4 and labels[4] == "242"
    assert not _shares_units(prob, assign)


def test_equal_split_more_stations_than_units(toy: Toy) -> None:
    prob = toy([0] * 10 + [1, 2, 3], [C] * 13)  # 10 stations, 9 RU26 slots in AP 0's channel
    assign = equal_split.allocate(prob, CFG).assign
    assert sum(1 for n in assign if n < 10) == 9
    assert all(prob.patterns[assign[n]].label == "26" for n in range(9))


@pytest.mark.parametrize("seed", range(20))
def test_per_ap_mru_stays_in_own_block_without_reuse(toy: Toy, seed: int) -> None:
    prob = random_toy(toy, seed)
    assign = per_ap_mru.allocate(prob, CFG).assign
    blocks = equal_ap_blocks(prob)
    for n, k in assign.items():
        assert prob.patterns[k].units <= blocks[prob.topology.assoc[n]]
    assert not _shares_units(prob, assign)


def test_per_ap_mru_uses_mrus(toy: Toy) -> None:
    # Five equal stations in one 20 MHz channel: 4 x RU52 + center 26 -> max-min needs 52+26.
    prob = toy([0] * 3 + [1, 2, 3], [C] * 6)
    labels = {prob.patterns[k].label for k in per_ap_mru.allocate(prob, CFG).assign.values()}
    assert any("+" in lab for lab in labels)


@pytest.mark.parametrize("seed", range(20))
def test_no_mru_uses_single_rus_only(toy: Toy, seed: int) -> None:
    prob = random_toy(toy, seed)
    assert all(prob.patterns[k].kind == "RU" for _, k in no_mru.allocate(prob, CFG).pairs)


def _greedy_start(prob: Problem) -> float:
    """Min rate of greedy's equal-sized start (no rounds)."""
    old = greedy.ROUNDS
    try:
        greedy.ROUNDS = 0
        return objective(prob, greedy.allocate(prob, CFG), "maxmin")
    finally:
        greedy.ROUNDS = old


@pytest.mark.parametrize("seed", range(30))
def test_greedy_never_lowers_the_minimum(toy: Toy, seed: int) -> None:
    prob = random_toy(toy, seed)
    assert objective(prob, greedy.allocate(prob, CFG), "maxmin") >= _greedy_start(prob) - 1e-9


def test_greedy_equal_sized_start(toy: Toy) -> None:
    # 16 stations at 80 MHz: the band holds exactly 16 RU52s, so everyone starts on an RU52.
    prob = toy([n % 4 for n in range(16)], [C] * 16)
    old = greedy.ROUNDS
    try:
        greedy.ROUNDS = 0
        assign = greedy.allocate(prob, CFG).assign
    finally:
        greedy.ROUNDS = old
    assert len(assign) == 16 and {prob.patterns[k].label for k in assign.values()} == {"52"}


def test_greedy_moves_spectrum_to_the_slow_station(toy: Toy) -> None:
    # 16 stations start on RU52; station 15 is 4x slower. A round moves the fastest station down
    # to RU26 and station 15 up to a 52+26 MRU (72 tones), raising the minimum from 48C to 72C.
    prob = toy([n % 4 for n in range(16)], [4 * C] * 15 + [C])
    gr = greedy.allocate(prob, CFG)
    validate(prob, gr)
    assert _greedy_start(prob) == pytest.approx(48 * C)
    assert objective(prob, gr, "maxmin") > 48 * C
    assert prob.patterns[gr.assign[15]].data_tones >= 72
