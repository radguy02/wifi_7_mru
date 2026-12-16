"""Tests for the exact ILP (PLAN task 3.2)."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from mrucora.alloc.ilp import solve_ilp
from mrucora.alloc.model import Allocation, Problem, build_problem, objective, validate, violations
from mrucora.config import AllocCfg, load_config

Toy = Callable[..., Problem]
CFG = AllocCfg(objective="sum", ilp_time_limit_s=60.0)
C = 1000.0  # b/s per data tone, so every rate is a whole number of kb/s
CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def test_single_ap_sum_gives_whole_band_to_one_station(toy: Toy) -> None:
    prob = toy([0, 0], [C, C])
    res = solve_ilp(prob, CFG, "sum")
    assert res.status == "OPTIMAL"
    assert res.objective_bps == pytest.approx(980 * C)  # RU996 beats 484+484 (936) and 726+234
    validate(prob, res.allocation)


def test_single_ap_maxmin_splits_in_half(toy: Toy) -> None:
    res = solve_ilp(toy([0, 0], [C, C]), CFG, "maxmin")
    assert res.objective_bps == pytest.approx(468 * C)  # 484 + 484


def test_single_ap_maxmin_uses_an_mru(toy: Toy) -> None:
    # Station 0 is three times faster per tone. Best split: 242 (234*3 = 702) vs 484+242 (702).
    prob = toy([0, 0], [3 * C, C])
    res = solve_ilp(prob, CFG, "maxmin")
    assert res.objective_bps == pytest.approx(702 * C)
    assert prob.patterns[res.allocation.assign[1]].label == "484+242"


def test_two_aps_reuse_or_conflict(toy: Toy) -> None:
    free = solve_ilp(toy([0, 1], [C, C]), CFG, "sum")
    assert free.objective_bps == pytest.approx(2 * 980 * C)  # both reuse the whole band
    edged = toy([0, 1], [C, C], edges=((0, 1),))
    assert solve_ilp(edged, CFG, "sum").objective_bps == pytest.approx(980 * C)
    assert solve_ilp(edged, CFG, "maxmin").objective_bps == pytest.approx(468 * C)


def test_qos_constraint_changes_the_optimum(toy: Toy) -> None:
    # Without C4, the fast station takes everything; with C4 the slow one needs >= 200 kb/s.
    fast_slow = [3 * C, C]
    assert solve_ilp(toy([0, 0], fast_slow), CFG, "sum").allocation.assign.keys() == {0}
    prob = toy([0, 0], fast_slow, qos_min_bps=[0.0, 200 * C])
    res = solve_ilp(prob, CFG, "sum")
    validate(prob, res.allocation)
    assert res.objective_bps == pytest.approx(3 * C * 702 + C * 234)  # 484+242 & 242


def test_infeasible_qos_reported(toy: Toy) -> None:
    prob = toy([0, 0], [C, C], qos_min_bps=[600 * C, 600 * C])  # 2 x 600 > 980 tones in one AP
    assert solve_ilp(prob, CFG, "sum").status == "INFEASIBLE"


def _brute_force(prob: Problem, kind: str) -> float:
    best = 0.0
    choices = [None, *range(prob.n_patterns)]
    for combo in itertools.product(choices, repeat=prob.n_stas):
        alloc = Allocation.from_dict({n: k for n, k in enumerate(combo) if k is not None})
        if not violations(prob, alloc):
            best = max(best, objective(prob, alloc, kind))  # type: ignore[arg-type]
    return best


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("kind", ["sum", "maxmin"])
def test_matches_brute_force_on_random_two_station_instances(
    toy: Toy, seed: int, kind: str
) -> None:
    rng = np.random.default_rng(seed)
    assoc = rng.integers(0, 2, size=2).tolist()
    per_tone = (rng.integers(1, 10, size=2) * C).tolist()
    edges = ((0, 1),) if rng.random() < 0.5 else ()
    prob = toy(assoc, per_tone, edges=edges)
    res = solve_ilp(prob, CFG, kind)  # type: ignore[arg-type]
    validate(prob, res.allocation)
    assert res.objective_bps == pytest.approx(_brute_force(prob, kind))


@pytest.mark.parametrize("scenario", ["residential", "enterprise"])
@pytest.mark.parametrize("kind", ["sum", "maxmin"])
def test_real_instances_valid_and_optimal(scenario: str, kind: str) -> None:
    cfg = load_config(CONFIGS / f"base_{scenario}.yaml")
    for index in range(3):
        prob = build_problem(cfg, index)
        res = solve_ilp(prob, CFG, kind)  # type: ignore[arg-type]
        assert res.status == "OPTIMAL", res
        validate(prob, res.allocation)
        assert res.objective_bps <= res.bound_bps + 1e3 * prob.n_stas  # kb/s rounding
