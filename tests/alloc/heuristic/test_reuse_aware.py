"""Tests for reuse-aware planning in MRU-CoRA (RESEARCH_NOTES §14).

Shared tones are planned with the other sharers' interference, so the planned rate is the rate a
station really gets; ``reuse="naive"`` keeps the first version and ``reuse="off"`` forbids sharing.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from mrucora.alloc.heuristic.common import ReuseRates
from mrucora.alloc.heuristic.mrucora import solve_mrucora
from mrucora.alloc.model import (
    Allocation,
    Problem,
    build_problem,
    interferer_aps,
    rate_per_data_tone_bps,
    realized_rates_bps,
    sinr_db_with,
    validate,
)
from mrucora.config import config_from_dict, config_to_dict, load_config

Toy = Callable[..., Problem]
CONFIGS = Path(__file__).resolve().parents[3] / "configs"


def office(spacing_m: float, index: int, n_stas: int = 32) -> Problem:
    """Base office instance with the APs ``spacing_m`` apart (sharing possible above 10 m)."""
    d = config_to_dict(load_config(CONFIGS / "base_enterprise.yaml"))
    d["topology"]["ap_spacing_m"] = spacing_m
    d["topology"]["n_stas"] = n_stas
    d["phy"]["bandwidth_mhz"] = 160
    return build_problem(config_from_dict(d), index)


def shares(problem: Problem, alloc: Allocation) -> bool:
    """True if stations of different APs use a common unit."""
    assoc, assign = problem.topology.assoc, alloc.assign
    return any(interferer_aps(problem, assign, n) for n in assign if assoc[n] >= 0)


@pytest.mark.parametrize("index", range(4))
def test_planned_rate_is_the_realized_rate(index: int) -> None:
    prob = office(20.0, index)
    alloc = solve_mrucora(prob, "maxmin").allocation
    validate(prob, alloc)
    assert shares(prob, alloc)  # the instance really exercises sharing
    rr, assign = ReuseRates(prob), alloc.assign
    planned = np.zeros(prob.n_stas)
    for n, k in assign.items():
        aps = interferer_aps(prob, assign, n)
        tones = prob.patterns[k].data_tones
        planned[n] = rr.rate(n, tones, aps) if aps else prob.effective_rate_bps[n, k]
    assert np.allclose(planned, realized_rates_bps(prob, alloc), rtol=1e-12, atol=0)


@pytest.mark.parametrize("index", range(4))
def test_aware_beats_naive_and_no_reuse_on_real_offices(index: int) -> None:
    prob = office(20.0, index)
    worst = {
        r: realized_rates_bps(prob, solve_mrucora(prob, "maxmin", reuse=r).allocation).min()
        for r in ("aware", "naive", "off")
    }
    assert worst["aware"] > worst["naive"]
    assert worst["aware"] >= worst["off"]


def test_no_reuse_never_shares() -> None:
    prob = office(25.0, 0)
    alloc = solve_mrucora(prob, "maxmin", reuse="off").allocation
    validate(prob, alloc)
    assert not shares(prob, alloc)


def test_harmful_sharing_is_split(toy: Toy) -> None:
    # Two stations of different APs, no conflict edge (sharing allowed), but AP 1 is loud at
    # station 0: sharing one piece would cost station 0 most of its rate.
    probe = toy([0, 1], [1.0, 1.0])
    gain = probe.topology.gain_db.copy()
    gain[1, 0] = -62.0
    object.__setattr__(probe.topology, "gain_db", gain)
    snr = np.array([sinr_db_with(probe, n, ()) for n in (0, 1)])
    per_tone = rate_per_data_tone_bps(snr, probe.phy.mcs_min_sinr_db, probe.phy.nss)
    prob = toy([0, 1], per_tone.tolist())  # planning rates consistent with the gains
    object.__setattr__(prob.topology, "gain_db", gain)
    aware = solve_mrucora(prob, "maxmin").allocation
    naive = solve_mrucora(prob, "maxmin", reuse="naive").allocation
    validate(prob, aware)
    assert not shares(prob, aware)
    assert shares(prob, naive)
    assert realized_rates_bps(prob, aware).min() > realized_rates_bps(prob, naive).min()


def test_without_possible_sharing_all_settings_agree() -> None:
    prob = office(10.0, 0)
    assert prob.conflict.number_of_edges() == sum(
        1 for i in range(prob.n_stas) for j in range(i + 1, prob.n_stas)
        if prob.topology.assoc[i] != prob.topology.assoc[j]
    )  # fmt: skip
    allocs = {
        r: solve_mrucora(prob, "maxmin", reuse=r).allocation for r in ("aware", "naive", "off")
    }
    assert allocs["aware"] == allocs["naive"] == allocs["off"]
