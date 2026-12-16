"""Tests for the Problem object in mrucora.alloc.model (PLAN task 2.4)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mrucora.alloc.model import build_problem, rate_per_data_tone_bps
from mrucora.config import config_from_dict, load_config
from mrucora.phy.mcs import rate_bps

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
THR = (11.99, 14.99, 16.99, 19.99, 23.99, 27.99, 28.99, 29.99, 34.99, 36.99, 39.99, 41.99, 44.99,
       47.99)  # fmt: skip


def test_per_tone_rate_matches_rate_bps() -> None:
    per_tone = rate_per_data_tone_bps(np.array([5.0, 12.0, 42.5, 60.0]), THR, 1)
    assert per_tone[0] == 0.0
    assert per_tone[1] * 234 == pytest.approx(rate_bps(234, 0, 1))
    assert per_tone[2] * 234 == pytest.approx(rate_bps(234, 11, 1))
    assert per_tone[3] * 980 == pytest.approx(rate_bps(980, 13, 1))


@pytest.mark.parametrize("mode", ["interference_free", "conservative"])
@pytest.mark.parametrize("scenario", ["residential", "enterprise"])
def test_reuse_rate_never_exceeds_rate(scenario: str, mode: str) -> None:
    cfg = load_config(CONFIGS / f"base_{scenario}.yaml")
    cfg = dataclasses.replace(cfg, phy=dataclasses.replace(cfg.phy, reuse_rate=mode))
    for index in range(20):
        prob = build_problem(cfg, index)
        assert prob.rate_bps.shape == (cfg.topology.n_stas, len(prob.patterns))
        assert np.all(prob.rate_reuse_bps <= prob.rate_bps)
        assert np.all(prob.rate_reuse_bps >= 0)
        if mode == "interference_free":
            assert np.array_equal(prob.rate_reuse_bps, prob.rate_bps)


def test_rates_scale_with_data_tones() -> None:
    prob = build_problem(load_config(CONFIGS / "base_residential.yaml"), 0)
    tones = np.array([p.data_tones for p in prob.patterns], dtype=float)
    per_tone = prob.rate_bps / tones
    assert np.allclose(per_tone, per_tone[:, :1])  # same SINR on every pattern (constant PSD)


def test_full_buffer_and_unit_weights(cfg_dict: dict[str, Any]) -> None:
    prob = build_problem(config_from_dict(cfg_dict), 0)
    assert np.all(np.isinf(prob.backlog_bits))
    assert np.all(prob.weights == 1.0)
    assert prob.qos_min_bps is None
    assert prob.txop_s == pytest.approx(5.484e-3)


def test_qos_minimum_in_bps(cfg_dict: dict[str, Any]) -> None:
    cfg_dict["alloc"]["qos_min_mbps"] = 25.0
    prob = build_problem(config_from_dict(cfg_dict), 0)
    assert prob.qos_min_bps is not None
    assert np.all(prob.qos_min_bps == 25e6)


def test_no_reuse_partner_means_no_rate_loss(cfg_dict: dict[str, Any]) -> None:
    # A station that conflicts with every station of every other AP has no potential reuser.
    cfg_dict["phy"]["reuse_rate"] = "conservative"
    prob = build_problem(config_from_dict(cfg_dict), 1)
    g, a = prob.conflict, prob.topology.assoc
    for n in range(prob.n_stas):
        others = [j for j in range(prob.n_stas) if a[j] != a[n]]
        if others and all(g.has_edge(n, j) for j in others):
            assert np.array_equal(prob.rate_reuse_bps[n], prob.rate_bps[n])


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [("alloc", "objective", "pf"), ("traffic", "model", "poisson"), ("phy", "reuse_rate", "exact")],
)
def test_unfinished_options_fail_loudly(
    cfg_dict: dict[str, Any], section: str, key: str, value: str
) -> None:
    cfg_dict[section][key] = value
    if value == "poisson":
        cfg_dict["traffic"]["mean_rate_mbps"] = 10.0
    with pytest.raises(NotImplementedError):
        build_problem(config_from_dict(cfg_dict), 0)
