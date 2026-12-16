"""Tests for mrucora.config (PLAN task 0.2)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest
import yaml

from mrucora.config import (
    ConfigError,
    ExperimentCfg,
    config_from_dict,
    config_hash,
    config_to_dict,
    dump_config,
    load_config,
)


def _write(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_yaml_round_trip(tmp_path: Path, cfg_dict: dict[str, Any]) -> None:
    cfg = load_config(_write(tmp_path, cfg_dict))
    assert isinstance(cfg, ExperimentCfg)
    assert cfg.phy.bandwidth_mhz == 80
    assert cfg.schemes == ("ilp", "mrucora")
    assert len(cfg.phy.mcs_min_sinr_db) == 14
    assert cfg.phy.target_sinr_db is None  # default filled in
    assert cfg.alloc.qos_min_mbps is None

    out = tmp_path / "out.yaml"
    dump_config(cfg, out)
    assert load_config(out) == cfg


def test_dict_form_contains_input(cfg_dict: dict[str, Any]) -> None:
    back = config_to_dict(config_from_dict(cfg_dict))
    for section, body in cfg_dict.items():
        if isinstance(body, dict):
            for key, val in body.items():
                assert back[section][key] == val
        else:
            assert back[section] == body


def test_int_accepted_for_float(cfg_dict: dict[str, Any]) -> None:
    cfg_dict["phy"]["ap_tx_power_dbm"] = 20
    cfg = config_from_dict(cfg_dict)
    assert isinstance(cfg.phy.ap_tx_power_dbm, float)


@pytest.mark.parametrize(
    ("section", "key"),
    [(None, "seed"), (None, "phy"), ("phy", "mcs_min_sinr_db"), ("topology", "n_aps")],
)
def test_missing_required_field_raises(
    cfg_dict: dict[str, Any], section: str | None, key: str
) -> None:
    target = cfg_dict if section is None else cfg_dict[section]
    del target[key]
    with pytest.raises(ConfigError, match=key):
        config_from_dict(cfg_dict)


@pytest.mark.parametrize("section", [None, "phy", "traffic"])
def test_unknown_key_raises(cfg_dict: dict[str, Any], section: str | None) -> None:
    target = cfg_dict if section is None else cfg_dict[section]
    target["typo_key"] = 1
    with pytest.raises(ConfigError, match="typo_key"):
        config_from_dict(cfg_dict)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("phy", "nss", "two"),
        ("phy", "nss", True),  # bool is not an int here
        ("phy", "nss", 1.5),
        ("phy", "bandwidth_mhz", 100),  # not an 802.11be EHT bandwidth in scope
        ("phy", "bandwidth_mhz", 80.0),
        ("topology", "scenario", "outdoor"),
        ("alloc", "objective", "max"),
        ("phy", "mcs_min_sinr_db", 5.0),
    ],
)
def test_wrong_type_or_value_raises(
    cfg_dict: dict[str, Any], section: str, key: str, value: Any
) -> None:
    cfg_dict[section][key] = value
    with pytest.raises(ConfigError, match=key):
        config_from_dict(cfg_dict)


def test_mcs_table_length_and_order(cfg_dict: dict[str, Any]) -> None:
    cfg_dict["phy"]["mcs_min_sinr_db"] = [0.0] * 13
    with pytest.raises(ConfigError, match="14"):
        config_from_dict(cfg_dict)
    cfg_dict["phy"]["mcs_min_sinr_db"] = [float(14 - i) for i in range(14)]
    with pytest.raises(ConfigError, match="non-decreasing"):
        config_from_dict(cfg_dict)


def test_sinr_threshold_rule_needs_gamma(cfg_dict: dict[str, Any]) -> None:
    cfg_dict["phy"]["conflict_rule"] = "sinr_threshold"
    with pytest.raises(ConfigError, match="target_sinr_db"):
        config_from_dict(cfg_dict)
    cfg_dict["phy"]["target_sinr_db"] = 12.0
    assert config_from_dict(cfg_dict).phy.target_sinr_db == 12.0


def test_citation_required(cfg_dict: dict[str, Any]) -> None:
    cfg_dict["phy"]["mcs_sinr_source"] = "  "
    with pytest.raises(ConfigError, match="citation"):
        config_from_dict(cfg_dict)


def test_traffic_model_specific_fields(cfg_dict: dict[str, Any]) -> None:
    cfg_dict["traffic"]["model"] = "poisson"
    with pytest.raises(ConfigError, match="mean_rate_mbps"):
        config_from_dict(cfg_dict)
    cfg_dict["traffic"]["mean_rate_mbps"] = 50.0
    assert config_from_dict(cfg_dict).traffic.mean_rate_mbps == 50.0


def test_duplicate_schemes_rejected(cfg_dict: dict[str, Any]) -> None:
    cfg_dict["schemes"] = ["ilp", "ilp"]
    with pytest.raises(ConfigError, match="duplicate"):
        config_from_dict(cfg_dict)


def test_configs_are_frozen(cfg_dict: dict[str, Any]) -> None:
    cfg = config_from_dict(cfg_dict)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.seed = 1  # type: ignore[misc]


def test_config_hash_stable_and_sensitive(cfg_dict: dict[str, Any]) -> None:
    a = config_hash(config_from_dict(cfg_dict))
    assert a == config_hash(config_from_dict(cfg_dict))
    cfg_dict["topology"]["n_stas"] = 7
    assert config_hash(config_from_dict(cfg_dict)) != a
