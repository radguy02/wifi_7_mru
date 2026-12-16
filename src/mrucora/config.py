"""Experiment configuration: frozen dataclasses loaded from YAML with strict validation.

Every tunable number lives here or in ``configs/*.yaml``. Values that come from a standard or an
evaluation methodology (MCS SINR thresholds, path-loss parameters) have no defaults and must carry a
citation in their ``*_source`` field. Unknown keys, missing required fields and wrong types raise
:class:`ConfigError` with the dotted path of the offending field.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml

Bandwidth = Literal[80, 160, 320]
Scenario = Literal["residential", "enterprise"]
TrafficModel = Literal["full_buffer", "poisson", "xr"]
Objective = Literal["sum", "pf", "maxmin"]
ReuseRate = Literal["interference_free", "conservative", "exact"]
ConflictRule = Literal["rate_gain", "sinr_threshold"]
ApPlacement = Literal["random_in_cell", "cell_center"]

N_MCS = 14
"""802.11be defines MCS 0-13 (BPSK 1/2 up to 4096-QAM 5/6), IEEE Std 802.11be-2024."""


class ConfigError(ValueError):
    """Raised when a configuration is malformed or inconsistent."""


def _require(ok: bool, where: str, msg: str) -> None:
    if not ok:
        raise ConfigError(f"{where}: {msg}")


@dataclass(frozen=True)
class PhyCfg:
    """PHY parameters: band, power, noise, spatial streams and the MCS SINR table."""

    bandwidth_mhz: Bandwidth
    carrier_freq_ghz: float
    ap_tx_power_dbm: float
    noise_figure_db: float
    nss: int
    mcs_min_sinr_db: tuple[float, ...]
    """Minimum SINR for MCS 0..13, in that order (14 values, non-decreasing)."""
    mcs_sinr_source: str
    """Citation for ``mcs_min_sinr_db``."""
    conflict_rule: ConflictRule
    """'rate_gain': two stations may share tones only if that does not lower the bits carried on
    them; 'sinr_threshold': both must keep SINR >= target_sinr_db (research plan formula)."""
    reuse_rate: ReuseRate
    """Rate the allocators assume on reused units: 'interference_free' (as 10960493; realized
    SINR is applied at evaluation), 'conservative' (every potential reuser interferes), 'exact'."""
    target_sinr_db: float | None = None
    """Gamma for conflict_rule 'sinr_threshold'."""

    def __post_init__(self) -> None:
        w = "phy"
        _require(self.carrier_freq_ghz > 0, f"{w}.carrier_freq_ghz", "must be > 0")
        _require(self.noise_figure_db >= 0, f"{w}.noise_figure_db", "must be >= 0")
        _require(self.nss >= 1, f"{w}.nss", "must be >= 1")
        thr = self.mcs_min_sinr_db
        _require(len(thr) == N_MCS, f"{w}.mcs_min_sinr_db", f"needs {N_MCS} values (MCS 0-13)")
        _require(
            all(a <= b for a, b in itertools.pairwise(thr)),
            f"{w}.mcs_min_sinr_db",
            "must be non-decreasing in MCS index",
        )
        _require(bool(self.mcs_sinr_source.strip()), f"{w}.mcs_sinr_source", "citation required")
        _require(
            self.conflict_rule != "sinr_threshold" or self.target_sinr_db is not None,
            f"{w}.target_sinr_db",
            "required for conflict_rule sinr_threshold",
        )


@dataclass(frozen=True)
class TopologyCfg:
    """Deployment and path-loss geometry, after the TGax scenarios (IEEE 802.11-14/0980r16).

    APs sit on a grid of square cells of side ``ap_spacing_m`` on one floor: one row for up to
    three APs, otherwise two rows (the TGax residential floor has 2 x 10 apartments). Stations are
    dropped uniformly over the cells that hold an AP and join the strongest AP.
    """

    scenario: Scenario
    n_aps: int
    n_stas: int
    ap_spacing_m: float
    """Cell side: apartment size (residential) or AP grid pitch (enterprise)."""
    ap_placement: ApPlacement
    """'random_in_cell' (TGax residential) or 'cell_center' (TGax enterprise ceiling grid)."""
    ap_height_m: float
    sta_height_m: float
    breakpoint_m: float
    """Path-loss breakpoint distance d_BP."""
    wall_spacing_m: float
    """Distance between the walls counted in W (apartment or office size)."""
    wall_loss_db: float
    """Loss per wall traversed."""
    shadowing_sigma_db: float
    pathloss_source: str
    """Citation for the path-loss model and these parameters."""

    def __post_init__(self) -> None:
        w = "topology"
        _require(self.n_aps >= 1, f"{w}.n_aps", "must be >= 1")
        _require(self.n_stas >= 1, f"{w}.n_stas", "must be >= 1")
        for name in ("ap_spacing_m", "breakpoint_m", "wall_spacing_m"):
            _require(getattr(self, name) > 0, f"{w}.{name}", "must be > 0")
        for name in ("ap_height_m", "sta_height_m", "wall_loss_db", "shadowing_sigma_db"):
            _require(getattr(self, name) >= 0, f"{w}.{name}", "must be >= 0")
        _require(bool(self.pathloss_source.strip()), f"{w}.pathloss_source", "citation required")


@dataclass(frozen=True)
class TrafficCfg:
    """Traffic model and TXOP timing; the per-model fields are required only for that model."""

    model: TrafficModel
    txop_ms: float
    coord_overhead_ms: float
    mean_rate_mbps: float | None = None
    """Poisson: mean offered load per station."""
    frame_size_bits: float | None = None
    """XR: mean video frame size."""
    frame_rate_hz: float | None = None
    """XR: frames per second."""

    def __post_init__(self) -> None:
        w = "traffic"
        _require(self.txop_ms > 0, f"{w}.txop_ms", "must be > 0")
        _require(
            0 <= self.coord_overhead_ms < self.txop_ms,
            f"{w}.coord_overhead_ms",
            "must be >= 0 and < txop_ms",
        )
        if self.model == "poisson":
            _require(self.mean_rate_mbps is not None, f"{w}.mean_rate_mbps", "required for poisson")
        if self.model == "xr":
            _require(self.frame_size_bits is not None, f"{w}.frame_size_bits", "required for xr")
            _require(self.frame_rate_hz is not None, f"{w}.frame_rate_hz", "required for xr")
        for name in ("mean_rate_mbps", "frame_size_bits", "frame_rate_hz"):
            val = getattr(self, name)
            _require(val is None or val > 0, f"{w}.{name}", "must be > 0")


@dataclass(frozen=True)
class AllocCfg:
    """Allocator settings shared by the ILP, MRU-CoRA and the baselines."""

    objective: Objective
    qos_min_mbps: float | None = None
    """Minimum rate for QoS stations (constraint C4); None disables C4."""
    ilp_time_limit_s: float = 600.0
    ilp_workers: int = 1

    def __post_init__(self) -> None:
        w = "alloc"
        _require(
            self.qos_min_mbps is None or self.qos_min_mbps >= 0, f"{w}.qos_min_mbps", "must be >= 0"
        )
        _require(self.ilp_time_limit_s > 0, f"{w}.ilp_time_limit_s", "must be > 0")
        _require(self.ilp_workers >= 1, f"{w}.ilp_workers", "must be >= 1")


@dataclass(frozen=True)
class ExperimentCfg:
    """One experiment: root seed, number of topologies, schemes to compare, and all sub-configs."""

    name: str
    seed: int
    n_topologies: int
    schemes: tuple[str, ...]
    phy: PhyCfg
    topology: TopologyCfg
    traffic: TrafficCfg
    alloc: AllocCfg

    def __post_init__(self) -> None:
        _require(bool(self.name.strip()), "name", "must be non-empty")
        _require(self.seed >= 0, "seed", "must be >= 0")
        _require(self.n_topologies >= 1, "n_topologies", "must be >= 1")
        _require(len(self.schemes) >= 1, "schemes", "must list at least one scheme")
        _require(len(set(self.schemes)) == len(self.schemes), "schemes", "duplicate entries")


# --------------------------------------------------------------------------- loading

T = TypeVar("T")


def _convert(tp: Any, value: Any, where: str) -> Any:
    """Check ``value`` against type ``tp`` and convert it (lists to tuples, ints to floats)."""
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)

    if dataclasses.is_dataclass(tp) and isinstance(tp, type):
        return _build(tp, value, where)
    if origin is Literal:
        _require(
            value in args and type(value) in {type(a) for a in args},
            where,
            f"must be one of {list(args)}, got {value!r}",
        )
        return value
    if origin in (typing.Union, types.UnionType):
        if value is None:
            _require(type(None) in args, where, "must not be null")
            return None
        inner = [a for a in args if a is not type(None)]
        _require(len(inner) == 1, where, "unsupported union type")
        return _convert(inner[0], value, where)
    if origin is tuple:
        _require(len(args) == 2 and args[1] is Ellipsis, where, "unsupported tuple type")
        _require(isinstance(value, list | tuple), where, f"must be a list, got {value!r}")
        return tuple(_convert(args[0], v, f"{where}[{i}]") for i, v in enumerate(value))
    if tp is bool:
        _require(isinstance(value, bool), where, f"must be true/false, got {value!r}")
        return value
    if tp is int:
        _require(
            isinstance(value, int) and not isinstance(value, bool),
            where,
            f"must be an integer, got {value!r}",
        )
        return value
    if tp is float:
        _require(
            isinstance(value, int | float) and not isinstance(value, bool),
            where,
            f"must be a number, got {value!r}",
        )
        return float(value)
    if tp is str:
        _require(isinstance(value, str), where, f"must be a string, got {value!r}")
        return value
    raise ConfigError(f"{where}: unsupported field type {tp!r}")


def _build(cls: type[T], data: Any, where: str) -> T:
    """Build dataclass ``cls`` from a mapping, rejecting unknown and missing keys."""
    label = where or "config"
    _require(isinstance(data, Mapping), label, f"must be a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = sorted(set(data) - set(fields))
    _require(not unknown, label, f"unknown key(s) {unknown}")
    kwargs: dict[str, Any] = {}
    for name, f in fields.items():
        path = f"{where}.{name}" if where else name
        if name not in data:
            has_default = (
                f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING
            )
            _require(has_default, path, "required field is missing")
            continue
        kwargs[name] = _convert(hints[name], data[name], path)
    return cls(**kwargs)


def config_from_dict(data: Mapping[str, Any]) -> ExperimentCfg:
    """Build and validate an :class:`ExperimentCfg` from a plain mapping."""
    return _build(ExperimentCfg, data, "")


def load_config(path: str | Path) -> ExperimentCfg:
    """Load and validate an experiment config from a YAML file."""
    with Path(path).open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return config_from_dict(data)


def config_to_dict(cfg: ExperimentCfg) -> dict[str, Any]:
    """Plain-data form of a config (tuples become lists), suitable for YAML or JSON."""

    def plain(v: Any) -> Any:
        if isinstance(v, dict):
            return {k: plain(x) for k, x in v.items()}
        if isinstance(v, list | tuple):
            return [plain(x) for x in v]
        return v

    result: dict[str, Any] = plain(dataclasses.asdict(cfg))
    return result


def dump_config(cfg: ExperimentCfg, path: str | Path) -> None:
    """Write a config to YAML (defaults included, so the file is fully explicit)."""
    with Path(path).open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config_to_dict(cfg), fh, sort_keys=False)


def config_hash(cfg: ExperimentCfg) -> str:
    """Short stable hash of the full config, recorded with every result row."""
    blob = json.dumps(config_to_dict(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:12]
