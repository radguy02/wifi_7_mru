"""Problem instances, allocations, the validator and objectives shared by every allocator.

- :class:`Problem`: one snapshot (topology, pattern set K, planning rates, conflict graph, backlogs,
  weights, optional QoS minimum rates).
- :class:`Allocation`: station -> pattern assignments.
- :func:`validate`: the single referee for pattern validity and constraints C1-C4 (CLAUDE.md 5.7).
- :func:`objective`: sum / weighted sum / max-min of the effective planning rates
  r~ = min(r, Q/T_TXOP), as in the formulation.
- :func:`realized_rates_bps`: what each station actually gets, with the SINR caused by every other
  AP that uses any of its units (one MCS per station). All schemes are scored with this.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from mrucora.config import ExperimentCfg, PhyCfg
from mrucora.net.conflict import (
    channel_noise_dbm,
    conflict_graph,
    pairwise_sinr_db,
    received_power_dbm,
)
from mrucora.net.topology import Topology, build_topology
from mrucora.phy.channel import dbm_to_mw
from mrucora.phy.mcs import SYMBOL_US, info_bits_per_tone
from mrucora.phy.patterns import PatternSet, load_patterns

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class Problem:
    """One allocation instance (one coordinated TXOP)."""

    topology: Topology
    patterns: PatternSet
    rate_bps: FloatArray
    """Rate of station n on pattern k with no other AP on its units, shape (N, K)."""
    rate_reuse_bps: FloatArray
    """Rate the allocators assume when the units are reused, shape (N, K): equal to ``rate_bps``
    for reuse_rate 'interference_free', the conservative rate for 'conservative'."""
    conflict: nx.Graph
    backlog_bits: FloatArray
    """Queued bits per station Q_n (inf for full buffer), shape (N,)."""
    weights: FloatArray
    """Objective weights w_n, shape (N,)."""
    qos_min_bps: FloatArray | None
    """Minimum rate per station for C4, or None when C4 is off."""
    txop_s: float
    phy: PhyCfg
    """PHY settings, needed to evaluate realized rates after allocation."""

    @property
    def n_stas(self) -> int:
        """Number of stations N."""
        return self.topology.n_stas

    @property
    def n_patterns(self) -> int:
        """Size of K."""
        return len(self.patterns)

    @property
    def plan_rate_bps(self) -> FloatArray:
        """Rate r_{n,k} used by the formulation and the allocators (see ``rate_reuse_bps``)."""
        return self.rate_reuse_bps

    @cached_property
    def rx_mw(self) -> FloatArray:
        """Power each station receives from each AP (mW), shape (M, N)."""
        out: FloatArray = dbm_to_mw(self.phy.ap_tx_power_dbm + self.topology.gain_db)
        return out

    @cached_property
    def noise_mw(self) -> float:
        """Noise power over the channel (mW)."""
        return float(dbm_to_mw(channel_noise_dbm(self.phy)))

    @property
    def effective_rate_bps(self) -> FloatArray:
        """r~_{n,k} = min(r_{n,k}, Q_n / T_TXOP), shape (N, K)."""
        cap = self.backlog_bits / self.txop_s
        out: FloatArray = np.minimum(self.plan_rate_bps, cap[:, None])
        return out


def rate_per_data_tone_bps(
    sinr_db: FloatArray, thresholds_db: tuple[float, ...], nss: int
) -> FloatArray:
    """Bits per second carried by one data subcarrier at the best MCS for each SINR (0 if none)."""
    per_tone: FloatArray = info_bits_per_tone(sinr_db, thresholds_db) * nss / (SYMBOL_US * 1e-6)
    return per_tone


def reuse_sinr_db(topo: Topology, cfg: ExperimentCfg, conflict: nx.Graph) -> FloatArray:
    """Conservative SINR under reuse: interference from every other AP that could reuse the unit.

    AP m (m != a(n)) could reuse station n's units if it has at least one station with no
    conflict edge to n; all such APs are counted at once (CLAUDE.md 5.5).
    """
    rx_mw = dbm_to_mw(received_power_dbm(topo, cfg.phy))  # (M, N)
    noise_mw = float(dbm_to_mw(channel_noise_dbm(cfg.phy)))
    out = np.empty(topo.n_stas)
    for n in range(topo.n_stas):
        own = int(topo.assoc[n])
        reusers = {
            int(topo.assoc[j])
            for j in range(topo.n_stas)
            if topo.assoc[j] != own and not conflict.has_edge(n, j)
        }
        interference = sum(rx_mw[m, n] for m in reusers)
        out[n] = 10 * np.log10(rx_mw[own, n] / (noise_mw + interference))
    return out


def build_problem(cfg: ExperimentCfg, index: int) -> Problem:
    """Problem instance ``index`` of an experiment (topology, K, rates, conflict graph, ...)."""
    if cfg.phy.reuse_rate == "exact":
        raise NotImplementedError("reuse_rate 'exact' is milestone M9 (task 9.2)")
    if cfg.traffic.model != "full_buffer":
        raise NotImplementedError("non-full-buffer backlogs arrive with PLAN task 6.3")
    if cfg.alloc.objective == "pf":
        raise NotImplementedError("PF weights need moving-average rates; open decision (see PLAN)")

    topo = build_topology(cfg, index)
    patterns = load_patterns(cfg.phy.bandwidth_mhz)
    conflict = conflict_graph(topo, cfg.phy)

    thr = cfg.phy.mcs_min_sinr_db
    snr = pairwise_sinr_db(topo, cfg.phy)[np.arange(topo.n_stas), topo.assoc]
    tones = np.array([p.data_tones for p in patterns], dtype=float)
    rate = np.outer(rate_per_data_tone_bps(snr, thr, cfg.phy.nss), tones)
    if cfg.phy.reuse_rate == "conservative":
        reuse_snr = reuse_sinr_db(topo, cfg, conflict)
        rate_reuse = np.outer(rate_per_data_tone_bps(reuse_snr, thr, cfg.phy.nss), tones)
    else:  # interference_free: realized SINR is applied when allocations are evaluated
        rate_reuse = rate.copy()

    n = topo.n_stas
    qos = cfg.alloc.qos_min_mbps
    return Problem(
        topology=topo,
        patterns=patterns,
        rate_bps=rate,
        rate_reuse_bps=rate_reuse,
        conflict=conflict,
        backlog_bits=np.full(n, np.inf),
        weights=np.ones(n),
        qos_min_bps=None if qos is None else np.full(n, qos * 1e6),
        txop_s=cfg.traffic.txop_ms * 1e-3,
        phy=cfg.phy,
    )


# --------------------------------------------------------------------------- allocations

ObjectiveKind = Literal["sum", "pf", "maxmin"]
QOS_TOL_BPS = 1e-6


class AllocationError(ValueError):
    """Raised by :func:`validate` for an infeasible allocation."""


@dataclass(frozen=True)
class Allocation:
    """Station -> pattern-id assignments; stations not listed are unserved."""

    pairs: tuple[tuple[int, int], ...]
    """(station, pattern id) pairs. A station listed twice breaks C1 (caught by validate)."""

    @classmethod
    def from_dict(cls, assign: Mapping[int, int]) -> Allocation:
        """Build from a {station: pattern id} mapping."""
        return cls(tuple(sorted((int(n), int(k)) for n, k in assign.items())))

    @property
    def assign(self) -> dict[int, int]:
        """{station: pattern id}; assumes C1 holds."""
        return dict(self.pairs)


def violations(problem: Problem, alloc: Allocation) -> list[str]:
    """Every rule the allocation breaks, as readable messages (empty when feasible)."""
    out: list[str] = []
    n_sta, n_pat = problem.n_stas, problem.n_patterns
    for n, k in alloc.pairs:
        if not (0 <= n < n_sta and 0 <= k < n_pat):
            out.append(f"invalid pair (station {n}, pattern {k})")
    if out:
        return out
    stations = [n for n, _ in alloc.pairs]
    for n in sorted({n for n in stations if stations.count(n) > 1}):
        out.append(f"C1: station {n} has more than one pattern")
    if out:
        return out

    assign = alloc.assign
    units = {n: problem.patterns[k].units for n, k in assign.items()}
    assoc = problem.topology.assoc
    served = sorted(assign)
    for x_i, i in enumerate(served):
        for j in served[x_i + 1 :]:
            shared = units[i] & units[j]
            if not shared:
                continue
            if assoc[i] == assoc[j]:
                out.append(f"C2: AP {assoc[i]} uses units {sorted(shared)} for stations {i}, {j}")
            elif problem.conflict.has_edge(i, j):
                out.append(f"C3: conflicting stations {i}, {j} share units {sorted(shared)}")
    if problem.qos_min_bps is not None:
        rates = station_rates_bps(problem, alloc)
        for n in range(n_sta):
            if rates[n] + QOS_TOL_BPS < problem.qos_min_bps[n]:
                out.append(
                    f"C4: station {n} gets {rates[n]:.0f} b/s < {problem.qos_min_bps[n]:.0f}"
                )
    return out


def validate(problem: Problem, alloc: Allocation) -> None:
    """Raise :class:`AllocationError` unless the allocation satisfies validity and C1-C4."""
    found = violations(problem, alloc)
    if found:
        raise AllocationError("; ".join(found))


def station_rates_bps(problem: Problem, alloc: Allocation) -> FloatArray:
    """Effective planning rate r~ of each station under the allocation (0 if unserved)."""
    eff = problem.effective_rate_bps
    rates = np.zeros(problem.n_stas)
    for n, k in alloc.pairs:
        rates[n] = eff[n, k]
    return rates


def objective(problem: Problem, alloc: Allocation, kind: ObjectiveKind) -> float:
    """Formulation objective: sum (w = 1), pf (weights), or max-min of effective rates (b/s)."""
    rates = station_rates_bps(problem, alloc)
    if kind == "maxmin":
        return float(np.min(rates))
    weights = np.ones(problem.n_stas) if kind == "sum" else problem.weights
    return float(np.dot(weights, rates))


def sinr_db_with(problem: Problem, n: int, interferers: Iterable[int]) -> float:
    """SINR of station n when the APs ``interferers`` transmit on its units."""
    rx = problem.rx_mw
    own = int(problem.topology.assoc[n])
    interference = sum(rx[m, n] for m in sorted(set(interferers)))
    return float(10 * np.log10(rx[own, n] / (problem.noise_mw + interference)))


def interferer_aps(problem: Problem, assign: Mapping[int, int], n: int) -> frozenset[int]:
    """APs other than n's own that serve a station on any of n's units under ``assign``."""
    assoc = problem.topology.assoc
    units = problem.patterns[assign[n]].units
    return frozenset(
        int(assoc[j])
        for j, k in assign.items()
        if assoc[j] != assoc[n] and not units.isdisjoint(problem.patterns[k].units)
    )


def realized_rates_bps(problem: Problem, alloc: Allocation) -> FloatArray:
    """Rate each station really gets: its SINR counts every other AP that uses any of its units.

    One MCS per station (802.11be uses one MCS per user), chosen for that SINR; capped by the
    backlog. Assumes C1 holds.
    """
    phy = problem.phy
    assign = alloc.assign
    rates = np.zeros(problem.n_stas)
    for n, k in assign.items():
        sinr = sinr_db_with(problem, n, interferer_aps(problem, assign, n))
        per_tone = rate_per_data_tone_bps(np.array([sinr]), phy.mcs_min_sinr_db, phy.nss)[0]
        rates[n] = min(per_tone * problem.patterns[k].data_tones,
                       problem.backlog_bits[n] / problem.txop_s)  # fmt: skip
    return rates
