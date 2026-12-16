"""The allocation problem instance shared by the ILP, MRU-CoRA and the baselines.

A :class:`Problem` holds one snapshot: topology, pattern set K, per-station rates on every pattern
(without and with reuse), the conflict graph, backlogs, weights and optional QoS minimum rates.
``Allocation``, ``validate()`` and ``objective()`` are added in PLAN task 3.1.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from mrucora.config import ExperimentCfg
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

    @property
    def n_stas(self) -> int:
        """Number of stations N."""
        return self.topology.n_stas

    @property
    def n_patterns(self) -> int:
        """Size of K."""
        return len(self.patterns)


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
    )
