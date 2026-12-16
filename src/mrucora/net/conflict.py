"""Conflict graph G between stations of different APs.

Two stations i, j of different APs conflict (cannot share tones) under one of two rules:

- ``rate_gain`` (default): they may share only if both still decode some MCS while sharing and
  sharing does not lower the bits carried on the shared tones:
      b_i(SINR_i with AP a(j)) > 0,  b_j(SINR_j with AP a(i)) > 0,  and
      b_i(SINR_i with AP a(j)) + b_j(SINR_j with AP a(i)) >= max(b_i(SNR_i), b_j(SNR_j)),
  where b(.) is information bits per tone at the best MCS; otherwise they conflict. No free
  parameter; every pair it allows also passes the sinr_threshold rule with gamma = MCS 0.
- ``sinr_threshold`` (research plan, System model): they conflict if either SINR would fall
  below gamma (``phy.target_sinr_db``).

Under the constant-PSD power model (``phy/channel.py``) SINRs do not depend on the pattern, so
noise is taken over the whole channel. Stations of the same AP never get an edge: they cannot share
tones anyway (constraint C2).
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from mrucora.config import PhyCfg
from mrucora.net.topology import Topology
from mrucora.phy.channel import dbm_to_mw
from mrucora.phy.mcs import info_bits_per_tone, noise_power_dbm

FloatArray = NDArray[np.float64]


def received_power_dbm(topo: Topology, phy: PhyCfg) -> FloatArray:
    """Power each station receives from each AP over the channel, shape (M, N)."""
    rx: FloatArray = phy.ap_tx_power_dbm + topo.gain_db
    return rx


def channel_noise_dbm(phy: PhyCfg) -> float:
    """Noise power over the full channel bandwidth."""
    return noise_power_dbm(phy.bandwidth_mhz * 1e6, phy.noise_figure_db)


def pairwise_sinr_db(topo: Topology, phy: PhyCfg) -> FloatArray:
    """SINR of station n when AP m alone interferes, shape (N, M); column a(n) holds the SNR."""
    rx_mw = dbm_to_mw(received_power_dbm(topo, phy))  # (M, N)
    noise_mw = float(dbm_to_mw(channel_noise_dbm(phy)))
    n_idx = np.arange(topo.n_stas)
    signal = rx_mw[topo.assoc, n_idx]  # (N,)
    interference = rx_mw.T.copy()  # (N, M)
    interference[n_idx, topo.assoc] = 0.0  # the serving AP is not an interferer
    sinr: FloatArray = 10 * np.log10(signal[:, None] / (noise_mw + interference))
    return sinr


def conflict_graph(topo: Topology, phy: PhyCfg) -> nx.Graph:
    """Graph on stations 0..N-1 with an edge for every pair that may not share tones."""
    s = pairwise_sinr_db(topo, phy)
    a = topo.assoc
    n_idx = np.arange(topo.n_stas)
    if phy.conflict_rule == "rate_gain":
        bits = info_bits_per_tone(s, phy.mcs_min_sinr_db)  # (N, M)
        alone = bits[n_idx, a]

        def conflicts(i: int, j: int) -> bool:
            bi, bj = bits[i, a[j]], bits[j, a[i]]
            return bool(bi == 0 or bj == 0 or bi + bj < max(alone[i], alone[j]))

    else:
        gamma = phy.target_sinr_db
        assert gamma is not None  # enforced by PhyCfg

        def conflicts(i: int, j: int) -> bool:
            return bool(s[i, a[j]] < gamma or s[j, a[i]] < gamma)

    graph = nx.Graph()
    graph.add_nodes_from(range(topo.n_stas))
    for i in range(topo.n_stas):
        for j in range(i + 1, topo.n_stas):
            if a[i] != a[j] and conflicts(i, j):
                graph.add_edge(i, j)
    return graph
