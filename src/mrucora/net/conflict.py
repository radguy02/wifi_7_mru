"""Conflict graph G between stations of different APs.

Research plan, System model: (i, j) is an edge iff a(i) != a(j) and at least one of the two would
fall below its target SINR gamma if both were served on the same tones:

    P g_{a(i),i} / (N0 + P g_{a(j),i}) < gamma   or   P g_{a(j),j} / (N0 + P g_{a(i),j}) < gamma

Under the constant-PSD power model (``phy/channel.py``) these SINRs do not depend on the pattern,
so N0 is the noise power over the whole channel. Stations of the same AP never get an edge: they
cannot share tones anyway (constraint C2).
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from mrucora.config import PhyCfg
from mrucora.net.topology import Topology
from mrucora.phy.channel import dbm_to_mw
from mrucora.phy.mcs import noise_power_dbm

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
    """Graph on stations 0..N-1 with an edge for every pair that cannot share tones."""
    s = pairwise_sinr_db(topo, phy)
    gamma = phy.target_sinr_db
    a = topo.assoc
    graph = nx.Graph()
    graph.add_nodes_from(range(topo.n_stas))
    for i in range(topo.n_stas):
        for j in range(i + 1, topo.n_stas):
            if a[i] != a[j] and (s[i, a[j]] < gamma or s[j, a[i]] < gamma):
                graph.add_edge(i, j)
    return graph
