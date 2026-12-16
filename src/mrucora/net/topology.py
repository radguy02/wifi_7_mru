"""AP and station placement and association, after the TGax indoor scenarios.

APs occupy square cells of side ``ap_spacing_m`` on one floor, row by row, in one row for up to
three APs and two rows otherwise (the TGax residential floor is 2 x 10 apartments; the TGax
enterprise office has a 2 x 2 AP grid with 10 m pitch). Residential APs are placed uniformly at
random inside their apartment, enterprise APs at the cell centre (ceiling grid). Stations are
dropped uniformly over the occupied cells and associate with the AP of highest received power,
including shadowing (IEEE 802.11-14/0980r16).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from mrucora.config import ExperimentCfg, TopologyCfg
from mrucora.phy.channel import gain_db_matrix
from mrucora.seeding import topology_rng

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int_]


@dataclass(frozen=True, eq=False)
class Topology:
    """One network snapshot. Arrays are read-only."""

    ap_xyz_m: FloatArray
    """AP positions, shape (M, 3)."""
    sta_xyz_m: FloatArray
    """Station positions, shape (N, 3)."""
    gain_db: FloatArray
    """Channel gain AP -> station in dB (negative), shape (M, N)."""
    assoc: IntArray
    """Serving AP of each station, shape (N,)."""

    @property
    def n_aps(self) -> int:
        """Number of APs M."""
        return int(self.ap_xyz_m.shape[0])

    @property
    def n_stas(self) -> int:
        """Number of stations N."""
        return int(self.sta_xyz_m.shape[0])

    def stations_of(self, ap: int) -> IntArray:
        """Indices of the stations associated with ``ap``."""
        idx: IntArray = np.flatnonzero(self.assoc == ap)
        return idx


def grid_shape(n_aps: int) -> tuple[int, int]:
    """(rows, columns) of the AP cell grid: one row up to three APs, else two rows."""
    rows = 1 if n_aps <= 3 else 2
    return rows, math.ceil(n_aps / rows)


def cell_origins(cfg: TopologyCfg) -> FloatArray:
    """Lower-left corner (x, y) of each AP's cell, filled row by row; shape (M, 2)."""
    _, cols = grid_shape(cfg.n_aps)
    s = cfg.ap_spacing_m
    origins: FloatArray = np.array(
        [((i % cols) * s, (i // cols) * s) for i in range(cfg.n_aps)], dtype=float
    )
    return origins


def place_nodes(cfg: TopologyCfg, rng: np.random.Generator) -> tuple[FloatArray, FloatArray]:
    """Draw AP and station positions (x, y, z) in metres."""
    s = cfg.ap_spacing_m
    origins = cell_origins(cfg)
    if cfg.ap_placement == "cell_center":
        ap_xy = origins + s / 2
    else:
        ap_xy = origins + rng.uniform(0.0, s, size=origins.shape)
    # Uniform over the union of equal-size cells: pick a cell uniformly, then a point inside it.
    cells = rng.integers(0, cfg.n_aps, size=cfg.n_stas)
    sta_xy = origins[cells] + rng.uniform(0.0, s, size=(cfg.n_stas, 2))
    ap = np.column_stack([ap_xy, np.full(cfg.n_aps, cfg.ap_height_m)])
    sta = np.column_stack([sta_xy, np.full(cfg.n_stas, cfg.sta_height_m)])
    return ap, sta


def associate(gain_db: FloatArray) -> IntArray:
    """Each station joins the AP with the highest gain (equal power at all APs)."""
    assoc: IntArray = np.argmax(gain_db, axis=0)
    return assoc


def _frozen(a: NDArray[np.generic]) -> NDArray[np.generic]:
    a = np.array(a)  # private copy
    a.flags.writeable = False
    return a


def build_topology(cfg: ExperimentCfg, index: int) -> Topology:
    """Snapshot ``index`` of an experiment; depends only on (cfg, seed, index)."""
    ap, sta = place_nodes(cfg.topology, topology_rng(cfg.seed, index, "placement"))
    gain = gain_db_matrix(
        ap, sta, cfg.phy, cfg.topology, topology_rng(cfg.seed, index, "shadowing")
    )
    return Topology(
        ap_xyz_m=_frozen(ap),  # type: ignore[arg-type]
        sta_xyz_m=_frozen(sta),  # type: ignore[arg-type]
        gain_db=_frozen(gain),  # type: ignore[arg-type]
        assoc=_frozen(associate(gain)),  # type: ignore[arg-type]
    )
