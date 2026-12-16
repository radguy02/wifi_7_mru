"""TGax indoor path loss, log-normal shadowing, and SINR.

Path loss, IEEE 802.11-14/0980r16 (TGax simulation scenarios), Scenarios 1 and 2:

    PL(d) = 40.05 + 20 log10(fc/2.4) + 20 log10(min(d, d_BP)) + (d > d_BP) 35 log10(d/d_BP)
            + L_wall * W                              [dB],  d = max(3D distance, 1 m), fc in GHz

with d_BP = 5 m and L_wall = 5 dB (residential) or d_BP = 10 m and L_wall = 7 dB (enterprise);
W counts walls crossed in x plus walls crossed in y. Shadowing: log-normal, sigma = 5 dB, iid per
link. The residential floor term 18.3 F^((F+2)/(F+1)-0.46) is not used: all nodes share one floor.

Power model: each AP spreads its transmit power evenly over the whole channel (constant power
spectral density), so a station's SINR is the same on every RU or MRU, and noise is taken over the
full channel bandwidth. This matches how the MCS thresholds are derived from the receiver
sensitivity of IEEE Std 802.11be-2024 Table 36-67 (see ``phy/mcs.py``).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

from mrucora.config import PhyCfg, TopologyCfg

PL_REF_DB = 40.05
"""Path loss at 1 m and 2.4 GHz, TGax (IEEE 802.11-14/0980r16)."""
PL_REF_FREQ_GHZ = 2.4
PL_SLOPE_NEAR_DB = 20.0
"""20 log10(d) up to the breakpoint (free-space slope)."""
PL_SLOPE_FAR_DB = 35.0
"""35 log10(d / d_BP) beyond the breakpoint."""
PL_MIN_DISTANCE_M = 1.0

FloatArray = NDArray[np.float64]


def pathloss_db(
    d_m: FloatArray | float,
    fc_ghz: float,
    breakpoint_m: float,
    walls: NDArray[np.int_] | int = 0,
    wall_loss_db: float = 0.0,
) -> FloatArray:
    """TGax indoor path loss in dB (no shadowing)."""
    d = np.maximum(np.asarray(d_m, dtype=float), PL_MIN_DISTANCE_M)
    near = PL_SLOPE_NEAR_DB * np.log10(np.minimum(d, breakpoint_m))
    far = np.where(d > breakpoint_m, PL_SLOPE_FAR_DB * np.log10(d / breakpoint_m), 0.0)
    freq = 20.0 * np.log10(fc_ghz / PL_REF_FREQ_GHZ)
    pl: FloatArray = PL_REF_DB + freq + near + far + wall_loss_db * np.asarray(walls)
    return pl


def walls_between(a_xy: FloatArray, b_xy: FloatArray, wall_spacing_m: float) -> NDArray[np.int_]:
    """Walls crossed in x plus walls crossed in y, for walls every ``wall_spacing_m`` metres.

    ``a_xy`` has shape (M, 2) and ``b_xy`` shape (N, 2); the result has shape (M, N).
    """
    ca = np.floor(a_xy / wall_spacing_m).astype(int)
    cb = np.floor(b_xy / wall_spacing_m).astype(int)
    diff: NDArray[np.int_] = np.abs(ca[:, None, :] - cb[None, :, :]).sum(axis=2)
    return diff


def gain_db_matrix(
    ap_xyz_m: FloatArray,
    sta_xyz_m: FloatArray,
    phy: PhyCfg,
    topo: TopologyCfg,
    rng: np.random.Generator,
) -> FloatArray:
    """Gain in dB (minus path loss and shadowing) of every AP-station link, shape (M, N)."""
    d = np.linalg.norm(ap_xyz_m[:, None, :] - sta_xyz_m[None, :, :], axis=2)
    walls = walls_between(ap_xyz_m[:, :2], sta_xyz_m[:, :2], topo.wall_spacing_m)
    pl = pathloss_db(d, phy.carrier_freq_ghz, topo.breakpoint_m, walls, topo.wall_loss_db)
    shadow = rng.normal(0.0, topo.shadowing_sigma_db, size=pl.shape)
    gain: FloatArray = -(pl + shadow)
    return gain


def dbm_to_mw(p_dbm: FloatArray | float) -> FloatArray:
    """dBm to milliwatts."""
    mw: FloatArray = np.power(10.0, np.asarray(p_dbm, dtype=float) / 10.0)
    return mw


def sinr_db(
    rx_dbm: FloatArray, serving: int, interferers: Iterable[int], noise_dbm: float
) -> float:
    """SINR at one station: own AP's received power over noise plus the listed APs' power.

    ``rx_dbm[m]`` is the power the station receives from AP ``m`` over the channel.
    """
    interference = sum(float(dbm_to_mw(rx_dbm[j])) for j in interferers if j != serving)
    signal = float(dbm_to_mw(rx_dbm[serving]))
    return 10.0 * float(np.log10(signal / (float(dbm_to_mw(noise_dbm)) + interference)))
