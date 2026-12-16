"""802.11be MCS table and PHY rate.

Modulation and code rate per MCS: IEEE Std 802.11be-2024, EHT-MCS 0-13 (BPSK 1/2 ... 4096-QAM 5/6).
OFDM symbol: 12.8 us data + 0.8 us guard interval = 13.6 us (IEEE Std 802.11be-2024, Clause 36).

SINR thresholds are not standard data: they are config values with a cited source
(``PhyCfg.mcs_min_sinr_db``) and are always passed in explicitly. The project derives them from the
receiver minimum input sensitivity of Table 36-67 (see :func:`sinr_thresholds_from_sensitivity`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import log10

import numpy as np
from numpy.typing import NDArray

SYMBOL_DATA_US = 12.8
GUARD_INTERVAL_US = 0.8
SYMBOL_US = SYMBOL_DATA_US + GUARD_INTERVAL_US  # 13.6 us


@dataclass(frozen=True)
class McsEntry:
    """One EHT-MCS: modulation name, coded bits per subcarrier per stream, and code rate."""

    index: int
    modulation: str
    bits_per_symbol: int
    code_rate: Fraction


MCS_TABLE: tuple[McsEntry, ...] = (
    McsEntry(0, "BPSK", 1, Fraction(1, 2)),
    McsEntry(1, "QPSK", 2, Fraction(1, 2)),
    McsEntry(2, "QPSK", 2, Fraction(3, 4)),
    McsEntry(3, "16-QAM", 4, Fraction(1, 2)),
    McsEntry(4, "16-QAM", 4, Fraction(3, 4)),
    McsEntry(5, "64-QAM", 6, Fraction(2, 3)),
    McsEntry(6, "64-QAM", 6, Fraction(3, 4)),
    McsEntry(7, "64-QAM", 6, Fraction(5, 6)),
    McsEntry(8, "256-QAM", 8, Fraction(3, 4)),
    McsEntry(9, "256-QAM", 8, Fraction(5, 6)),
    McsEntry(10, "1024-QAM", 10, Fraction(3, 4)),
    McsEntry(11, "1024-QAM", 10, Fraction(5, 6)),
    McsEntry(12, "4096-QAM", 12, Fraction(3, 4)),
    McsEntry(13, "4096-QAM", 12, Fraction(5, 6)),
)


THERMAL_NOISE_DBM_PER_HZ = -174.0
"""Thermal noise power spectral density at room temperature (kT)."""

RX_SENSITIVITY_DBM: dict[int, tuple[float, ...]] = {
    20: (-82, -79, -77, -74, -70, -66, -65, -64, -59, -57, -54, -52, -49, -46),
    40: (-79, -76, -74, -71, -67, -63, -62, -61, -56, -54, -51, -49, -46, -43),
    80: (-76, -73, -71, -68, -64, -60, -59, -58, -53, -51, -48, -46, -43, -40),
    160: (-73, -70, -68, -65, -61, -57, -56, -55, -50, -48, -45, -43, -40, -37),
    320: (-70, -67, -65, -62, -58, -54, -53, -52, -47, -45, -42, -40, -37, -34),
}
"""Receiver minimum input level sensitivity (dBm) for EHT-MCS 0-13 per PPDU bandwidth (MHz),
IEEE Std 802.11be-2024 Table 36-67 (36.3.21.2). EHT-MCS 14/15 (DCM) are not used here."""


def noise_power_dbm(bandwidth_hz: float, noise_figure_db: float) -> float:
    """Thermal noise power over a bandwidth: -174 dBm/Hz + 10 log10(B) + NF."""
    return THERMAL_NOISE_DBM_PER_HZ + 10 * log10(bandwidth_hz) + noise_figure_db


def sinr_thresholds_from_sensitivity(noise_figure_db: float) -> tuple[float, ...]:
    """Minimum SINR per MCS = Table 36-67 sensitivity minus the receiver noise floor (dB).

    Uses the 20 MHz column; every bandwidth doubling adds 3 dB to both the sensitivity and the
    noise power, so the result does not depend on the bandwidth (see tests). Rounded to 0.01 dB.
    """
    noise = noise_power_dbm(20e6, noise_figure_db)
    return tuple(round(s - noise, 2) for s in RX_SENSITIVITY_DBM[20])


def _check_thresholds(thresholds_db: Sequence[float]) -> None:
    if len(thresholds_db) != len(MCS_TABLE):
        raise ValueError(f"need {len(MCS_TABLE)} SINR thresholds, got {len(thresholds_db)}")


def best_mcs(sinr_db: float, thresholds_db: Sequence[float]) -> int | None:
    """Highest MCS whose minimum SINR is met (SINR >= threshold); None if even MCS 0 fails."""
    _check_thresholds(thresholds_db)
    idx = int(np.searchsorted(np.asarray(thresholds_db), sinr_db, side="right")) - 1
    return idx if idx >= 0 else None


def best_mcs_array(
    sinr_db: NDArray[np.float64], thresholds_db: Sequence[float]
) -> NDArray[np.int_]:
    """Vectorised :func:`best_mcs`; -1 marks entries below the MCS 0 threshold."""
    _check_thresholds(thresholds_db)
    return np.searchsorted(np.asarray(thresholds_db), sinr_db, side="right") - 1


def info_bits_per_tone(
    sinr_db: NDArray[np.float64], thresholds_db: Sequence[float]
) -> NDArray[np.float64]:
    """Information bits per data tone per OFDM symbol per stream at the best MCS (0 if none)."""
    mcs = best_mcs_array(np.asarray(sinr_db, dtype=float), thresholds_db)
    bits = np.array([float(e.bits_per_symbol * e.code_rate) for e in MCS_TABLE])
    out: NDArray[np.float64] = np.where(mcs >= 0, bits[np.clip(mcs, 0, None)], 0.0)
    return out


def rate_bps(data_tones: int, mcs: int, nss: int) -> float:
    """PHY rate = data_tones * bits/symbol * code rate * Nss / 13.6 us."""
    if data_tones <= 0 or nss < 1:
        raise ValueError("data_tones must be > 0 and nss >= 1")
    if not 0 <= mcs < len(MCS_TABLE):
        raise ValueError(f"mcs must be in 0..{len(MCS_TABLE) - 1}, got {mcs}")
    entry = MCS_TABLE[mcs]
    bits_per_ofdm_symbol = data_tones * entry.bits_per_symbol * entry.code_rate * nss
    return float(bits_per_ofdm_symbol) / (SYMBOL_US * 1e-6)


def rate_from_sinr_bps(
    data_tones: int, sinr_db: float, thresholds_db: Sequence[float], nss: int
) -> float:
    """Rate at the best MCS for ``sinr_db``; 0 when the SINR is below the MCS 0 threshold."""
    mcs = best_mcs(sinr_db, thresholds_db)
    return 0.0 if mcs is None else rate_bps(data_tones, mcs, nss)
