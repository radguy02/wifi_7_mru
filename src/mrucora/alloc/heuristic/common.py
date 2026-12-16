"""Quantities shared by the MRU-CoRA phases: servable stations, per-tone rates and demand."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from mrucora.alloc.model import ObjectiveKind, Problem

FloatArray = NDArray[np.float64]


def per_tone_rate_bps(problem: Problem) -> FloatArray:
    """Planning rate per data tone of each station, rho_n (b/s), shape (N,).

    Rates are proportional to data tones in the formulation (one MCS per station), so the ratio
    is read off the largest pattern.
    """
    k = int(np.argmax([p.data_tones for p in problem.patterns]))
    rho: FloatArray = problem.plan_rate_bps[:, k] / problem.patterns[k].data_tones
    return rho


def servable(problem: Problem) -> list[int]:
    """Stations with a positive rate on some pattern (the others can never be served)."""
    return [int(n) for n in np.flatnonzero(problem.effective_rate_bps.max(axis=1) > 0)]


def demand_tones(problem: Problem, kind: ObjectiveKind) -> FloatArray:
    """Demand d_n in data tones, used to order Phase 1 and size the Phase 2 blocks.

    - maxmin: 1 / rho_n, the tones station n needs per b/s of a common target rate, so blocks
      proportional to summed demand give every station about the same rate;
    - sum / pf: tones needed to empty the backlog in one TXOP, capped at the whole band (full
      buffer: the whole band for everyone).
    Unservable stations get demand 0.
    """
    rho = per_tone_rate_bps(problem)
    out = np.zeros(problem.n_stas)
    ok = rho > 0
    if kind == "maxmin":
        out[ok] = 1.0 / rho[ok]
    else:
        band = max(p.data_tones for p in problem.patterns)
        need = problem.backlog_bits[ok] / problem.txop_s / rho[ok]
        out[ok] = np.minimum(need, band)
    return out
