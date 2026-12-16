"""Summary statistics over topologies, shared by the summary tool and the paper figures/tables.

Means carry 95 % confidence intervals from the normal approximation (1.96 standard errors; every
experiment point has 200 topologies). Gains are paired: every scheme sees the same topologies, so a
gain is the mean of per-topology differences, and the relative gain is that mean divided by the
reference scheme's mean.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

Z95 = 1.96
"""Two-sided 95 % normal quantile."""

TIE = 1e-9
"""Differences within this (Mb/s) count as equal."""


def mean_ci(x: pd.Series | np.ndarray) -> tuple[float, float]:
    """(mean, half-width of the 95 % confidence interval); NaN values are dropped."""
    v = pd.Series(x, dtype=float).dropna().to_numpy()
    if len(v) == 0:
        return math.nan, math.nan
    half = Z95 * float(np.std(v, ddof=1)) / math.sqrt(len(v)) if len(v) > 1 else math.nan
    return float(np.mean(v)), half


@dataclass(frozen=True)
class PairedGain:
    """Paired comparison of scheme a against reference b on the same topologies."""

    n: int
    diff: float
    """Mean of per-topology differences a - b."""
    diff_half: float
    """Half-width of its 95 % confidence interval."""
    ref_mean: float
    """Mean of b."""
    better: int
    equal: int
    worse: int

    @property
    def rel_pct(self) -> float:
        """Mean difference relative to the reference mean, in %."""
        return 100 * self.diff / self.ref_mean if self.ref_mean > 0 else math.nan

    @property
    def rel_half_pct(self) -> float:
        return 100 * self.diff_half / self.ref_mean if self.ref_mean > 0 else math.nan


def paired_gain(a: pd.Series, b: pd.Series) -> PairedGain:
    """Compare two series indexed by topology (only topologies present in both are used)."""
    a, b = a.align(b, join="inner")
    d = (a - b).dropna()
    diff, half = mean_ci(d)
    return PairedGain(
        n=len(d),
        diff=diff,
        diff_half=half,
        ref_mean=float(b.loc[d.index].mean()),
        better=int((d > TIE).sum()),
        equal=int((d.abs() <= TIE).sum()),
        worse=int((d < -TIE).sum()),
    )
