"""Per-allocation metrics (PLAN 6.1). All throughputs use the realized SINR (decision in
RESEARCH_NOTES §8) and, for schemes that coordinate every TXOP, the coordination overhead
(RESEARCH_NOTES §8): achieved throughput = realized rate x (T_TXOP - o) / T_TXOP.

- ``min_mbps``: worst station (the objective); every station counts, unserved ones as 0.
- ``total_mbps``: aggregate throughput.
- ``mean_mbps``: average per station = total / N (user decision: unserved stations count as 0).
- ``jain``: Jain's fairness index (sum x)^2 / (N sum x^2) over all N stations; NaN if all are 0.
- ``spectrum_util``: data tones of all assigned patterns / data tones of the whole band. Tones a
  pattern reuses are counted once per AP that uses them, so with reuse it can exceed 1.
- ``occupancy``: share of 26-tone units used by at least one station (at most 1).
- ``plan_min_mbps`` / ``plan_total_mbps``: the same at planning rates without overhead, i.e. the
  formulation objective the allocators optimise (used for the gap to the ILP).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from mrucora.alloc.model import Allocation, Problem, realized_rates_bps, station_rates_bps

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Metrics:
    """Metrics of one allocation (see module docstring)."""

    min_mbps: float
    total_mbps: float
    mean_mbps: float
    jain: float
    spectrum_util: float
    occupancy: float
    n_served: int
    plan_min_mbps: float
    plan_total_mbps: float

    def as_dict(self) -> dict[str, float | int]:
        """Plain dict for CSV rows."""
        return asdict(self)


def overhead_factor(txop_s: float, overhead_ms: float, coordinated: bool) -> float:
    """Share of the TXOP left for data: (T - o) / T for coordinated schemes, else 1."""
    if not coordinated:
        return 1.0
    return (txop_s - overhead_ms * 1e-3) / txop_s


def jain_index(x: FloatArray) -> float:
    """Jain's fairness index over all entries; NaN when every entry is 0."""
    total = float(np.sum(x))
    if total <= 0:
        return float("nan")
    return total**2 / (len(x) * float(np.sum(np.square(x))))


def spectrum_utilization(problem: Problem, alloc: Allocation) -> float:
    """Data tones of all assigned patterns (reuse counted per AP) / data tones of the band."""
    band = max(p.data_tones for p in problem.patterns)
    return sum(problem.patterns[k].data_tones for _, k in alloc.pairs) / band


def occupancy(problem: Problem, alloc: Allocation) -> float:
    """Share of 26-tone units used by at least one station."""
    used = frozenset().union(*(problem.patterns[k].units for _, k in alloc.pairs))
    return len(used) / problem.patterns.n_units


def compute_metrics(
    problem: Problem, alloc: Allocation, coordinated: bool, overhead_ms: float
) -> Metrics:
    """All metrics of one allocation."""
    factor = overhead_factor(problem.txop_s, overhead_ms, coordinated)
    thr = realized_rates_bps(problem, alloc) * factor / 1e6
    plan = station_rates_bps(problem, alloc) / 1e6
    return Metrics(
        min_mbps=float(np.min(thr)),
        total_mbps=float(np.sum(thr)),
        mean_mbps=float(np.mean(thr)),
        jain=jain_index(thr),
        spectrum_util=spectrum_utilization(problem, alloc),
        occupancy=occupancy(problem, alloc),
        n_served=len(alloc.pairs),
        plan_min_mbps=float(np.min(plan)),
        plan_total_mbps=float(np.sum(plan)),
    )
