"""Exact ILP for MRU-aware coordinated OFDMA (research plan, Problem formulation), OR-Tools CP-SAT.

    x[n,k] in {0,1}: station n served on pattern k
    (C1)  sum_k x[n,k] <= 1                                         for all n
    (C2)  sum_{n in N_m} sum_{k contains u} x[n,k] <= 1             for all APs m, units u
    (C3)  sum_{k contains u} x[i,k] + sum_{k contains u} x[j,k] <= 1  for all (i,j) in E, units u
    (C4)  sum_k r~[n,k] x[n,k] >= R_min[n]                         for QoS stations (optional)
    objective: max sum_n w_n sum_k r~[n,k] x[n,k]   or   max t  s.t.  sum_k r~[n,k] x[n,k] >= t

CP-SAT needs integer coefficients, so rates are scaled to integer kb/s (``RATE_SCALE_BPS``); the
returned objective is recomputed exactly from the allocation in b/s. Variables x[n,k] with
r~[n,k] = 0 are omitted: such a pattern adds nothing to any objective or to C4, so the optimum is
unchanged.

Solution method for max-min. Maximising t directly gives CP-SAT a very weak bound (N = 16 at
80 MHz was not proven optimal in 60 s). The optimal t is one of the finitely many values r~[n,k],
and "every station gets at least t" is monotone in t, so we bisect over those values; each step is
a pure feasibility problem with x[n,k] restricted to r~[n,k] >= t and sum_k x[n,k] = 1. This
solves exactly the same max-min problem. Among max-min optimal allocations we then return one of
maximum sum rate (a second solve with every station held at >= t*), so no spectrum is left idle
needlessly.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from ortools.sat.python import cp_model

from mrucora.alloc.model import Allocation, ObjectiveKind, Problem, objective
from mrucora.config import AllocCfg

log = logging.getLogger(__name__)

RATE_SCALE_BPS = 1_000.0
"""Rates enter CP-SAT in units of 1 kb/s (rounded down, so the model never overstates a rate)."""
WEIGHT_SCALE = 1_000
"""Weights (PF) are scaled to integers with this resolution."""


@dataclass(frozen=True)
class IlpResult:
    """Solution of one ILP solve."""

    allocation: Allocation
    status: str
    """CP-SAT status name: OPTIMAL, FEASIBLE, INFEASIBLE, MODEL_INVALID or UNKNOWN."""
    objective_bps: float
    """Objective of ``allocation`` recomputed exactly (b/s)."""
    bound_bps: float
    """Best proven upper bound on the scaled model (b/s)."""
    solve_time_s: float
    n_vars: int
    n_constraints: int

    @property
    def gap(self) -> float:
        """Relative gap between bound and objective (0 when proven optimal)."""
        if self.status == "OPTIMAL":
            return 0.0
        return (self.bound_bps - self.objective_bps) / max(self.bound_bps, 1e-12)


def _scaled_rates(problem: Problem) -> np.ndarray:
    return np.floor(problem.effective_rate_bps / RATE_SCALE_BPS).astype(np.int64)


def _qos_floor(problem: Problem) -> np.ndarray:
    if problem.qos_min_bps is None:
        return np.zeros(problem.n_stas, dtype=np.int64)
    return np.ceil(problem.qos_min_bps / RATE_SCALE_BPS).astype(np.int64)


@dataclass
class _Model:
    model: cp_model.CpModel
    x: dict[tuple[int, int], cp_model.IntVar]
    served: dict[int, cp_model.LinearExprT] = field(default_factory=dict)
    trivially_infeasible: bool = False


def _build(
    problem: Problem, rate: np.ndarray, floor: np.ndarray, minimal_only: bool = False
) -> _Model:
    """C1-C3 plus per-station floors: a station with floor f > 0 must get a pattern with r >= f.

    With ``minimal_only`` (feasibility checks only), each station keeps just its inclusion-minimal
    allowed patterns: if a solution uses k, any allowed k' inside k frees units and keeps C2/C3, so
    feasibility is unchanged.
    """
    model = cp_model.CpModel()
    n_sta, n_pat = problem.n_stas, problem.n_patterns
    patterns = problem.patterns
    x: dict[tuple[int, int], cp_model.IntVar] = {}
    for n in range(n_sta):
        allowed = [k for k in range(n_pat) if rate[n, k] > 0 and rate[n, k] >= floor[n]]
        if minimal_only:
            sets = [patterns[k].units for k in allowed]
            pairs = zip(allowed, sets, strict=True)
            allowed = [k for k, s in pairs if not any(o < s for o in sets)]
        for k in allowed:
            x[n, k] = model.new_bool_var(f"x_{n}_{k}")
    built = _Model(model, x)

    by_unit: dict[tuple[int, int], list[cp_model.IntVar]] = {}
    for (n, k), var in x.items():
        for u in patterns[k].units:
            by_unit.setdefault((n, u), []).append(var)
    per_station = {n: [x[n, k] for k in range(n_pat) if (n, k) in x] for n in range(n_sta)}

    # C1 (and "must be served" for stations with a floor: C4 or max-min threshold)
    for n, vs in per_station.items():
        if floor[n] > 0:
            if not vs:
                built.trivially_infeasible = True
                return built
            model.add_exactly_one(vs)
        elif len(vs) > 1:
            model.add_at_most_one(vs)
    # C2
    assoc = problem.topology.assoc
    for m in range(problem.topology.n_aps):
        members = [int(n) for n in np.flatnonzero(assoc == m)]
        for u in range(patterns.n_units):
            vs = [v for n in members for v in by_unit.get((n, u), [])]
            if len(vs) > 1:
                model.add_at_most_one(vs)
    # C3
    for i, j in problem.conflict.edges:
        for u in range(patterns.n_units):
            vs = by_unit.get((i, u), []) + by_unit.get((j, u), [])
            if len(vs) > 1:
                model.add_at_most_one(vs)
    built.served = {
        n: sum(int(rate[n, k]) * x[n, k] for k in range(n_pat) if (n, k) in x) for n in range(n_sta)
    }
    return built


def _solve(built: _Model, seconds: float, workers: int) -> tuple[Any, cp_model.CpSolver]:
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(seconds, 0.01)
    solver.parameters.num_workers = workers
    # Full LP relaxation: proves infeasible max-min thresholds in ms instead of seconds with one
    # worker (an instance of the since-removed residential scenario: 0.01 s vs 2-15 s).
    # A search setting only; optima are unchanged.
    solver.parameters.linearization_level = 2
    if built.trivially_infeasible:
        return cp_model.INFEASIBLE, solver
    return solver.solve(built.model), solver


def _weighted_sum(problem: Problem, built: _Model, kind: ObjectiveKind) -> None:
    w = problem.weights if kind == "pf" else np.ones(problem.n_stas)
    w_int = np.round(w * WEIGHT_SCALE).astype(np.int64)
    built.model.maximize(sum(int(w_int[n]) * built.served[n] for n in range(problem.n_stas)))


def _extract(built: _Model, solver: cp_model.CpSolver) -> Allocation:
    return Allocation.from_dict(
        {n: k for (n, k), var in built.x.items() if solver.boolean_value(var)}
    )


def _solve_sum(problem: Problem, cfg: AllocCfg, kind: ObjectiveKind, t0: float) -> IlpResult:
    rate = _scaled_rates(problem)
    built = _build(problem, rate, _qos_floor(problem))
    if not built.trivially_infeasible:
        _weighted_sum(problem, built, kind)
    status, solver = _solve(built, cfg.ilp_time_limit_s, cfg.ilp_workers)
    feasible = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    alloc = _extract(built, solver) if feasible else Allocation(())
    scale = RATE_SCALE_BPS / WEIGHT_SCALE
    return IlpResult(
        allocation=alloc,
        status=solver.status_name(status) if not built.trivially_infeasible else "INFEASIBLE",
        objective_bps=objective(problem, alloc, kind) if feasible else float("nan"),
        bound_bps=solver.best_objective_bound * scale if feasible else float("nan"),
        solve_time_s=time.perf_counter() - t0,
        n_vars=len(built.x),
        n_constraints=len(built.model.proto.constraints),
    )


def _solve_maxmin(problem: Problem, cfg: AllocCfg, t0: float) -> IlpResult:
    rate = _scaled_rates(problem)
    qos = _qos_floor(problem)
    deadline = t0 + cfg.ilp_time_limit_s
    candidates = np.unique(rate[rate > 0])
    candidates = candidates[candidates >= qos.max(initial=0)]

    def feasible_at(t: int) -> int:
        built = _build(problem, rate, np.maximum(qos, t), minimal_only=True)
        status, _ = _solve(built, deadline - time.perf_counter(), cfg.ilp_workers)
        return int(status)

    # Bisection for the largest candidate t at which every station can get >= t.
    lo, hi = -1, len(candidates)  # candidates[lo] feasible (lo = -1: t* = 0), candidates[hi] not
    decisive = True
    while hi - lo > 1:
        mid = (lo + hi) // 2
        status = feasible_at(int(candidates[mid]))
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            lo = mid
        elif status == cp_model.INFEASIBLE:
            hi = mid
        else:  # time limit hit: stop with the best proven value
            decisive = False
            hi = mid
            break
    t_star = int(candidates[lo]) if lo >= 0 else 0

    # Tie-break: among allocations with min >= t*, maximise the sum rate.
    floor = np.maximum(qos, t_star) if t_star > 0 else qos
    built = _build(problem, rate, floor)
    if not built.trivially_infeasible:
        _weighted_sum(problem, built, "sum")
    status, solver = _solve(built, max(deadline - time.perf_counter(), 1.0), cfg.ilp_workers)
    feasible = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    alloc = _extract(built, solver) if feasible else Allocation(())
    if not feasible:
        name = "INFEASIBLE" if status == cp_model.INFEASIBLE else "UNKNOWN"
    else:
        name = "OPTIMAL" if decisive else "FEASIBLE"
    bound = t_star if decisive else int(candidates[hi]) if hi < len(candidates) else t_star
    return IlpResult(
        allocation=alloc,
        status=name,
        objective_bps=objective(problem, alloc, "maxmin") if feasible else float("nan"),
        bound_bps=bound * RATE_SCALE_BPS,
        solve_time_s=time.perf_counter() - t0,
        n_vars=len(built.x),
        n_constraints=len(built.model.proto.constraints),
    )


def solve_ilp(problem: Problem, cfg: AllocCfg, kind: ObjectiveKind | None = None) -> IlpResult:
    """Solve the ILP for ``kind`` (default ``cfg.objective``) within ``cfg.ilp_time_limit_s``."""
    kind = kind or cfg.objective
    t0 = time.perf_counter()
    if kind == "maxmin":
        result = _solve_maxmin(problem, cfg, t0)
    else:
        result = _solve_sum(problem, cfg, kind, t0)
    log.info(
        "ILP %s: %s obj=%.4g bound=%.4g in %.2fs (%d vars)",
        *(kind, result.status, result.objective_bps, result.bound_bps),
        *(result.solve_time_s, result.n_vars),
    )
    return result


def allocate(problem: Problem, cfg: AllocCfg) -> Allocation:
    """Common allocator interface: the ILP's best allocation within the time limit."""
    return solve_ilp(problem, cfg).allocation
