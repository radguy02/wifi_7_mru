"""Registry of allocation schemes the runner can compare, by the names used in configs.

Each scheme returns an Allocation and a status string, and declares whether it coordinates the
APs every TXOP (then it pays the coordination overhead, RESEARCH_NOTES §8).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from mrucora.alloc.baselines import equal_split, greedy, no_mru, per_ap_mru
from mrucora.alloc.heuristic.mrucora import solve_mrucora
from mrucora.alloc.ilp import solve_ilp
from mrucora.alloc.model import Allocation, Problem
from mrucora.config import AllocCfg

Run = Callable[[Problem, AllocCfg], tuple[Allocation, str]]


@dataclass(frozen=True)
class Scheme:
    """One comparable scheme."""

    name: str
    run: Run
    coordinated: bool
    description: str


def _ilp(problem: Problem, cfg: AllocCfg) -> tuple[Allocation, str]:
    res = solve_ilp(problem, cfg)
    return res.allocation, res.status


def _heur(**kw: object) -> Run:
    def run(problem: Problem, cfg: AllocCfg) -> tuple[Allocation, str]:
        return solve_mrucora(problem, cfg.objective, **kw).allocation, "OK"  # type: ignore[arg-type]

    return run


def _baseline(module: object) -> Run:
    def run(problem: Problem, cfg: AllocCfg) -> tuple[Allocation, str]:
        return module.allocate(problem, cfg), "OK"  # type: ignore[attr-defined]

    return run


SCHEMES: dict[str, Scheme] = {
    s.name: s
    for s in (
        Scheme("ilp", _ilp, True, "exact ILP (CP-SAT), the optimum"),
        Scheme("mrucora", _heur(), True, "MRU-CoRA"),
        Scheme("mrucora_no_phase3", _heur(phase3=False), True, "ablation: no leftover merging"),
        Scheme(
            "mrucora_proportional",
            _heur(split="proportional"),
            True,
            "ablation: plan's first proportional band split",
        ),
        Scheme(
            "mrucora_naive_reuse",
            _heur(reuse="naive"),
            True,
            "ablation: shared tones planned with interference-free rates",
        ),
        Scheme("mrucora_no_reuse", _heur(reuse="off"), True, "ablation: no tone sharing"),
        Scheme(no_mru.NAME, _baseline(no_mru), no_mru.COORDINATED, "Co-OFDMA without MRU"),
        Scheme(
            per_ap_mru.NAME,
            _baseline(per_ap_mru),
            per_ap_mru.COORDINATED,
            "per-AP MRU, fixed equal split",
        ),
        Scheme(
            equal_split.NAME,
            _baseline(equal_split),
            equal_split.COORDINATED,
            "equal split, equal RU sizes",
        ),
        Scheme(greedy.NAME, _baseline(greedy), greedy.COORDINATED, "greedy (DQN paper)"),
    )
}


def get_scheme(name: str) -> Scheme:
    """Scheme by config name; KeyError lists the known names."""
    if name not in SCHEMES:
        raise KeyError(f"unknown scheme {name!r}; known: {sorted(SCHEMES)}")
    return SCHEMES[name]
