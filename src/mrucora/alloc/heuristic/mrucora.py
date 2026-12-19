"""MRU-CoRA: the three-phase heuristic (research plan, "Proposed algorithms").

Phase 1 colours the conflict graph (who may reuse), Phase 2 splits the band among colour classes
and cuts each (class, AP) block into RUs, Phase 3 merges leftover RUs into MRUs. Each phase is
timed separately.

``reuse`` selects how tone sharing between APs is planned: ``"aware"`` (default) rates a shared
pattern with the other sharers' interference, ``"naive"`` with interference-free rates (the first
version, an ablation), ``"off"`` forbids sharing (every reuse group is one station).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import networkx as nx

from mrucora.alloc.heuristic.common import demand_tones, servable
from mrucora.alloc.heuristic.phase1_coloring import colour_classes
from mrucora.alloc.heuristic.phase2_split_dp import Split, phase2
from mrucora.alloc.heuristic.phase3_merge import merge_leftovers
from mrucora.alloc.model import Allocation, ObjectiveKind, Problem
from mrucora.config import AllocCfg

Reuse = Literal["aware", "naive", "off"]


@dataclass(frozen=True)
class HeuristicResult:
    """Allocation plus diagnostics of one MRU-CoRA run."""

    allocation: Allocation
    phase_s: tuple[float, float, float]
    """Wall time of phases 1, 2 and 3 (s)."""
    n_classes: int
    n_merges: int

    @property
    def total_s(self) -> float:
        """Total run time (s)."""
        return sum(self.phase_s)


def solve_mrucora(
    problem: Problem,
    kind: ObjectiveKind,
    phase3: bool = True,
    split: Split = "packed",
    mru: bool = True,
    reuse: Reuse = "aware",
) -> HeuristicResult:
    """Run MRU-CoRA for objective ``kind``.

    ``mru=False`` restricts Phase 2 to single RUs; with ``phase3=False`` as well this is the
    Co-OFDMA-without-MRU baseline (PLAN 5.1). ``split="proportional"`` is the Phase 2 ablation.
    """
    t0 = time.perf_counter()
    stations = servable(problem)
    demand = demand_tones(problem, kind)
    groups = problem.topology.assoc.tolist() if split == "packed" else None
    graph = problem.conflict
    if reuse == "off":  # every pair of stations of different APs conflicts
        graph = nx.complete_graph(problem.n_stas)
    classes = colour_classes(graph, stations, {n: float(demand[n]) for n in stations}, groups)
    t1 = time.perf_counter()
    aware = reuse != "naive"
    assign, _ = phase2(problem, classes, demand, kind, split, mru, reuse_aware=aware)
    t2 = time.perf_counter()
    merges = 0
    if phase3:
        assign, merges = merge_leftovers(problem, assign, stations, kind, reuse_aware=aware)
    t3 = time.perf_counter()
    return HeuristicResult(
        allocation=Allocation.from_dict(assign),
        phase_s=(t1 - t0, t2 - t1, t3 - t2),
        n_classes=len(classes),
        n_merges=merges,
    )


def allocate(problem: Problem, cfg: AllocCfg) -> Allocation:
    """Common allocator interface."""
    return solve_mrucora(problem, cfg.objective).allocation
