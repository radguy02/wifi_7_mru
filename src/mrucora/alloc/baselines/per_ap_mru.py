"""PLAN 5.2: per-AP MRU allocation without coordination.

The band is split equally among the APs in advance (``equal_ap_blocks``), and there is no reuse.
Each AP then allocates RUs and MRUs to its own stations inside its block, alone, with the same
engine as MRU-CoRA (packed split with the MRU menu, then leftover merges) and the same objective.
The only differences to MRU-CoRA are therefore the coordination itself: a demand-aware split of
the band among APs and reuse between compatible stations.
"""

from __future__ import annotations

from mrucora.alloc.baselines.blocks import equal_ap_blocks, stations_of
from mrucora.alloc.heuristic.common import servable
from mrucora.alloc.heuristic.phase2_split_dp import packed_split
from mrucora.alloc.heuristic.phase3_merge import merge_leftovers
from mrucora.alloc.model import Allocation, Problem
from mrucora.config import AllocCfg

NAME = "per_ap_mru"
COORDINATED = False


def allocate(problem: Problem, cfg: AllocCfg) -> Allocation:
    """Common allocator interface."""
    ok = set(servable(problem))
    assign: dict[int, int] = {}
    for ap, block in enumerate(equal_ap_blocks(problem)):
        sts = [n for n in stations_of(problem, ap) if n in ok]
        if not sts:
            continue
        mine, _ = packed_split(problem, [[n] for n in sts], cfg.objective, within=block)
        mine, _ = merge_leftovers(problem, mine, sts, cfg.objective, within=block)
        assign.update(mine)
    return Allocation.from_dict(assign)
