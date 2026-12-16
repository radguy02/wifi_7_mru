"""PLAN 5.1: coordinated OFDMA without MRUs.

Exactly MRU-CoRA (same reuse groups, same packed band split, same coordination) with the pattern
menu restricted to single RUs and Phase 3 (MRU merging) disabled, so the difference to MRU-CoRA is
the gain from MRUs alone.
"""

from __future__ import annotations

from mrucora.alloc.heuristic.mrucora import solve_mrucora
from mrucora.alloc.model import Allocation, Problem
from mrucora.config import AllocCfg

NAME = "co_ofdma_no_mru"
COORDINATED = True


def allocate(problem: Problem, cfg: AllocCfg) -> Allocation:
    """Common allocator interface."""
    return solve_mrucora(problem, cfg.objective, phase3=False, mru=False).allocation
