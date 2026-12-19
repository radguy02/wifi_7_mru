"""MRU-CoRA Phase 3: merge leftover RUs into stations' patterns (this is where MRUs appear).

A leftover RU r is free for station n when no other station of n's AP uses its units (C2) and no
station in conflict with n uses them (C3); stations of other APs without a conflict edge may keep
reusing them. A merge replaces n's pattern k by the pattern in K covering exactly k and r
(``PatternSet.is_valid_union``: an MRU such as 484+242, or a larger RU such as 242+242 -> 484).
An unserved station may take a free RU directly.

Which merge is applied:
- sum / pf: the one with the largest gain w_n (r~(k + r) - r~(k)), as in the research plan;
- maxmin: the best merge (largest rate increase) of the lowest-rate station that has one. Under
  max-min only the worst stations matter, so leftovers go to them first.
Every merge raises one station's rate and leaves all others unchanged, so no objective ever
decreases. Repeats until no merge has a positive gain.

Reuse-aware (``reuse_aware=True``, the default): a leftover RU must be used by no other station at
all, so a merge never creates new sharing, and rates count the interference of the APs already
sharing the station's pattern (``ReuseRates``); the merged pattern keeps exactly those
interferers. ``reuse_aware=False`` is the first version described above (naive reuse ablation).
Without reuse both give the same result.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from mrucora.alloc.heuristic.common import ReuseRates
from mrucora.alloc.model import ObjectiveKind, Problem, interferer_aps

GAIN_TOL_BPS = 1e-9


def merge_leftovers(
    problem: Problem,
    assign: dict[int, int],
    stations: Sequence[int],
    kind: ObjectiveKind,
    within: frozenset[int] | None = None,
    reuse_aware: bool = True,
) -> tuple[dict[int, int], int]:
    """Phase 3; returns (new {station: pattern id}, number of merges applied).

    ``within`` restricts leftovers to those units (per-AP baselines); default: the whole band.
    """
    patterns = problem.patterns
    eff = problem.effective_rate_bps
    w = problem.weights if kind == "pf" else np.ones(problem.n_stas)
    assoc = problem.topology.assoc
    conflict = problem.conflict
    rus = [p for p in patterns if p.kind == "RU" and (within is None or p.units <= within)]
    assign = dict(assign)
    merges = 0
    rr = ReuseRates(problem)

    def sharers(n: int) -> frozenset[int]:
        """APs transmitting on n's units (only counted when planning reuse-aware)."""
        return interferer_aps(problem, assign, n) if reuse_aware and n in assign else frozenset()

    def rate_on(n: int, k: int, aps: frozenset[int]) -> float:
        return rr.rate(n, patterns[k].data_tones, aps) if aps else float(eff[n, k])

    def rate(n: int) -> float:
        return rate_on(n, assign[n], sharers(n)) if n in assign else 0.0

    def best_move(n: int) -> tuple[float, int] | None:
        """(gain in b/s, new pattern id) of the best merge for station n."""
        own = patterns[assign[n]].units if n in assign else frozenset()
        blocked: set[int] = set()
        for j, k in assign.items():
            if j != n and (reuse_aware or assoc[j] == assoc[n] or conflict.has_edge(n, j)):
                blocked |= patterns[k].units
        aps = sharers(n)
        best: tuple[float, int] | None = None
        for r in rus:
            if not r.units.isdisjoint(blocked) or not r.units.isdisjoint(own):
                continue
            new = patterns.is_valid_union(patterns[assign[n]], r) if n in assign else r
            if new is None:
                continue
            gain = rate_on(n, new.id, aps) - rate(n)
            if gain > GAIN_TOL_BPS and (best is None or gain > best[0]):
                best = (gain, new.id)
        return best

    while True:
        chosen: tuple[int, int] | None = None
        if kind == "maxmin":
            for n in sorted(stations, key=lambda v: (rate(v), v)):
                move = best_move(n)
                if move is not None:
                    chosen = (n, move[1])
                    break
        else:
            best_gain = 0.0
            for n in stations:
                move = best_move(n)
                if move is not None and w[n] * move[0] > best_gain:
                    best_gain, chosen = w[n] * move[0], (n, move[1])
        if chosen is None:
            return assign, merges
        assign[chosen[0]] = chosen[1]
        merges += 1
