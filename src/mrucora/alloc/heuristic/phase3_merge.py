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
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from mrucora.alloc.model import ObjectiveKind, Problem

GAIN_TOL_BPS = 1e-9


def merge_leftovers(
    problem: Problem,
    assign: dict[int, int],
    stations: Sequence[int],
    kind: ObjectiveKind,
    within: frozenset[int] | None = None,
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

    def rate(n: int) -> float:
        return float(eff[n, assign[n]]) if n in assign else 0.0

    def best_move(n: int) -> tuple[float, int] | None:
        """(gain in b/s, new pattern id) of the best merge for station n."""
        own = patterns[assign[n]].units if n in assign else frozenset()
        blocked: set[int] = set()
        for j, k in assign.items():
            if j != n and (assoc[j] == assoc[n] or conflict.has_edge(n, j)):
                blocked |= patterns[k].units
        best: tuple[float, int] | None = None
        for r in rus:
            if not r.units.isdisjoint(blocked) or not r.units.isdisjoint(own):
                continue
            new = patterns.is_valid_union(patterns[assign[n]], r) if n in assign else r
            if new is None:
                continue
            gain = float(eff[n, new.id]) - rate(n)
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
