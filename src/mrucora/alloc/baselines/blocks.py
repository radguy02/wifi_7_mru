"""Static equal band split among APs, shared by the uncoordinated baselines (PLAN 5.2, 5.3)."""

from __future__ import annotations

from mrucora.alloc.model import Problem


def equal_ap_blocks(problem: Problem) -> list[frozenset[int]]:
    """Contiguous blocks of 26-tone units, one per AP, as equal as possible (first APs get +1).

    With M = 4 at 80 MHz each AP gets exactly one 20 MHz channel (9 units). The split is fixed in
    advance, so no per-TXOP coordination (and no coordination overhead) is needed.
    """
    n_units, m = problem.patterns.n_units, problem.topology.n_aps
    base, extra = divmod(n_units, m)
    blocks, start = [], 0
    for ap in range(m):
        size = base + (1 if ap < extra else 0)
        blocks.append(frozenset(range(start, start + size)))
        start += size
    return blocks


def stations_of(problem: Problem, ap: int) -> list[int]:
    """Stations associated with ``ap``, in index order."""
    return [int(n) for n in range(problem.n_stas) if problem.topology.assoc[n] == ap]
