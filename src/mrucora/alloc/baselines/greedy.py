"""PLAN 5.4: greedy rebalancing, after the DQN paper's greedy benchmark (IEEE 11495165, Sec. IV).

The DQN paper starts from equal-sized RUs over the whole band (coordinated OFDMA, no reuse) and,
for up to three rounds, moves one RU (there one 20 MHz chunk) from the highest-throughput station
to the lowest-throughput one. Its allocation is a size per station; positions are not modelled.
Adapted to the pattern set K of this model:

1. start: every station gets the same single-RU size, the largest of which the band holds one
   per station (the paper's equal-sized benchmark); stations beyond the number of RU26s are not
   served;
2. a station's allocation is a *shape size*: the data-tone count of an RU or OFDMA MRU in K. "One
   RU less / more" is one step down / up the sorted list of shape sizes;
3. each round, try donors from the highest rate down: the donor steps down, the lowest-rate station
   steps up (an unserved station gets the smallest shape). The move is kept if all stations' shapes
   still fit the band at allowed positions (placed largest first, leftmost free position, next
   larger shape if none is free) and it raises the lowest station; the donor must stay above the
   old minimum, so the network minimum never falls;
4. stop after three rounds or when no donor has such a move.
There is no reuse, so C2 and C3 hold. Moving spectrum between stations of different APs needs
coordination, so this baseline counts as coordinated.
"""

from __future__ import annotations

from mrucora.alloc.model import Allocation, Problem
from mrucora.config import AllocCfg
from mrucora.phy.patterns import Pattern

NAME = "greedy"
COORDINATED = True
ROUNDS = 3


def _pack(sizes: dict[int, int], slots: list[Pattern]) -> dict[int, int] | None:
    """Place one shape of the given data-tone size per station; None if they do not all fit."""
    menu = sorted({p.data_tones for p in slots})
    used: set[int] = set()
    out: dict[int, int] = {}
    for n in sorted(sizes, key=lambda v: (-sizes[v], v)):
        spot = next(
            (p for s in menu if s >= sizes[n] for p in slots
             if p.data_tones == s and used.isdisjoint(p.units)),
            None,
        )  # fmt: skip
        if spot is None:
            return None
        used |= spot.units
        out[n] = spot.id
    return out


def allocate(problem: Problem, cfg: AllocCfg) -> Allocation:
    """Common allocator interface."""
    del cfg
    ks = problem.patterns
    eff = problem.effective_rate_bps
    slots = sorted(ks, key=lambda p: (min(p.units), -len(p.units)))
    menu = sorted({p.data_tones for p in slots})
    rep = {s: next(p.id for p in slots if p.data_tones == s) for s in menu}

    # 1. equal-sized start over the whole band
    ru_count: dict[int, int] = {}
    for p in ks:
        if p.kind == "RU":
            ru_count[p.data_tones] = ru_count.get(p.data_tones, 0) + 1
    n_sta = problem.n_stas
    fitting = [s for s in sorted(ru_count) if ru_count[s] >= n_sta]
    start = fitting[-1] if fitting else min(ru_count)
    served = range(min(n_sta, ru_count[start]))
    sizes = dict.fromkeys(served, start)
    assign = _pack(sizes, [p for p in slots if p.kind == "RU"]) or {}

    def rate(n: int, size: int | None) -> float:
        return 0.0 if size is None else float(eff[n, rep[size]])

    # 2-4. rebalancing rounds
    for _ in range(ROUNDS):
        rates = {n: rate(n, sizes.get(n)) for n in range(n_sta)}
        low = min(rates, key=lambda n: (rates[n], n))
        up = menu[0] if low not in sizes else next((s for s in menu if s > sizes[low]), None)
        if up is None:
            break
        moved = False
        for h in sorted(sizes, key=lambda n: (-rates[n], n)):
            if h == low:
                continue
            down = [s for s in menu if s < sizes[h]]
            if not down or rate(h, down[-1]) <= rates[low] or rate(low, up) <= rates[low]:
                continue
            trial = {**sizes, h: down[-1], low: up}
            placed = _pack(trial, slots)
            if placed is not None:
                sizes, assign, moved = trial, placed, True
                break
        if not moved:
            break
    return Allocation.from_dict(assign)
