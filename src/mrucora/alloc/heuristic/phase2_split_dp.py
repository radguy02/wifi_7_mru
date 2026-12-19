"""MRU-CoRA Phase 2: give every colour class its RUs/MRUs, then match stations to them.

The menu of shapes is every pattern in K (RUs and OFDMA MRUs, at their allowed positions only) when
``mru=True``, or single RUs only when ``mru=False`` (the Co-OFDMA-without-MRU baseline). Every
shape label has its own data-tone count (24, 48, 72, 102, 126, 234, ...), so shapes are keyed by
data tones.

Two band-split variants (``split``):

``"packed"`` (default). Bisection over a common target rate t. For a given t:
1. each station needs the menu shape with the fewest data tones that gives r~ >= t (none: t is
   infeasible);
2. the APs of a colour class reuse the same patterns, so the class needs, for its j-th largest
   requirement, the largest j-th requirement over its APs (both lists sorted, element-wise max);
3. all classes' shapes are placed in the band largest first. Each goes to the free position of its
   shape that blocks the fewest free positions of the shapes still to be placed (best fit; ties to
   the lowest unit). Example: at 80 MHz MRU52+26#3 covers units 5-7 and strands unit 8, while
   MRU52+26#2 (units 2-4) uses the centre 26-tone unit and blocks only one RU52. If no position of
   the shape is free, the next larger shape is tried (a station is never worse off with more
   tones). With single RUs only this never triggers usefully: a free
   larger RU always contains a free RU of the required size.
With single RUs only, RUs form a laminar family and all RUs of one size have the same internal
structure, so largest-first placement succeeds whenever any placement does and feasibility is
monotone in t: the bisection then finds the best common target exactly. With MRUs in the menu
(an MRU such as 52+26 shares the centre 26-tone unit with other shapes) both properties hold only
approximately, so the result is a heuristic. Each class's "block" is the set of patterns placed for
it: a union of RU-tree nodes, not necessarily contiguous.

``"proportional"`` (ablation; the research plan's first wording). Class c gets a contiguous block of
26-tone units in proportion to need_c = max_m sum_{n in c, a(n) = m} d_n (largest-remainder
rounding, at least one unit per station of its largest AP), laid out largest first; each
(class, AP) block is then cut by the same bisection restricted to single RUs inside the block. On
the first 20 base-config topologies (seed 2026, M = 4, N = 16, 80 MHz) this stranded RU slots at
block edges (median max-min gap to the ILP 40 %
enterprise; 33 % in the since-removed residential scenario), which is why
``packed`` replaced it. ``packed`` was then developed on seed 7 only.

Reuse-aware planning (``reuse_aware=True``, the default; RESEARCH_NOTES §14). A reuse group shares
one pattern, so for target t each member's requirement is computed with the other members' APs
transmitting on its units (``ReuseRates``), and the group's piece is the largest of these. If
sharing needs at least as many data tones as serving members on their own pieces, members are taken
out one at a time (the one whose removal saves most) and get their own pieces. Pieces of different
groups never overlap, so a station's realized interferers are exactly its group's other APs: the
planned rate is the rate it gets. ``reuse_aware=False`` plans shared pieces with interference-free
rates (the first version, kept as the "naive reuse" ablation); it overstated the worst station's
rate several-fold wherever reuse happens. With no reuse groups (every class one station), both
settings give identical allocations.

Station matching inside a (class, AP): maxmin uses the bisection's own matching (j-th largest
requirement -> j-th largest RU of the class, a bottleneck assignment); sum / pf use the Hungarian
method (scipy ``linear_sum_assignment``) maximising sum_n w_n r~_n over the class's RUs.
If even the smallest target cannot be met (more stations than RU slots), the station with the
lowest per-tone rate is left out and the bisection is redone.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from scipy.optimize import linear_sum_assignment

from mrucora.alloc.heuristic.common import ReuseRates
from mrucora.alloc.model import ObjectiveKind, Problem
from mrucora.phy.patterns import Pattern

Block = frozenset[int]
Split = Literal["packed", "proportional"]


def class_need(problem: Problem, cls: Sequence[int], demand: np.ndarray) -> tuple[float, int]:
    """(need_c, minimum units) for one colour class."""
    assoc = problem.topology.assoc
    per_ap: dict[int, list[int]] = {}
    for n in cls:
        per_ap.setdefault(int(assoc[n]), []).append(n)
    need = max(float(sum(demand[n] for n in sts)) for sts in per_ap.values())
    return need, max(len(sts) for sts in per_ap.values())


def split_band(n_units: int, needs: Sequence[float], min_units: Sequence[int]) -> list[Block]:
    """Contiguous unit blocks proportional to ``needs`` (largest remainder, with minimums)."""
    n_cls = len(needs)
    if n_cls == 0:
        return []
    mins = list(min_units)
    if sum(mins) > n_units:  # cannot give every station a unit: fall back to one unit per class
        mins = [1] * n_cls
    if n_cls > n_units:
        raise ValueError(f"{n_cls} classes but only {n_units} units")
    total = float(sum(needs))
    ideal = [n_units * (nd / total if total > 0 else 1 / n_cls) for nd in needs]
    units = [max(m, int(np.floor(x))) for m, x in zip(mins, ideal, strict=True)]
    while sum(units) < n_units:
        c = max(range(n_cls), key=lambda i: (ideal[i] - units[i], -i))
        units[c] += 1
    while sum(units) > n_units:
        shrinkable = [i for i in range(n_cls) if units[i] > mins[i]]
        c = min(shrinkable, key=lambda i: (ideal[i] - units[i], i))
        units[c] -= 1
    blocks: list[Block] = [frozenset()] * n_cls
    start = 0
    for c in sorted(range(n_cls), key=lambda i: (-units[i], i)):
        blocks[c] = frozenset(range(start, start + units[c]))
        start += units[c]
    return blocks


def _place(required: dict[int, int], slots: Sequence[Pattern]) -> dict[int, int] | None:
    """Place one RU of the required data-tone size per station, largest first, leftmost slot."""
    used: set[int] = set()
    out: dict[int, int] = {}
    for n in sorted(required, key=lambda v: (-required[v], v)):
        for p in slots:  # slots are sorted by first unit
            if p.data_tones == required[n] and used.isdisjoint(p.units):
                out[n] = p.id
                used |= p.units
                break
        else:
            return None
    return out


def cut_block(
    problem: Problem, stations: Sequence[int], block: Block, kind: ObjectiveKind
) -> dict[int, int]:
    """Phase 2b for one (class, AP): {station: RU pattern id} inside ``block``."""
    slots = _ru_slots(problem, block)
    if not slots or not stations:
        return {}
    eff = problem.effective_rate_bps
    sizes = sorted({p.data_tones for p in slots})
    rep = {s: next(p.id for p in slots if p.data_tones == s) for s in sizes}
    rho_order = sorted(stations, key=lambda n: (eff[n, rep[sizes[0]]], n))  # slowest first

    def required_for(t: float, sts: Sequence[int]) -> dict[int, int] | None:
        req: dict[int, int] = {}
        for n in sts:
            fits = [s for s in sizes if eff[n, rep[s]] >= t]
            if not fits:
                return None
            req[n] = fits[0]
        return req

    def feasible(t: float, sts: Sequence[int]) -> dict[int, int] | None:
        req = required_for(t, sts)
        return None if req is None else _place(req, slots)

    active = list(stations)
    while active:
        cands = np.unique([eff[n, rep[s]] for n in active for s in sizes])
        cands = cands[cands > 0]
        best = feasible(float(cands[0]), active) if len(cands) else None
        if best is not None:
            lo, hi = 0, len(cands)  # cands[lo] feasible, cands[hi] (if any) not
            while hi - lo > 1:
                mid = (lo + hi) // 2
                got = feasible(float(cands[mid]), active)
                if got is not None:
                    lo, best = mid, got
                else:
                    hi = mid
            break
        active.remove(next(n for n in rho_order if n in active))
    if best is None:
        return {}
    if kind == "maxmin":
        return best

    return _hungarian(problem, active, list(best.values()), kind)  # sum / pf


def _ru_slots(problem: Problem, block: Block | None = None, mru: bool = False) -> list[Pattern]:
    """Menu patterns (inside ``block`` if given), sorted by first unit, larger first on ties."""
    return sorted(
        (
            p
            for p in problem.patterns
            if (mru or p.kind == "RU") and (block is None or p.units <= block)
        ),
        key=lambda p: (min(p.units), -len(p.units)),
    )


def _hungarian(problem: Problem, sts: Sequence[int], slots: Sequence[int], kind: ObjectiveKind
               ) -> dict[int, int]:  # fmt: skip
    eff = problem.effective_rate_bps
    w = problem.weights if kind == "pf" else np.ones(problem.n_stas)
    gain = np.array([[w[n] * eff[n, k] for k in slots] for n in sts])
    rows, cols = linear_sum_assignment(gain, maximize=True)
    return {sts[r]: slots[c] for r, c in zip(rows, cols, strict=True)}


def packed_split(
    problem: Problem,
    classes: Sequence[Sequence[int]],
    kind: ObjectiveKind,
    mru: bool = True,
    within: Block | None = None,
    reuse_aware: bool = True,
) -> tuple[dict[int, int], list[Block]]:
    """Packed Phase 2 (see module docstring); returns ({station: pattern id}, units per class).

    ``within`` restricts every pattern to those units (used by the per-AP baselines; MRU-CoRA
    itself uses the whole band).
    """
    eff = problem.effective_rate_bps
    slots = _ru_slots(problem, within, mru=mru)
    if not slots:
        return {}, [frozenset() for _ in classes]
    sizes = sorted({p.data_tones for p in slots})
    rep = {s: next(p.id for p in slots if p.data_tones == s) for s in sizes}
    mask = {p.id: sum(1 << u for u in p.units) for p in slots}
    by_size = {s: [p.id for p in slots if p.data_tones == s] for s in sizes}
    overlap = {a: [b for b in mask if b != a and mask[a] & mask[b]] for a in mask}
    tones = {p.id: p.data_tones for p in slots}
    assoc = problem.topology.assoc
    groups = [
        [[n for n in cls if assoc[n] == m] for m in sorted({int(assoc[n]) for n in cls})]
        for cls in classes
    ]

    # Classes with at most one station per AP are reuse groups (one shared pattern each).
    simple = [all(len(sts) <= 1 for sts in aps) for aps in groups]
    rr = ReuseRates(problem)
    inf = float("inf")

    def fit(n: int, t: float, aps: frozenset[int]) -> int | None:
        """Fewest data tones giving station n at least t with the APs ``aps`` on its units."""
        if not aps:
            return next((s for s in sizes if eff[n, rep[s]] >= t), None)
        return next((s for s in sizes if rr.rate(n, s, aps) >= t), None)

    def share_plan(t: float, members: list[int]) -> list[tuple[int, list[int]]] | None:
        """Pieces (data tones, stations) for one reuse group at target t, or None."""
        alone_size: dict[int, int] = {}
        for n in members:
            f = fit(n, t, frozenset())
            if f is None:
                return None
            alone_size[n] = f

        def shared(g: list[int]) -> float:
            if len(g) == 1:
                return alone_size[g[0]]
            aps_g = frozenset(int(assoc[x]) for x in g)
            out = 0
            for n in g:
                f = fit(n, t, aps_g - {int(assoc[n])})
                if f is None:
                    return inf
                out = max(out, f)
            return out

        group, alone = list(members), []
        cur = shared(group) if group else inf
        while len(group) > 1:
            # Splitting a member off costs its own piece; ties split (sharing must save tones).
            cost, m = min((shared([x for x in group if x != v]) + alone_size[v], v) for v in group)
            if cost > cur:
                break
            alone.append(m)
            group.remove(m)
            cur = shared(group)
        pieces = [(int(cur), group)] if group else []
        return pieces + [(alone_size[m], [m]) for m in alone]

    def blocked(k: int, used: int, waiting: dict[int, int]) -> int:
        """Free positions of still-waiting shapes that placing pattern k would block."""
        return sum(waiting.get(tones[q], 0) for q in overlap[k] if not mask[q] & used)

    def attempt(t: float, active: set[int]) -> list[list[tuple[int, list[int]]]] | None:
        """Per class: list of (RU id, stations on it, one per AP) for target t, or None."""
        plan: list[list[tuple[int, list[int]]]] = []
        entries: list[tuple[int, int, int]] = []  # (size, class, j)
        for c, aps in enumerate(groups):
            if reuse_aware and simple[c]:
                members = [sts[0] for sts in aps if sts and sts[0] in active]
                pieces = share_plan(t, members)
                if pieces is None:
                    return None
                pieces.sort(key=lambda e: (-e[0], e[1]))
                entries += [(s, c, j) for j, (s, _) in enumerate(pieces)]
                plan.append([(-1, sts) for _, sts in pieces])
                continue
            per_ap = []
            for sts in aps:
                req = []
                for n in sts:
                    if n not in active:
                        continue
                    fits = [s for s in sizes if eff[n, rep[s]] >= t]
                    if not fits:
                        return None
                    req.append((fits[0], n))
                per_ap.append(sorted(req, key=lambda x: (-x[0], x[1])))
            width = max((len(r) for r in per_ap), default=0)
            need = [max(r[j][0] for r in per_ap if j < len(r)) for j in range(width)]
            entries += [(s, c, j) for j, s in enumerate(need)]
            plan.append([(-1, [r[j][1] for r in per_ap if j < len(r)]) for j in range(width)])
        used = 0
        order = sorted(entries, key=lambda e: (-e[0], e[1], e[2]))
        waiting: dict[int, int] = {}  # data tones -> entries still to place
        for s, _, _ in order:
            waiting[s] = waiting.get(s, 0) + 1
        for s, c, j in order:
            waiting[s] -= 1
            spot = None
            for size in (x for x in sizes if x >= s):
                free = [k for k in by_size[size] if not mask[k] & used]
                if free:
                    spot = min(free, key=lambda k: (blocked(k, used, waiting), k))
                    break
            if spot is None:
                return None
            used |= mask[spot]
            plan[c][j] = (spot, plan[c][j][1])
        return plan

    active = {n for cls in classes for n in cls}
    order = sorted(active, key=lambda n: (eff[n, rep[sizes[0]]], n))  # slowest first
    best = None
    while active:
        values = [eff[n, rep[s]] for n in active for s in sizes]
        if reuse_aware:  # targets a shared piece can meet exactly
            for c, aps in enumerate(groups):
                members = [sts[0] for sts in aps if sts and sts[0] in active] if simple[c] else []
                if len(members) > 1:
                    aps_c = frozenset(int(assoc[n]) for n in members)
                    values += [rr.rate(n, s, aps_c - {int(assoc[n])}) for n in members
                               for s in sizes]  # fmt: skip
        cands = np.unique(values)
        cands = cands[cands > 0]
        best = attempt(float(cands[0]), active) if len(cands) else None
        if best is not None:
            lo, hi = 0, len(cands)
            while hi - lo > 1:
                mid = (lo + hi) // 2
                got = attempt(float(cands[mid]), active)
                if got is not None:
                    lo, best = mid, got
                else:
                    hi = mid
            break
        active.discard(next(n for n in order if n in active))
    if not best:
        return {}, [frozenset() for _ in classes]

    assign: dict[int, int] = {}
    blocks: list[Block] = []
    for c, aps in enumerate(groups):
        ids = [k for k, _ in best[c]]
        blocks.append(frozenset().union(*(problem.patterns[k].units for k in ids)))
        if kind == "maxmin" or (reuse_aware and simple[c]):
            for k, sts in best[c]:
                assign.update(dict.fromkeys(sts, k))
        else:
            for sts in aps:
                on = [n for n in sts if n in active]
                if on:
                    assign.update(_hungarian(problem, on, ids, kind))
    return assign, blocks


def phase2(
    problem: Problem,
    classes: Sequence[Sequence[int]],
    demand: np.ndarray,
    kind: ObjectiveKind,
    split: Split = "packed",
    mru: bool = True,
    reuse_aware: bool = True,
) -> tuple[dict[int, int], list[Block]]:
    """Phase 2; returns ({station: pattern id}, units given to each class).

    ``mru`` and ``reuse_aware`` apply to the packed split; the proportional ablation always cuts
    single RUs and plans reuse with interference-free rates.
    """
    if split == "packed":
        return packed_split(problem, classes, kind, mru, reuse_aware=reuse_aware)
    sized = [class_need(problem, c, demand) for c in classes]
    blocks = split_band(problem.patterns.n_units, [s[0] for s in sized], [s[1] for s in sized])
    assoc = problem.topology.assoc
    assign: dict[int, int] = {}
    for cls, block in zip(classes, blocks, strict=True):
        for m in sorted({int(assoc[n]) for n in cls}):
            assign.update(cut_block(problem, [n for n in cls if assoc[n] == m], block, kind))
    return assign, blocks
