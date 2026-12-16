"""MRU-CoRA Phase 1: group stations for reuse by colouring the conflict graph (DSATUR).

Stations with the same colour at different APs never conflict, so they can reuse the same units.

Two colouring graphs:
- with ``assoc`` given (used with the packed Phase 2): the conflict graph plus an edge between
  every two stations of the same AP. Each colour then holds at most one station per AP and is a
  *reuse group* whose members share one RU/MRU; fewer colours means more reuse. Without these
  edges DSATUR puts all stations of an AP into one colour, and a station that conflicts with any
  of them can reuse with none (seen on the development seed: allowed pairs left unused).
- without ``assoc`` (the research plan's first wording, used by the proportional ablation):
  the conflict graph only; stations of the same AP may share a colour and split its block.

DSATUR picks the uncoloured station with the most distinct neighbour colours; ties go to
the higher demand (research plan: high-demand stations first), then to the higher degree, then to
the lower index. It is written out here because networkx's ``greedy_color`` has no tie-break hook.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import networkx as nx


def dsatur(graph: nx.Graph, nodes: Iterable[int], demand: Mapping[int, float]) -> dict[int, int]:
    """Colour ``nodes`` (the subgraph they induce) with DSATUR; returns {node: colour}."""
    todo = set(nodes)
    sub = graph.subgraph(todo)
    seen: dict[int, set[int]] = {n: set() for n in todo}
    colour: dict[int, int] = {}
    while todo:
        n = max(todo, key=lambda v: (len(seen[v]), demand[v], sub.degree(v), -v))
        c = 0
        while c in seen[n]:
            c += 1
        colour[n] = c
        todo.remove(n)
        for v in sub.neighbors(n):
            if v in todo:
                seen[v].add(c)
    return colour


def colour_classes(
    graph: nx.Graph,
    nodes: Iterable[int],
    demand: Mapping[int, float],
    assoc: Sequence[int] | None = None,
) -> list[list[int]]:
    """Colour classes as sorted station lists, ordered by colour.

    With ``assoc`` given, stations of the same AP are also kept apart (reuse groups).
    """
    nodes = list(nodes)
    if assoc is not None:
        graph = nx.Graph(graph)
        graph.add_edges_from(
            (i, j) for x, i in enumerate(nodes) for j in nodes[x + 1 :] if assoc[i] == assoc[j]
        )
    colour = dsatur(graph, nodes, demand)
    n_col = max(colour.values(), default=-1) + 1
    return [sorted(n for n, c in colour.items() if c == k) for k in range(n_col)]
