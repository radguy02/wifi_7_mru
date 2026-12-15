"""Reproducible random streams derived from one root seed per experiment.

Each (topology index, stream name) pair gets its own ``numpy.random.Generator`` built from
``SeedSequence(root_seed, spawn_key=(index, stream_id))``. A stream depends only on those three
values, so:

- topology ``i`` is the same whether an experiment runs 10 or 500 topologies;
- drawing more numbers in one stream (e.g. a new traffic model) never shifts another stream
  (e.g. station placement), so schemes and sweep points are compared on identical topologies.
"""

from __future__ import annotations

import numpy as np

STREAMS: dict[str, int] = {
    "placement": 0,  # AP/station positions
    "shadowing": 1,  # log-normal shadowing draws
    "traffic": 2,  # arrivals / backlog
    "alloc": 3,  # tie-breaking inside allocators, if any
}
"""Named streams. Append new names with new ids; never renumber (it would change old results)."""


def topology_rng(root_seed: int, index: int, stream: str) -> np.random.Generator:
    """Independent generator for one stream of topology ``index`` under ``root_seed``."""
    if root_seed < 0 or index < 0:
        raise ValueError("root_seed and index must be >= 0")
    try:
        stream_id = STREAMS[stream]
    except KeyError:
        raise ValueError(f"unknown stream {stream!r}; known: {sorted(STREAMS)}") from None
    seq = np.random.SeedSequence(root_seed, spawn_key=(index, stream_id))
    return np.random.default_rng(seq)
