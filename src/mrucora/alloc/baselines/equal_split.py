"""PLAN 5.3: equal split, the simplest reference.

The band is split equally among the APs in advance (``equal_ap_blocks``), no reuse, no MRUs. Inside
its block each AP gives every station an RU of the same size: the largest size of which the block
holds at least one RU per station (RUs of one size never overlap). Stations take the RUs in index
order, lowest frequency first; channel quality is ignored, as in the DQN paper's equal-sized
benchmark (IEEE 11495165). If the block holds fewer RU26s than the AP has stations, the extra
stations are not served.
"""

from __future__ import annotations

from mrucora.alloc.baselines.blocks import equal_ap_blocks, stations_of
from mrucora.alloc.model import Allocation, Problem
from mrucora.config import AllocCfg

NAME = "equal_split"
COORDINATED = False


def allocate(problem: Problem, cfg: AllocCfg) -> Allocation:
    """Common allocator interface (rate-agnostic: ``cfg`` is not used)."""
    del cfg
    assign: dict[int, int] = {}
    for ap, block in enumerate(equal_ap_blocks(problem)):
        sts = stations_of(problem, ap)
        if not sts:
            continue
        rus = [p for p in problem.patterns if p.kind == "RU" and p.units <= block]
        by_size: dict[int, list[int]] = {}
        for p in sorted(rus, key=lambda p: min(p.units)):
            by_size.setdefault(p.data_tones, []).append(p.id)
        fitting = [s for s in sorted(by_size) if len(by_size[s]) >= len(sts)]
        size = fitting[-1] if fitting else min(by_size)
        assign.update(zip(sts, by_size[size], strict=False))
    return Allocation.from_dict(assign)
