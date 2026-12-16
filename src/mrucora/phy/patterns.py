"""The pattern set K: every single RU plus every MRU the standard allows in OFDMA.

MRU validity is enforced only through K (CLAUDE.md §1): an allocator may give a station any
pattern in K and nothing else. MRUs come from ``data/patterns/mru_<bw>.yaml`` (small MRUs:
Tables 36-10/36-11/36-12; large MRUs: Tables 36-13/36-14/36-15 of IEEE Std 802.11be-2024).
"""

from __future__ import annotations

import functools
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from mrucora.phy.tones import DATA_DIR, RU, load_ru_table

PatternKind = Literal["RU", "MRU"]


@dataclass(frozen=True)
class Pattern:
    """One element of K: a single RU or an MRU, as a set of 26-tone units."""

    id: int
    kind: PatternKind
    label: str
    """Size label: '242' for an RU, '484+242' for an MRU."""
    index: int
    """Index in the standard's RU or MRU table for this bandwidth."""
    units: frozenset[int]
    data_tones: int
    components: tuple[RU, ...]
    """The RUs making up the pattern (one for a single RU)."""
    source: str

    @property
    def name(self) -> str:
        """Readable label, e.g. 'RU242#3' or 'MRU484+242#1'."""
        return f"{self.kind}{self.label}#{self.index}"


def overlaps(a: Pattern, b: Pattern) -> bool:
    """True when two patterns share at least one 26-tone unit."""
    return not a.units.isdisjoint(b.units)


@dataclass(frozen=True)
class PatternSet:
    """K for one bandwidth, with a units -> pattern lookup for merges."""

    bandwidth_mhz: int
    n_units: int
    patterns: tuple[Pattern, ...]
    verified: bool
    """True only when both the RU and the MRU tables are marked verified."""

    def __iter__(self) -> Iterator[Pattern]:
        return iter(self.patterns)

    def __len__(self) -> int:
        return len(self.patterns)

    def __getitem__(self, pattern_id: int) -> Pattern:
        return self.patterns[pattern_id]

    @functools.cached_property
    def by_units(self) -> dict[frozenset[int], Pattern]:
        """Pattern for each unit set in K."""
        return {p.units: p for p in self.patterns}

    def is_valid_union(self, k: Pattern, ru: Pattern) -> Pattern | None:
        """The pattern in K covering exactly the units of ``k`` and ``ru``, if disjoint and in K.

        This is the Phase 3 merge test: can a station on ``k`` also take the leftover ``ru``?
        """
        if overlaps(k, ru):
            return None
        return self.by_units.get(k.units | ru.units)


def _mru_label(components: list[RU]) -> str:
    sizes = sorted((c.size for c in components), key=lambda s: -int(s))  # MRU parts are <= 996
    n996 = sizes.count("996")
    rest = [s for s in sizes if s != "996"]
    head = [] if n996 == 0 else ["996" if n996 == 1 else f"{n996}x996"]
    return "+".join(head + rest)


@functools.cache
def load_patterns(bw_mhz: int, ofdma_only: bool = True, data_dir: Path = DATA_DIR) -> PatternSet:
    """Load K for 80, 160 or 320 MHz.

    With ``ofdma_only`` (the default) MRU types the standard excludes from DL/UL OFDMA
    (996+484+242, see 36.3.2.2.3.2) are left out.
    """
    table = load_ru_table(bw_mhz, data_dir)
    path = data_dir / f"mru_{bw_mhz}.yaml"
    with path.open(encoding="utf-8") as fh:
        mru_data = yaml.safe_load(fh)
    if int(mru_data["bandwidth_mhz"]) != bw_mhz:
        raise ValueError(f"{path} declares {mru_data['bandwidth_mhz']} MHz")

    patterns: list[Pattern] = []
    for ru in sorted(table.rus, key=lambda r: (r.data_tones, min(r.units))):
        patterns.append(
            Pattern(len(patterns), "RU", ru.size, ru.index, ru.units, ru.data_tones, (ru,),
                    table.source)
        )  # fmt: skip
    for entry in mru_data["mrus"]:
        if ofdma_only and not entry["ofdma"]:
            continue
        comps = [table.get(str(size), int(idx)) for size, idx in entry["rus"]]
        label = _mru_label(comps)
        if label != entry["type"]:
            raise ValueError(
                f"{path}: MRU {entry['type']}#{entry['index']} components give {label}"
            )
        units: frozenset[int] = frozenset().union(*(c.units for c in comps))
        if len(units) != sum(len(c.units) for c in comps):
            raise ValueError(f"{path}: MRU {label}#{entry['index']} has overlapping components")
        patterns.append(
            Pattern(len(patterns), "MRU", label, int(entry["index"]), units,
                    sum(c.data_tones for c in comps), tuple(comps), str(entry["source"]))
        )  # fmt: skip

    return PatternSet(
        bandwidth_mhz=bw_mhz,
        n_units=table.n_units,
        patterns=tuple(patterns),
        verified=table.verified and bool(mru_data["verified"]),
    )
