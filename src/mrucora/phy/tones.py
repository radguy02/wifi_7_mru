"""802.11be RU tone plan: RUs, 26-tone units and the RU tree.

The atomic resource is the 26-tone unit: the defined 26-tone RUs of the band, numbered 0..U-1 in
frequency order (36 per 80 MHz; the 80 MHz center 26-tone RU of 802.11ax is "not defined" in EHT,
IEEE Std 802.11be-2024 Table 36-5). An RU's units are the 26-tone RUs whose subcarriers lie inside
the RU's subcarrier ranges, so RU overlap is exactly unit-set intersection.

RU subcarrier ranges come from ``data/patterns/ru_<bw>.yaml`` (Tables 36-5/36-6/36-7).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "patterns"

RU_SIZES: tuple[str, ...] = ("26", "52", "106", "242", "484", "996", "2x996", "4x996")
"""RU sizes from small to large; '2x996' and '4x996' are the 160/320 MHz single RUs."""

DATA_TONES: dict[str, int] = {
    "26": 24, "52": 48, "106": 102, "242": 234, "484": 468, "996": 980,
    "2x996": 1960, "4x996": 3920,
}  # fmt: skip
"""N_SD,total per RU size, IEEE Std 802.11be-2024 Table 36-21."""

TOTAL_TONES: dict[str, int] = {
    "26": 26, "52": 52, "106": 106, "242": 242, "484": 484, "996": 996,
    "2x996": 1992, "4x996": 3984,
}  # fmt: skip
"""N_ST (data + pilot subcarriers) per RU size, IEEE Std 802.11be-2024 Table 36-21."""

SMALL_RU_SIZES = frozenset({"26", "52", "106"})
"""Smaller than 242 tones: small size RUs, 36.3.2.2.1."""

Range = tuple[int, int]


@dataclass(frozen=True)
class RU:
    """One RU of the band: size label, index as numbered in the standard's table, units, tones."""

    size: str
    index: int
    units: frozenset[int]
    subcarriers: tuple[Range, ...]

    @property
    def data_tones(self) -> int:
        """Data subcarriers of this RU (Table 36-21)."""
        return DATA_TONES[self.size]

    @property
    def name(self) -> str:
        """Readable label, e.g. 'RU242#3'."""
        return f"RU{self.size}#{self.index}"


@dataclass(frozen=True)
class RuTable:
    """All RUs of one bandwidth, plus where they came from."""

    bandwidth_mhz: int
    rus: tuple[RU, ...]
    n_units: int
    source: str
    verified: bool

    def get(self, size: str, index: int) -> RU:
        """RU by size label and table index; KeyError if the standard does not define it."""
        for ru in self.rus:
            if ru.size == size and ru.index == index:
                return ru
        raise KeyError(f"{self.bandwidth_mhz} MHz has no RU{size}#{index}")

    def of_size(self, size: str) -> tuple[RU, ...]:
        """All RUs of one size, in frequency order."""
        return tuple(sorted((r for r in self.rus if r.size == size), key=lambda r: min(r.units)))

    def children(self, ru: RU) -> tuple[RU, ...]:
        """Maximal smaller RUs inside ``ru`` (its RU-tree children), in frequency order.

        Usually the RUs of the next size down; the center 26-tone RU of a 20 MHz channel, which no
        52- or 106-tone RU contains, is a direct child of its 242-tone RU.
        """
        inside = [r for r in self.rus if r.units < ru.units]
        maximal = [r for r in inside if not any(r.units < o.units for o in inside)]
        return tuple(sorted(maximal, key=lambda r: min(r.units)))

    def parent(self, ru: RU) -> RU | None:
        """Smallest RU strictly containing ``ru``; None for the full-band RU."""
        above = [r for r in self.rus if ru.units < r.units]
        return min(above, key=lambda r: len(r.units)) if above else None


def _inside(inner: tuple[Range, ...], outer: tuple[Range, ...]) -> bool:
    return all(any(lo <= a and b <= hi for lo, hi in outer) for a, b in inner)


def build_ru_table(data: dict[str, Any]) -> RuTable:
    """Build an :class:`RuTable` from the parsed contents of a ``ru_<bw>.yaml`` file."""
    entries = [
        (str(e["size"]), int(e["index"]), tuple((int(a), int(b)) for a, b in e["subcarriers"]))
        for e in data["rus"]
    ]
    for size, index, sc in entries:
        if size not in DATA_TONES:
            raise ValueError(f"unknown RU size {size!r}")
        if sum(b - a + 1 for a, b in sc) != TOTAL_TONES[size]:
            raise ValueError(f"RU{size}#{index}: subcarrier ranges do not cover {size} tones")
    unit_ranges = sorted((sc for size, _, sc in entries if size == "26"), key=lambda sc: sc[0][0])
    rus = tuple(
        RU(
            size=size,
            index=index,
            units=frozenset(u for u, usc in enumerate(unit_ranges) if _inside(usc, sc)),
            subcarriers=sc,
        )
        for size, index, sc in entries
    )
    return RuTable(
        bandwidth_mhz=int(data["bandwidth_mhz"]),
        rus=rus,
        n_units=len(unit_ranges),
        source=str(data["source"]),
        verified=bool(data["verified"]),
    )


@functools.cache
def load_ru_table(bw_mhz: int, data_dir: Path = DATA_DIR) -> RuTable:
    """Load the RU table for 80, 160 or 320 MHz from ``data/patterns/ru_<bw>.yaml``."""
    path = data_dir / f"ru_{bw_mhz}.yaml"
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    table = build_ru_table(data)
    if table.bandwidth_mhz != bw_mhz:
        raise ValueError(f"{path} declares {table.bandwidth_mhz} MHz")
    return table
