"""Tests for mrucora.phy.patterns and the MRU tables in data/patterns (PLAN tasks 1.2, 1.3, 1.5)."""

from __future__ import annotations

import itertools
from collections import Counter

import pytest

from mrucora.phy.patterns import Pattern, PatternSet, load_patterns, overlaps
from mrucora.phy.tones import load_ru_table

BWS = (80, 160, 320)

# Allowed OFDMA MRUs per type (Tables 36-10..36-15; 996+484+242 is non-OFDMA only).
MRU_COUNTS = {
    80: {"52+26": 8, "106+26": 4, "484+242": 4},
    160: {"52+26": 16, "106+26": 8, "484+242": 8, "996+484": 4},
    320: {"52+26": 32, "106+26": 16, "484+242": 16, "996+484": 8, "2x996+484": 12, "3x996": 4,
          "3x996+484": 8},
}  # fmt: skip
RU_COUNTS = {80: 67, 160: 135, 320: 271}


def _find(ks: PatternSet, kind: str, label: str, index: int) -> Pattern:
    return next(p for p in ks if (p.kind, p.label, p.index) == (kind, label, index))


@pytest.mark.parametrize("bw", BWS)
def test_pattern_counts(bw: int) -> None:
    ks = load_patterns(bw)
    assert Counter(p.kind for p in ks)["RU"] == RU_COUNTS[bw]
    assert dict(Counter(p.label for p in ks if p.kind == "MRU")) == MRU_COUNTS[bw]
    assert [p.id for p in ks] == list(range(len(ks)))


def test_non_ofdma_mrus_only_on_request() -> None:
    assert not any(p.label == "996+484+242" for p in load_patterns(160))
    full = load_patterns(160, ofdma_only=False)
    assert Counter(p.label for p in full)["996+484+242"] == 8


@pytest.mark.parametrize("bw", BWS)
def test_no_duplicate_patterns(bw: int) -> None:
    ks = load_patterns(bw)
    assert len({p.units for p in ks}) == len(ks)


@pytest.mark.parametrize("bw", BWS)
def test_mru_is_union_of_disjoint_rus(bw: int) -> None:
    for p in load_patterns(bw):
        if p.kind == "RU":
            assert len(p.components) == 1
            continue
        assert len(p.components) >= 2
        assert p.units == frozenset().union(*(c.units for c in p.components))
        assert sum(len(c.units) for c in p.components) == len(p.units)
        assert p.data_tones == sum(c.data_tones for c in p.components)


@pytest.mark.parametrize("bw", BWS)
def test_small_mrus_adjacent_and_inside_one_20mhz(bw: int) -> None:
    # 36.3.2.2.2: a 52+26 or 106+26 MRU combines adjacent RUs in the same 20 MHz channel.
    table = load_ru_table(bw)
    blocks_20mhz = [r.units for r in table.of_size("242")]
    for p in load_patterns(bw):
        if p.label not in ("52+26", "106+26"):
            continue
        assert any(p.units <= b for b in blocks_20mhz), p.name
        assert max(p.units) - min(p.units) + 1 == len(p.units), f"{p.name} not contiguous"


@pytest.mark.parametrize("bw", BWS)
def test_large_mru_containment(bw: int) -> None:
    # 484+242 sits in one 80 MHz subblock; 996+484 in one 160 MHz channel (36.3.2.2.3.2).
    table = load_ru_table(bw)
    for p in load_patterns(bw):
        if p.label == "484+242":
            assert any(p.units <= r.units for r in table.of_size("996")), p.name
        if p.label == "996+484":
            assert any(p.units <= r.units for r in table.of_size("2x996")), p.name


def test_80mhz_mru_data_tones() -> None:
    ks = load_patterns(80)
    assert _find(ks, "MRU", "52+26", 2).data_tones == 72
    assert _find(ks, "MRU", "106+26", 1).data_tones == 126
    assert _find(ks, "MRU", "484+242", 1).data_tones == 702


def test_is_valid_union_80mhz() -> None:
    ks = load_patterns(80)
    ru484_1 = _find(ks, "RU", "484", 1)
    ru484_2 = _find(ks, "RU", "484", 2)
    ru242_3 = _find(ks, "RU", "242", 3)
    ru242_4 = _find(ks, "RU", "242", 4)
    # Table 36-13: MRU 4 = 484-tone RU 1 + 242-tone RU 3, MRU 3 = 484-tone RU 1 + 242-tone RU 4.
    assert ks.is_valid_union(ru484_1, ru242_3) == _find(ks, "MRU", "484+242", 4)
    assert ks.is_valid_union(ru484_1, ru242_4) == _find(ks, "MRU", "484+242", 3)
    # Two halves of the band merge into the single 996-tone RU.
    assert ks.is_valid_union(ru484_1, ru484_2) == _find(ks, "RU", "996", 1)
    # 52-tone RU 1 + 26-tone RU 3 is "MRU 1: Not defined" in Table 36-10 -> no pattern.
    assert ks.is_valid_union(_find(ks, "RU", "52", 1), _find(ks, "RU", "26", 3)) is None
    # Overlapping patterns never merge.
    assert ks.is_valid_union(ru484_1, _find(ks, "RU", "242", 1)) is None


def test_overlaps() -> None:
    ks = load_patterns(80)
    big = _find(ks, "RU", "996", 1)
    assert all(overlaps(big, p) for p in ks)
    a, b = _find(ks, "RU", "242", 1), _find(ks, "RU", "242", 2)
    assert not overlaps(a, b)


@pytest.mark.parametrize("bw", BWS)
def test_units_within_band(bw: int) -> None:
    ks = load_patterns(bw)
    for p, q in itertools.islice(itertools.combinations(ks, 2), 0, None, 97):
        assert overlaps(p, q) == bool(p.units & q.units)
    assert all(max(p.units) < ks.n_units for p in ks)


# N_SD,total per MRU type, IEEE Std 802.11be-2024 Table 36-22.
TABLE_36_22_DATA_TONES = {"52+26": 72, "106+26": 126, "484+242": 702, "996+484": 1448,
                          "2x996+484": 2428, "3x996": 2940, "3x996+484": 3408}  # fmt: skip


@pytest.mark.parametrize("bw", BWS)
def test_mru_data_tones_match_table_36_22(bw: int) -> None:
    for p in load_patterns(bw):
        if p.kind == "MRU":
            assert p.data_tones == TABLE_36_22_DATA_TONES[p.label], p.name


@pytest.mark.parametrize("bw", BWS)
def test_tables_are_verified(bw: int) -> None:
    # Confirmed against the PDF by the user on 2026-12-16 (PLAN 1.2, 1.5).
    assert load_patterns(bw).verified
