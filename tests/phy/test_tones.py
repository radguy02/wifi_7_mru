"""Tests for mrucora.phy.tones and the RU tables in data/patterns (PLAN tasks 1.1, 1.2, 1.5)."""

from __future__ import annotations

import itertools

import pytest

from mrucora.phy.tones import RU, RU_SIZES, load_ru_table

BWS = (80, 160, 320)

# Units per RU size: 26-tone RUs inside each RU.
UNITS_PER_SIZE = {"26": 1, "52": 2, "106": 4, "242": 9, "484": 18, "996": 36, "2x996": 72,
                  "4x996": 144}  # fmt: skip


def _expected_counts(bw: int) -> dict[str, int]:
    counts = {"26": 9 * bw // 20, "52": bw // 5, "106": bw // 10, "242": bw // 20,
              "484": bw // 40, "996": bw // 80}  # fmt: skip
    if bw >= 160:
        counts["2x996"] = bw // 160
    if bw == 320:
        counts["4x996"] = 1
    return counts


@pytest.mark.parametrize("bw", BWS)
def test_unit_and_ru_counts(bw: int) -> None:
    table = load_ru_table(bw)
    assert table.n_units == 9 * bw // 20  # 36 / 72 / 144: 9 units per 20 MHz, no 80 MHz center RU
    got = {s: len(table.of_size(s)) for s in RU_SIZES if table.of_size(s)}
    assert got == _expected_counts(bw)


@pytest.mark.parametrize("bw", BWS)
def test_units_per_ru(bw: int) -> None:
    for ru in load_ru_table(bw).rus:
        assert len(ru.units) == UNITS_PER_SIZE[ru.size], ru.name


@pytest.mark.parametrize("bw", BWS)
def test_units_overlap_iff_subcarriers_overlap(bw: int) -> None:
    def tones(ru: RU) -> set[int]:
        return {t for a, b in ru.subcarriers for t in range(a, b + 1)}

    rus = load_ru_table(bw).rus
    sc = {r: tones(r) for r in rus}
    for a, b in itertools.combinations(rus, 2):
        assert (not a.units.isdisjoint(b.units)) == (not sc[a].isdisjoint(sc[b])), (a.name, b.name)


@pytest.mark.parametrize("bw", BWS)
def test_parent_units_are_union_of_children(bw: int) -> None:
    table = load_ru_table(bw)
    for ru in table.rus:
        if ru.size == "26":
            assert table.children(ru) == ()
            continue
        kids = table.children(ru)
        assert len(kids) >= 2, ru.name
        assert frozenset().union(*(k.units for k in kids)) == ru.units, ru.name
        assert all(a.units.isdisjoint(b.units) for a, b in itertools.combinations(kids, 2))


@pytest.mark.parametrize("bw", BWS)
def test_tree_levels(bw: int) -> None:
    table = load_ru_table(bw)
    nxt = dict(itertools.pairwise(RU_SIZES))
    for ru in table.rus:
        parent = table.parent(ru)
        if parent is None:
            assert len(ru.units) == table.n_units  # only the full-band RU has no parent
            continue
        if ru.size == "26" and parent.size == "242":
            continue  # center 26-tone RU of a 20 MHz channel: not inside any 52/106-tone RU
        assert parent.size == nxt[ru.size], (ru.name, parent.name)


def test_80mhz_center_rus_of_each_20mhz() -> None:
    table = load_ru_table(80)
    centers = [r.index for r in table.of_size("26") if table.parent(r).size == "242"]  # type: ignore[union-attr]
    assert centers == [5, 14, 24, 33]  # Figure 36-4 / Table 36-5


def test_80mhz_242_blocks_are_consecutive_units() -> None:
    for k, ru in enumerate(load_ru_table(80).of_size("242")):
        assert ru.units == frozenset(range(9 * k, 9 * k + 9))


@pytest.mark.parametrize(("bw", "offsets"), [(160, (-512, 512)), (320, (-1536, -512, 512, 1536))])
def test_wider_bands_repeat_the_80mhz_subblock(bw: int, offsets: tuple[int, ...]) -> None:
    # 36.3.2.1: each 80 MHz frequency subblock uses the 80 MHz tone plan.
    base = load_ru_table(80)
    wide = load_ru_table(bw)
    for size in ("26", "52", "106", "242", "484", "996"):
        expected = sorted(
            tuple((a + off, b + off) for a, b in r.subcarriers)
            for off in offsets
            for r in base.of_size(size)
        )
        assert sorted(r.subcarriers for r in wide.of_size(size)) == expected, size


def test_get_unknown_ru() -> None:
    with pytest.raises(KeyError):
        load_ru_table(80).get("26", 19)  # the 80 MHz center 26-tone RU is not defined in EHT
