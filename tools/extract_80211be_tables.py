"""Extract the RU and MRU tables of IEEE Std 802.11be-2024 into data/patterns/*.yaml.

The standard is licensed and is not part of this repository. To regenerate the data files:

    pdftotext -raw -f 688 -l 715 80211be-2024.pdf tables_raw.txt   # printed pages 687-714
    python tools/extract_80211be_tables.py tables_raw.txt data/patterns [--verified]

Tables read (Clause 36.3.2):
    36-5/36-6/36-7     data and pilot subcarrier indices for RUs, 80/160/320 MHz
    36-10/36-11/36-12  small size MRUs (52+26, 106+26) in OFDMA 80/160/320 MHz
    36-13/36-14/36-15  large size MRUs in OFDMA and non-OFDMA 80/160/320 MHz

The script fails loudly when the parsed tables disagree with facts the standard states elsewhere
(tone counts per RU size, numbers of allowed large MRUs in 36.3.2.2.3.2). Generated files carry
``verified: false`` unless ``--verified`` is given; pass it only after a person has checked the
tables against the PDF.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

STD = "IEEE Std 802.11be-2024"

RU_TABLES = {"36-5": 80, "36-6": 160, "36-7": 320}
SMALL_MRU_TABLES = {"36-10": 80, "36-11": 160, "36-12": 320}
LARGE_MRU_TABLES = {"36-13": 80, "36-14": 160, "36-15": 320}

SIZE_TONES = {"26": 26, "52": 52, "106": 106, "242": 242, "484": 484, "996": 996,
              "2x996": 1992, "4x996": 3984}  # fmt: skip

# 36.3.2.2.3.2: "NOTE-996+484+242-tone MRU is not used in DL and UL OFDMA transmissions."
NON_OFDMA_MRU_TYPES = {"996+484+242"}

_JUNK = re.compile(
    r"Copyright|Authorized licensed use|IEEE Standard for Information|Part 11: Wireless"
    r"|Amendment 2: Enhancements|^\d{3}$"
)
_CAPTION = re.compile(r"^Table (36-\d+)—")
_NUM = re.compile(r"([–\-]*)\s*(\d+)")


def split_tables(lines: list[str]) -> dict[str, list[str]]:
    """Group lines by table; '(continued)' captions sit at the page bottom, so ignore them."""
    current: str | None = None
    out: dict[str, list[str]] = {}
    for line in lines:
        line = line.strip()
        if not line or _JUNK.search(line):
            continue
        m = _CAPTION.match(line)
        if m:
            if "(continued)" not in line:
                current = m.group(1)
            continue
        if current is not None:
            out.setdefault(current, []).append(line)
    return out


def parse_ranges(body: str) -> list[list[int]]:
    """'–500: –259, –253: –12' -> [[-500, -259], [-253, -12]] (any dash run is a minus sign)."""
    nums = [(-1 if sign else 1) * int(d) for sign, d in _NUM.findall(body)]
    if len(nums) % 2:
        raise ValueError(f"odd number of bounds in [{body}]")
    return [[nums[i], nums[i + 1]] for i in range(0, len(nums), 2)]


def parse_ru_table(lines: list[str]) -> tuple[list[dict[str, object]], dict[str, list[int]]]:
    text = " ".join(lines)
    header = re.compile(r"\b(26|52|106|242|484|996|[24]×996)-\s?tone\s+RU(?=\s+RU\s+\d)")
    entry = re.compile(r"\bRU (\d+) \[([^\]]*)\]")
    marks = [(m.start(), m.group(1).replace("×", "x")) for m in header.finditer(text)]
    rus: list[dict[str, object]] = []
    undefined: dict[str, list[int]] = {}
    for m in entry.finditer(text):
        size = [s for pos, s in marks if pos < m.start()][-1]
        idx = int(m.group(1))
        if "not defined" in m.group(2):
            undefined.setdefault(size, []).append(idx)
            continue
        rus.append({"size": size, "index": idx, "subcarriers": parse_ranges(m.group(2))})
    return rus, undefined


def mru_type(components: list[tuple[str, int]]) -> str:
    sizes = Counter(s for s, _ in components)
    parts = []
    for s in ("996", "484", "242", "106", "52", "26"):
        n = sizes.pop(s, 0)
        if n:
            parts.append(s if n == 1 else f"{n}x{s}")
    if sizes:
        raise ValueError(f"unexpected component sizes {dict(sizes)}")
    return "+".join(parts)


_COMP = r"(?:26|52|106|242|484|996)-tone RU \d+"
# A table row starts its line with "MRU n". The combination runs to ';' (large MRUs, followed by a
# frequency-order note) or to the end of the line (small MRUs). Figure labels such as
# "484+242-tone MRU 1" and prose never start a line with "MRU", so they are not picked up.
_MRU_ROW = re.compile(rf"^MRU (\d+) (Not defined|{_COMP}(?: \+ {_COMP})+)\s*(?:;.*)?$")


def parse_mru_table(lines: list[str], table: str) -> list[dict[str, object]]:
    comp = re.compile(r"\b(26|52|106|242|484|996)-tone RU (\d+)")
    mrus: list[dict[str, object]] = []
    for line in lines:
        if not re.match(r"^MRU \d+ ", line):
            continue
        m = _MRU_ROW.match(line)
        if m is None:
            raise ValueError(f"Table {table}: cannot parse row {line!r}")
        if m.group(2) == "Not defined":
            continue
        components = [(s, int(n)) for s, n in comp.findall(m.group(2))]
        kind = mru_type(components)
        mrus.append({
            "type": kind,
            "index": int(m.group(1)),
            "rus": [[s, n] for s, n in components],
            "ofdma": kind not in NON_OFDMA_MRU_TYPES,
            "source": f"{STD}, Table {table}",
        })  # fmt: skip
    return mrus


def check_rus(bw: int, rus: list[dict[str, object]]) -> None:
    for ru in rus:
        tones = sum(b - a + 1 for a, b in ru["subcarriers"])  # type: ignore[attr-defined]
        if tones != SIZE_TONES[str(ru["size"])]:
            raise ValueError(f"{bw} MHz RU {ru['size']}#{ru['index']}: {tones} tones")
    expected = {"26": 9 * bw // 20, "52": bw // 5, "106": bw // 10, "242": bw // 20,
                "484": bw // 40, "996": bw // 80}  # fmt: skip
    if bw >= 160:
        expected["2x996"] = bw // 160
    if bw == 320:
        expected["4x996"] = 1
    got = Counter(str(r["size"]) for r in rus)
    if dict(got) != expected:
        raise ValueError(f"{bw} MHz RU counts {dict(got)} != {expected}")


# Allowed large MRU counts stated in the text of 36.3.2.2.3.1-2 and implied per 80/160 subblock.
LARGE_COUNTS = {
    80: {"484+242": 4},
    160: {"484+242": 8, "996+484": 4, "996+484+242": 8},
    320: {"484+242": 16, "996+484": 8, "2x996+484": 12, "3x996": 4, "3x996+484": 8},
}


def emit(path: Path, header: list[str], entries: list[str]) -> None:
    path.write_text("\n".join(header + entries) + "\n", encoding="utf-8")


def flow(d: dict[str, object]) -> str:
    def val(v: object) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, str):
            return f'"{v}"'
        if isinstance(v, list):
            return "[" + ", ".join(val(x) for x in v) + "]"
        return str(v)

    return "  - {" + ", ".join(f"{k}: {val(v)}" for k, v in d.items()) + "}"


def main(raw_path: str, out_dir: str, verified: bool) -> None:
    tables = split_tables(Path(raw_path).read_text(encoding="utf-8").splitlines())
    out = Path(out_dir)
    note = "# Generated by tools/extract_80211be_tables.py. Do not edit by hand; re-run the script."
    for table, bw in RU_TABLES.items():
        rus, undefined = parse_ru_table(tables[table])
        check_rus(bw, rus)
        header = [note, f"bandwidth_mhz: {bw}", f'source: "{STD}, Table {table}"',
                  f"verified: {str(verified).lower()}", f"not_defined: {undefined}",
                  "rus:"]  # fmt: skip
        emit(out / f"ru_{bw}.yaml", header, [flow(r) for r in rus])
        print(f"ru_{bw}.yaml: {dict(Counter(str(r['size']) for r in rus))}, undefined {undefined}")

    for (small_t, bw), large_t in zip(SMALL_MRU_TABLES.items(), LARGE_MRU_TABLES, strict=True):
        small = parse_mru_table(tables[small_t], small_t)
        large = parse_mru_table(tables[large_t], large_t)
        counts = Counter(str(m["type"]) for m in large)
        if dict(counts) != LARGE_COUNTS[bw]:
            raise ValueError(f"{bw} MHz large MRU counts {dict(counts)} != {LARGE_COUNTS[bw]}")
        mrus = small + large
        keys = [(m["type"], m["index"]) for m in mrus]
        if len(set(keys)) != len(keys):
            raise ValueError(f"{bw} MHz: duplicate MRU (type, index)")
        header = [note, f"bandwidth_mhz: {bw}",
                  f'sources: ["{STD}, Table {small_t}", "{STD}, Table {large_t}"]',
                  f"verified: {str(verified).lower()}",
                  "# ofdma: false marks MRU types not used in DL/UL OFDMA (36.3.2.2.3.2 NOTE).",
                  "mrus:"]  # fmt: skip
        emit(out / f"mru_{bw}.yaml", header, [flow(m) for m in mrus])
        print(f"mru_{bw}.yaml: {dict(Counter(str(m['type']) for m in mrus))}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--verified"]
    if len(args) != 2:
        sys.exit(__doc__)
    main(args[0], args[1], verified="--verified" in sys.argv[1:])
