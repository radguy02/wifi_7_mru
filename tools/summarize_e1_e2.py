"""Summary tables for E1 and E2, computed from results.csv only (CLAUDE.md: numbers from CSVs).

Means with 95 % confidence intervals (normal approximation, 1.96 standard errors). Gains are
paired: every scheme sees the same topologies, so the gain is the mean of per-topology
differences, and the relative gain is that mean divided by the reference scheme's mean.

    python tools/summarize_e1_e2.py [--results results]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["min_mbps", "total_mbps", "mean_mbps", "jain"]
SCENARIO = {"base_residential.yaml": "residential", "base_enterprise.yaml": "enterprise"}


def ci(x: pd.Series) -> str:
    """'mean ± half-width' of a 95 % confidence interval."""
    x = x.dropna()
    half = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
    return f"{x.mean():.2f} ± {half:.2f}"


def paired_gain(df: pd.DataFrame, keys: list[str], a: str, b: str, metric: str) -> pd.DataFrame:
    """Per group: mean of (a - b) per topology with CI, and the relative gain in %."""
    wide = df.pivot_table(index=[*keys, "index"], columns="scheme", values=metric)
    diff = (wide[a] - wide[b]).rename("diff")
    out = []
    for g, d in diff.groupby(level=list(range(len(keys)))):
        ref = wide.loc[d.index, b].mean()
        half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
        rel = 100 * d.mean() / ref if ref > 0 else float("nan")
        out.append({**dict(zip(keys, g if isinstance(g, tuple) else (g,), strict=True)),
                    "n": len(d), f"{metric} gain": f"{d.mean():.2f} ± {half:.2f}",
                    "relative %": f"{rel:.1f} ± {100 * half / ref:.1f}" if ref > 0 else "n/a",
                    "a better / equal / worse": f"{(d > 1e-9).sum()}/{(d.abs() <= 1e-9).sum()}"
                                                f"/{(d < -1e-9).sum()}"})  # fmt: skip
    return pd.DataFrame(out)


def per_scheme(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for g, d in df.groupby([*keys, "scheme"], sort=False):
        rows.append({**dict(zip([*keys, "scheme"], g, strict=True)), "n": len(d),
                     **{m: ci(d[m]) for m in METRICS}})  # fmt: skip
    return pd.DataFrame(rows)


def load_group(n: int) -> str:
    return "light (<=5)" if n <= 5 else "medium (6-7)" if n <= 7 else "heavy (>=8)"


def e1(path: Path) -> None:
    df = pd.read_csv(path)
    df["scenario"] = df["extends"].map(SCENARIO)
    df["bw"] = df["phy.bandwidth_mhz"]
    df["load"] = df["max_stas_per_ap"].map(load_group)
    print("\n### E1: per scheme (mean ± 95% CI over topologies; Mb/s)\n")
    print(per_scheme(df, ["scenario", "bw"]).to_string(index=False))
    for metric in ("min_mbps", "total_mbps"):
        print(f"\n### E1: MRU gain, MRU-CoRA - Co-OFDMA without MRU ({metric}, paired)\n")
        print(paired_gain(df, ["scenario", "bw"], "mrucora", "co_ofdma_no_mru", metric)
              .to_string(index=False))  # fmt: skip
    print("\n### E1: MRU gain in worst-station throughput by load of the busiest AP\n")
    print(paired_gain(df, ["scenario", "bw", "load"], "mrucora", "co_ofdma_no_mru", "min_mbps")
          .to_string(index=False))  # fmt: skip


def e2(path: Path) -> None:
    df = pd.read_csv(path)
    df["scenario"] = df["extends"].map(SCENARIO)
    df["overhead_ms"] = df["traffic.coord_overhead_ms"]
    print("\n### E2: per scheme (mean ± 95% CI over topologies; Mb/s)\n")
    print(per_scheme(df, ["scenario", "overhead_ms"]).to_string(index=False))
    for metric in ("min_mbps", "total_mbps"):
        print(f"\n### E2: coordination gain, MRU-CoRA - per-AP MRU ({metric}, paired)\n")
        print(paired_gain(df, ["scenario", "overhead_ms"], "mrucora", "per_ap_mru", metric)
              .to_string(index=False))  # fmt: skip
    print("\n### E2: break-even overhead (MRU-CoRA mean = per-AP MRU mean)\n")
    rows = []
    zero = df[df.overhead_ms == 0]
    txop_ms = 5.484  # base configs, traffic.txop_ms
    for sc, d in zero.groupby("scenario"):
        for metric in ("min_mbps", "total_mbps", "mean_mbps"):
            c = d[d.scheme == "mrucora"][metric].mean()
            p = d[d.scheme == "per_ap_mru"][metric].mean()
            o = txop_ms * (1 - p / c) if c > 0 else float("nan")
            rows.append({"scenario": sc, "metric": metric, "MRU-CoRA at o=0": round(c, 2),
                         "per-AP MRU": round(p, 2), "break-even o (ms)": round(o, 3)})  # fmt: skip
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    e1(args.results / "e1_mru_gain" / "results.csv")
    e2(args.results / "e2_coord_gain" / "results.csv")


if __name__ == "__main__":
    main()
