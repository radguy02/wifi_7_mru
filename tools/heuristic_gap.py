"""PLAN gate G3: MRU-CoRA (and its ablations) against the exact ILP for N = 4..16.

Grid: enterprise x 80/160 MHz x M = 2, 3, 4 x N = 4, 8, 12, 16 x ``--topologies``
topologies, objective max-min. The ``--seed`` option overrides the configs' root seed: seed 7 is
the development seed used while designing MRU-CoRA; G3 is reported on the configs' own seed (2026).
One CSV row per (instance, scheme) with run time and worst-station and total throughput (Mb/s),
both at planning rates (``min_mbps``, ``sum_mbps``: the ILP's model, interference-free) and at
realized rates (``real_min_mbps``, ``real_sum_mbps``: SINR with every AP that serves a station on
the same units). The ILP's planning optimum bounds every allocation's realized worst station from
above; where no stations of different APs may share units the two coincide (RESEARCH_NOTES §14).

    python tools/heuristic_gap.py --out results/m4_gap [--seed 7] [--topologies 20]
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import pandas as pd

from mrucora.alloc.heuristic.mrucora import solve_mrucora
from mrucora.alloc.ilp import solve_ilp
from mrucora.alloc.model import (
    Allocation,
    Problem,
    build_problem,
    objective,
    realized_rates_bps,
    validate,
)
from mrucora.config import config_from_dict, config_hash, config_to_dict, load_config

ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
    "scenario", "bandwidth_mhz", "n_aps", "n_stas", "index", "seed", "scheme", "status",
    "min_mbps", "sum_mbps", "real_min_mbps", "real_sum_mbps", "time_ms", "config_hash",
]  # fmt: skip
VARIANTS: dict[str, dict[str, Any]] = {
    "mrucora": {},
    "mrucora_no_phase3": {"phase3": False},
    "proportional_split": {"split": "proportional"},
    "co_ofdma_no_mru": {"mru": False, "phase3": False},
}


def _rates(prob: Problem, alloc: Allocation) -> dict[str, float]:
    """Planning and realized worst-station and total throughput (Mb/s)."""
    real = realized_rates_bps(prob, alloc) / 1e6
    return {"min_mbps": objective(prob, alloc, "maxmin") / 1e6,
            "sum_mbps": objective(prob, alloc, "sum") / 1e6,
            "real_min_mbps": float(min(real)), "real_sum_mbps": float(real.sum())}  # fmt: skip


def run_instance(job: tuple[str, int, int, int, int, int | None]) -> list[dict[str, Any]]:
    """ILP plus every heuristic variant on one instance."""
    scenario, bw, m, n, index, seed = job
    data = config_to_dict(load_config(ROOT / "configs" / f"base_{scenario}.yaml"))
    if seed is not None:
        data["seed"] = seed
    data["phy"]["bandwidth_mhz"] = bw
    data["topology"]["n_aps"] = m
    data["topology"]["n_stas"] = n
    data["alloc"]["objective"] = "maxmin"
    data["alloc"]["ilp_workers"] = 1
    cfg = config_from_dict(data)
    prob = build_problem(cfg, index)
    base = {
        "scenario": scenario, "bandwidth_mhz": bw, "n_aps": m, "n_stas": n, "index": index,
        "seed": cfg.seed, "config_hash": config_hash(cfg),
    }  # fmt: skip
    rows = []
    res = solve_ilp(prob, cfg.alloc)
    rows.append({**base, "scheme": "ilp", "status": res.status, **_rates(prob, res.allocation),
                 "time_ms": res.solve_time_s * 1e3})  # fmt: skip
    for name, kw in VARIANTS.items():
        h = solve_mrucora(prob, "maxmin", **kw)
        validate(prob, h.allocation)
        rows.append({**base, "scheme": name, "status": "VALID", **_rates(prob, h.allocation),
                     "time_ms": h.total_s * 1e3})  # fmt: skip
    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Gap (%) of each scheme's realized worst station to the ILP's planning optimum (a bound),
    per scheme and (bandwidth, N); the ILP's own allocation is scored the same way."""
    ilp = df[df.scheme == "ilp"].set_index(
        ["scenario", "bandwidth_mhz", "n_aps", "n_stas", "index"]
    )
    out = []
    for scheme, g in df.groupby("scheme"):
        g = g.set_index(ilp.index.names)
        ref = ilp.loc[g.index, "min_mbps"]
        gap = (1 - g["real_min_mbps"] / ref.where(ref > 0)).fillna(0.0) * 100
        sgap = (1 - g["real_sum_mbps"] / ilp.loc[g.index, "sum_mbps"]) * 100
        t = pd.DataFrame({"gap": gap, "sum_gap": sgap, "ms": g["time_ms"]}).reset_index()
        for (bw, n), h in t.groupby(["bandwidth_mhz", "n_stas"]):
            out.append({
                "scheme": scheme, "bandwidth_mhz": bw, "n_stas": n, "instances": len(h),
                "gap_median_%": round(h.gap.median(), 2),
                "gap_mean_%": round(h.gap.mean(), 2),
                "gap_max_%": round(h.gap.max(), 2),
                "optimal_share": round((h.gap < 1e-9).mean(), 3),
                "sum_gap_median_%": round(h.sum_gap.median(), 2),
                "ms_median": round(h.ms.median(), 2),
            })  # fmt: skip
    return pd.DataFrame(out).set_index(["scheme", "bandwidth_mhz", "n_stas"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "m4_gap")
    ap.add_argument("--seed", type=int, default=None, help="override root seed (7 = development)")
    ap.add_argument("--topologies", type=int, default=20)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    jobs = list(
        itertools.product(
            ["enterprise"], [80, 160], [2, 3, 4], [4, 8, 12, 16],
            range(args.topologies), [args.seed],
        )
    )  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    tag = "dev_seed7" if args.seed == 7 else f"seed{args.seed}" if args.seed else "eval"
    path = args.out / f"gap_{tag}.csv"
    t0 = time.perf_counter()
    with path.open("w", newline="") as fh, Pool(args.procs) as pool:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for i, rows in enumerate(pool.imap_unordered(run_instance, jobs), 1):
            writer.writerows(rows)
            fh.flush()
            if i % 200 == 0:
                print(f"{i}/{len(jobs)} instances, {time.perf_counter() - t0:.0f} s", flush=True)
    df = pd.read_csv(path)
    print("ILP status:", df[df.scheme == "ilp"].status.value_counts().to_dict())
    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print(summarize(df).to_string())
    print(f"wall time {time.perf_counter() - t0:.0f} s -> {path}")


if __name__ == "__main__":
    main()
