"""PLAN task 3.3: ILP solve times for N = 4..16 stations, 80/160 MHz, M = 2..4 APs (gate G2).

Every point starts from a base config (residential or enterprise) with bandwidth, n_aps and n_stas
overridden; topology indices 0..seeds-1 of that config are solved for each objective with one
CP-SAT worker and the config's time limit. One CSV row per solve; a summary table is printed.

    python tools/ilp_scaling.py --out results/m3_ilp_scaling [--seeds 20] [--procs 10]
"""

from __future__ import annotations

import argparse
import csv
import itertools
import logging
import os
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import pandas as pd

from mrucora.alloc.ilp import solve_ilp
from mrucora.alloc.model import build_problem, validate
from mrucora.config import config_from_dict, config_hash, config_to_dict, load_config

ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
    "scenario", "bandwidth_mhz", "n_aps", "n_stas", "index", "objective", "status",
    "solve_time_s", "objective_mbps", "bound_mbps", "n_vars", "n_constraints", "n_conflict_edges",
    "n_served", "config_hash",
]  # fmt: skip


def solve_point(job: tuple[str, int, int, int, int, str]) -> dict[str, Any]:
    """Build one instance and solve it; returns a CSV row."""
    scenario, bw, m, n, index, kind = job
    data = config_to_dict(load_config(ROOT / "configs" / f"base_{scenario}.yaml"))
    data["phy"]["bandwidth_mhz"] = bw
    data["topology"]["n_aps"] = m
    data["topology"]["n_stas"] = n
    data["alloc"]["objective"] = kind
    data["alloc"]["ilp_workers"] = 1
    cfg = config_from_dict(data)
    prob = build_problem(cfg, index)
    res = solve_ilp(prob, cfg.alloc)
    if res.status in ("OPTIMAL", "FEASIBLE"):
        validate(prob, res.allocation)
    return {
        "scenario": scenario, "bandwidth_mhz": bw, "n_aps": m, "n_stas": n, "index": index,
        "objective": kind, "status": res.status, "solve_time_s": round(res.solve_time_s, 4),
        "objective_mbps": res.objective_bps / 1e6, "bound_mbps": res.bound_bps / 1e6,
        "n_vars": res.n_vars, "n_constraints": res.n_constraints,
        "n_conflict_edges": prob.conflict.number_of_edges(),
        "n_served": len(res.allocation.pairs), "config_hash": config_hash(cfg),
    }  # fmt: skip


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Median / p90 / max solve time and optimality count per (objective, bandwidth, N)."""
    g = df.groupby(["objective", "bandwidth_mhz", "n_stas"])
    return pd.DataFrame(
        {
            "solves": g.size(),
            "optimal": g["status"].apply(lambda s: int((s == "OPTIMAL").sum())),
            "median_s": g["solve_time_s"].median().round(2),
            "p90_s": g["solve_time_s"].quantile(0.9).round(2),
            "max_s": g["solve_time_s"].max().round(2),
            "median_vars": g["n_vars"].median(),
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "m3_ilp_scaling")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    jobs = list(
        itertools.product(
            ["residential", "enterprise"], [80, 160], [2, 3, 4], [4, 8, 12, 16],
            range(args.seeds), ["maxmin", "sum"],
        )
    )  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "scaling.csv"
    t0 = time.perf_counter()
    with path.open("w", newline="") as fh, Pool(args.procs) as pool:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for i, row in enumerate(pool.imap_unordered(solve_point, jobs), 1):
            writer.writerow(row)
            fh.flush()
            if i % 100 == 0:
                print(f"{i}/{len(jobs)} solves, {time.perf_counter() - t0:.0f} s", flush=True)
    df = pd.read_csv(path)
    with pd.option_context("display.width", 140, "display.max_rows", 200):
        print(summarize(df).to_string())
        print("\nstatus counts:", df["status"].value_counts().to_dict())
        print(f"wall time {time.perf_counter() - t0:.0f} s, rows {len(df)} -> {path}")


if __name__ == "__main__":
    main()
