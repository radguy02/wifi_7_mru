"""Experiment runner (PLAN 6.2): expand a sweep, run every scheme on every topology, write CSVs.

Experiment file (YAML):

    extends: base_residential.yaml   # base config, path relative to this file
    name: e1_mru_gain                # any field of the base may be overridden (nested mapping)
    schemes: [mrucora, co_ofdma_no_mru]
    sweep:                           # dotted field -> list of values; cartesian product
      phy.bandwidth_mhz: [80, 160]
      extends: [base_residential.yaml, base_enterprise.yaml]   # optional: sweep the base itself

Every sweep point becomes a full config that passes the strict loader (``config_from_dict``).
All points share the root seed, so topology ``index`` is the same drop wherever the swept fields
do not change the drop: schemes and points are compared on paired instances.

Outputs in ``out_dir``:
- ``results.csv``: one row per (point, topology, scheme) with the swept values, the load of the
  busiest and quietest AP of that topology (stations associated; used to group results by the
  natural load imbalance, E1), all metrics (``eval.metrics``), the gap to the ILP when the ILP is
  among the schemes, and the config hash.
  It contains no timings, so re-running the same experiment reproduces it byte for byte.
- ``timing.csv``: run time of every (point, topology, scheme) in ms (machine dependent).
- ``points.yaml``: the full resolved config of every point.
"""

from __future__ import annotations

import csv
import itertools
import math
import time
from collections.abc import Iterable, Mapping
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mrucora.alloc.model import build_problem, validate
from mrucora.config import ExperimentCfg, config_from_dict, config_hash, config_to_dict
from mrucora.eval.metrics import compute_metrics
from mrucora.eval.schemes import get_scheme

METRIC_FIELDS = [
    "min_mbps", "total_mbps", "mean_mbps", "jain", "spectrum_util", "occupancy", "n_served",
    "plan_min_mbps", "plan_total_mbps",
]  # fmt: skip


class ExperimentError(ValueError):
    """Malformed experiment file."""


def _deep_merge(base: dict[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _set_dotted(data: dict[str, Any], key: str, value: Any) -> None:
    *parents, leaf = key.split(".")
    node = data
    for p in parents:
        if not isinstance(node.get(p), dict):
            raise ExperimentError(f"sweep key {key!r}: {p!r} is not a section")
        node = node[p]
    if leaf not in node:
        raise ExperimentError(f"sweep key {key!r}: no field {leaf!r}")
    node[leaf] = value


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ExperimentError(f"{path}: expected a mapping")
    return data


def expand(path: str | Path) -> tuple[list[str], list[tuple[dict[str, Any], ExperimentCfg]]]:
    """(swept keys, [(swept values, full config)]) for an experiment file, in sweep order."""
    path = Path(path)
    spec = _load_yaml(path)
    sweep = spec.pop("sweep", {}) or {}
    if not isinstance(sweep, dict) or not all(isinstance(v, list) and v for v in sweep.values()):
        raise ExperimentError("sweep must map field names to non-empty lists")
    default_base = spec.pop("extends", None)
    keys = list(sweep)
    points = []
    for values in itertools.product(*(sweep[k] for k in keys)):
        point = dict(zip(keys, values, strict=True))
        base_name = point.get("extends", default_base)
        data = _load_yaml(path.parent / str(base_name)) if base_name else {}
        data = _deep_merge(data, spec)
        for k, v in point.items():
            if k != "extends":
                _set_dotted(data, k, v)
        cfg = config_from_dict(data)
        for s in cfg.schemes:
            get_scheme(s)  # unknown names fail before anything runs
        points.append((point, cfg))
    return keys, points


def run_instance(job: tuple[int, ExperimentCfg, int]) -> tuple[int, int, list[dict[str, Any]]]:
    """All schemes on one topology of one point: (point, index, rows with a 'time_ms' entry)."""
    p_idx, cfg, index = job
    prob = build_problem(cfg, index)
    load = np.bincount(prob.topology.assoc, minlength=prob.topology.n_aps)
    rows: list[dict[str, Any]] = []
    for name in cfg.schemes:
        scheme = get_scheme(name)
        t0 = time.perf_counter()
        alloc, status = scheme.run(prob, cfg.alloc)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        validate(prob, alloc)
        m = compute_metrics(prob, alloc, scheme.coordinated, cfg.traffic.coord_overhead_ms)
        rows.append({"scheme": name, "status": status, "coordinated": scheme.coordinated,
                     "max_stas_per_ap": int(np.max(load)), "min_stas_per_ap": int(np.min(load)),
                     **m.as_dict(), "time_ms": elapsed_ms})  # fmt: skip
    ilp = next((r for r in rows if r["scheme"] == "ilp"), None)
    for r in rows:
        if ilp is None:
            r["gap_to_ilp_pct"] = math.nan
        elif ilp["plan_min_mbps"] <= 0:
            r["gap_to_ilp_pct"] = 0.0
        else:
            r["gap_to_ilp_pct"] = 100 * (1 - r["plan_min_mbps"] / ilp["plan_min_mbps"])
    return p_idx, index, rows


def run_experiment(
    path: str | Path,
    out_dir: str | Path,
    procs: int = 1,
    n_topologies: int | None = None,
    progress: bool = False,
) -> Path:
    """Run an experiment file; returns the path of ``results.csv``."""
    keys, points = expand(path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "points.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(
            [
                {"point": pt, "config_hash": config_hash(c), "config": config_to_dict(c)}
                for pt, c in points
            ],
            fh,
            sort_keys=False,
        )
    jobs = [
        (i, cfg, idx)
        for i, (_, cfg) in enumerate(points)
        for idx in range(n_topologies or cfg.n_topologies)
    ]
    results: dict[tuple[int, int], list[dict[str, Any]]] = {}
    t0 = time.perf_counter()

    def collect(done_iter: Iterable[tuple[int, int, list[dict[str, Any]]]]) -> None:
        for done, (i, idx, rows) in enumerate(done_iter, 1):
            results[i, idx] = rows
            if progress and done % 500 == 0:
                print(f"{done}/{len(jobs)} instances, {time.perf_counter() - t0:.0f} s")

    if procs > 1:
        with Pool(procs) as pool:
            collect(pool.imap_unordered(run_instance, jobs))
    else:
        collect(map(run_instance, jobs))

    head = [*keys, "index", "max_stas_per_ap", "min_stas_per_ap", "scheme", "status", "coordinated",
            *METRIC_FIELDS, "gap_to_ilp_pct", "config_hash"]  # fmt: skip
    res_path, tim_path = out / "results.csv", out / "timing.csv"
    with res_path.open("w", newline="") as fr, tim_path.open("w", newline="") as ft:
        wr, wt = csv.writer(fr), csv.writer(ft)
        wr.writerow(head)
        wt.writerow([*keys, "index", "scheme", "time_ms"])
        for (i, idx), rows in sorted(results.items()):
            point, cfg = points[i]
            vals = [point[k] for k in keys]
            h = config_hash(cfg)
            for r in rows:
                wr.writerow([*vals, idx, r["max_stas_per_ap"], r["min_stas_per_ap"],
                             r["scheme"], r["status"], r["coordinated"],
                             *(r[f] for f in METRIC_FIELDS), r["gap_to_ilp_pct"], h])  # fmt: skip
                wt.writerow([*vals, idx, r["scheme"], f"{r['time_ms']:.3f}"])
    if progress:
        print(f"{len(jobs)} instances in {time.perf_counter() - t0:.0f} s -> {res_path}")
    return res_path
