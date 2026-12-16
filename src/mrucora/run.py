"""Command line: run one experiment file.

python -m mrucora.run --config configs/e1_mru_gain.yaml [--out results/e1_mru_gain]
                      [--procs 10] [--topologies 5]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from mrucora.eval.runner import run_experiment


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run."""
    ap = argparse.ArgumentParser(description="Run an MRU-CoRA experiment.")
    ap.add_argument("--config", type=Path, required=True, help="experiment YAML")
    ap.add_argument("--out", type=Path, default=None, help="default: results/<config stem>")
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--topologies", type=int, default=None, help="override n_topologies (tests)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing results.csv")
    args = ap.parse_args(argv)
    out = args.out or Path("results") / args.config.stem
    if (out / "results.csv").exists() and not args.force:
        ap.error(f"{out}/results.csv exists; choose another --out (results are never overwritten "
                 "silently) or pass --force")  # fmt: skip
    run_experiment(args.config, out, procs=args.procs, n_topologies=args.topologies, progress=True)


if __name__ == "__main__":
    main()
