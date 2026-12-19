#!/usr/bin/env bash
# Regenerate every paper figure and table from the configs (PLAN 8.3).
#
#   ./make_paper_figures.sh            # uses $PROCS worker processes (default 10)
#
# Each experiment or tool runs only when its output is missing, so the script can resume; delete a
# folder under results/ to redo that step. From a clean clone everything runs: about 35 min on
# 10 cores, almost all of it the 32-station ILP check (g3_optimality_n32). The figures and every
# table value except run times are then byte-identical; run times depend on the machine and load.
set -euo pipefail
cd "$(dirname "$0")"
PROCS="${PROCS:-10}"
PY="${PYTHON:-python}"
REV="$(git rev-parse HEAD 2>/dev/null || echo unknown)"

experiment() {  # $1 = config stem; output in results/$1
    if [[ -f "results/$1/results.csv" ]]; then
        echo "results/$1 exists, skipped"
    else
        "$PY" -m mrucora.run --config "configs/$1.yaml" --procs "$PROCS"
        echo "$REV" > "results/$1/code_version.txt"
    fi
}

experiment e1_mru_gain        # E1: gain from MRUs
experiment e2_coord_gain      # E2: gain from coordination, overhead sweep
experiment g3_optimality_n32  # MRU-CoRA vs ILP on the E1/E2 networks (slow)
experiment interference       # APs 10-25 m apart, 32/48/64 stations (about 90 s)

if [[ -f results/m4_gap/gap_eval.csv ]]; then  # MRU-CoRA vs ILP, N <= 16
    echo "results/m4_gap/gap_eval.csv exists, skipped"
else
    "$PY" tools/heuristic_gap.py --procs "$PROCS"
    echo "$REV" > results/m4_gap/code_version.txt
fi

"$PY" -m mrucora.plots --results results --out figures/paper
