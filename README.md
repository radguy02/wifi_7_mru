# MRU-CoRA

Research code for *MRU-Aware Resource Allocation for Coordinated OFDMA in Multi-AP Wi-Fi Networks*.

It simulates downlink resource allocation where several Wi-Fi 7 (802.11be) APs in one TGax enterprise office share
one wide channel. Each experiment draws random network snapshots (station positions, path loss, SINR, conflict
graph). It then compares an exact ILP, the three-phase heuristic MRU-CoRA and several baselines on throughput,
fairness, spectrum use and runtime.

The build plan is in `PLAN.md`, conventions in `CLAUDE.md`, the original research design in
`MRU-Aware Coordinated OFDMA Research Plan.md`, and standard facts, modelling decisions and results for the
paper in `RESEARCH_NOTES.md`.

## Install

Python 3.11 or newer.

```bash
uv venv .venv && uv pip install -e ".[dev]"      # with uv
# or: python -m venv .venv && .venv/bin/pip install -e ".[dev]"
source .venv/bin/activate
```

## Check

```bash
pytest -q                               # tests
ruff check . && ruff format --check .   # lint + format
mypy src/mrucora                        # types
```

## Run

```bash
# Experiments (paper): E1 MRU gain, E2 coordination gain + overhead sweep
python -m mrucora.run --config configs/e1_mru_gain.yaml --procs 10    # -> results/e1_mru_gain/
python -m mrucora.run --config configs/e2_coord_gain.yaml --procs 10  # -> results/e2_coord_gain/
python tools/summarize_e1_e2.py                                       # tables from those CSVs

# Gates: ILP solve times (G2) and MRU-CoRA vs the ILP (G3)
python tools/ilp_scaling.py                 # -> results/m3_ilp_scaling/scaling.csv
python tools/heuristic_gap.py               # -> results/m4_gap/gap_eval.csv (seed 2026)
python tools/heuristic_gap.py --seed 7      # -> results/m4_gap/gap_dev_seed7.csv (development seed)
python -m mrucora.run --config configs/g3_optimality_n32.yaml --procs 10  # G3 at 32 stations (~30 min)
```

The runner refuses to overwrite an existing `results.csv` (pass `--force` or another `--out`). Figures (M8) are
not built yet.

## Layout

```
src/mrucora/   phy/ (tones, patterns, MCS, channel)  net/ (topology, conflict graph)
               alloc/ (model, ILP, heuristic/, baselines/)  eval/ (metrics, schemes, runner)  run.py (CLI)
data/patterns/ RU/MRU pattern tables per bandwidth, from IEEE Std 802.11be-2024 Clause 36
configs/       base_enterprise.yaml + one YAML per experiment (e1_mru_gain, e2_coord_gain, g3_optimality_n32)
tests/         mirrors src/
tools/         extract_80211be_tables.py (regenerates data/patterns), ilp_scaling.py (G2),
               heuristic_gap.py (G3), summarize_e1_e2.py (E1/E2 tables)
results/       raw CSV output, regenerated from configs and tools (gitignored)
figures/paper/ final paper figures (M8)
```
