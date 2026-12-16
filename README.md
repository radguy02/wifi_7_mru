# MRU-CoRA

Research code for *MRU-Aware Resource Allocation for Coordinated OFDMA in Multi-AP Wi-Fi Networks*.

It simulates downlink resource allocation where several Wi-Fi 7 (802.11be) APs share one wide channel. Each
experiment draws random network snapshots (topology, path loss, SINR, conflict graph). It then compares an exact ILP,
the three-phase heuristic MRU-CoRA and several baselines on throughput, fairness, spectrum use and runtime.

The build plan is in `PLAN.md`, conventions in `CLAUDE.md`, the research design in
`MRU-Aware Coordinated OFDMA Research Plan.md`, and standard facts and modelling decisions for the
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
python -m mrucora.run --config configs/e1_mru_gain.yaml      # one experiment -> results/e1/*.csv
python -m mrucora.plots --results results/e1 --out figures/  # figures from saved CSVs
```

(The run and plot commands arrive with milestones M6 and M8.)

## Layout

```
src/mrucora/   phy/ (tones, patterns, MCS, channel)  net/ (topology, conflict graph)
               alloc/ (model, ILP, heuristic/, baselines/)  eval/ (metrics, runner)
data/patterns/ RU/MRU pattern tables per bandwidth, from IEEE Std 802.11be-2024 Clause 36
configs/       one YAML per experiment
tests/         mirrors src/
tools/         extract_80211be_tables.py: regenerates data/patterns from the standard's text
```
