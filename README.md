# MRU-CoRA

Research code for *MRU-Aware Resource Allocation for Coordinated OFDMA in Multi-AP Wi-Fi Networks*.

## Problem and approach

Several Wi-Fi 7 (IEEE 802.11be) access points (APs) in one office share one wide channel (160 or
320 MHz). With OFDMA, each transmission is cut into frequency pieces called **resource units (RUs)**
and every device gets a piece. The question is how to give out the pieces so that **no device is left
behind**: we maximise the throughput of the slowest device (max-min fairness), and also report total
throughput and fairness.

- **RU/MRU.** Earlier Wi-Fi gives each device one RU. Wi-Fi 7 adds **multiple resource units (MRUs)**:
  two RUs combined for one device (e.g. 52 + 26 tones). This lets a device get an in-between size
  instead of the next full RU, so less of the channel is wasted. We use every RU and MRU the standard
  allows (IEEE Std 802.11be-2024, Clause 36), taken from the standard's tables in `data/patterns/`.
- **Coordinated resource allocation (CoRA).** Instead of each AP getting a fixed share of the channel,
  the APs plan the channel together, so an AP with many devices can get more of it. Coordination costs
  time before each transmission, so we also test how much of this overhead it can afford.
- **MRU-CoRA** is our algorithm for the joint plan. It works in three phases:
  1. group the devices that can safely transmit at the same time;
  2. find the highest common rate every device can reach, giving each device the smallest RU or MRU
     that achieves it;
  3. hand the leftover pieces to devices.

  An exact optimiser (an integer linear program, ILP) gives the best possible answer as a yardstick,
  and four simpler methods serve as baselines.

The network is the IEEE TGax enterprise office: 4 ceiling APs 10 m apart and 32 devices placed at
random, with path loss, walls and shadowing. Every result is averaged over 200 random layouts,
generated from a fixed seed (2026), and every method sees the same layouts.

## Reproducing the results

Python 3.11 or newer (tested with Python 3.14, NumPy 2.5, pandas 3.1, OR-Tools 9.15, Matplotlib 3.11).
Every command below runs from the repository folder. By default, the experiments use all CPU cores
but two (`--procs N` to change).

### 1. Install and test

Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q
```

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m pytest -q
```

If PowerShell refuses to run `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

### 2. Run the experiments and build the figures and tables

Linux, in one step (runs only the parts whose results are missing, then builds the figures):

```bash
./make_paper_figures.sh
```

Linux or Windows, step by step (the same commands work in bash and PowerShell):

```bash
python -m mrucora.run --config configs/e1_mru_gain.yaml        # E1: gain from MRUs (about 10 s)
python -m mrucora.run --config configs/e2_coord_gain.yaml      # E2: gain from coordination (about 10 s)
python tools/heuristic_gap.py                                  # MRU-CoRA vs ILP, up to 16 devices (about 20 s)
python -m mrucora.run --config configs/g3_optimality_n32.yaml  # MRU-CoRA vs ILP, 32 devices (about 35 min)
python -m mrucora.plots                                        # figures and tables
```

Run times are for 10 parallel processes. The 32-device ILP check takes most of the time; with fewer
cores it takes longer.

Optional checks that are not used in the figures:

```bash
python tools/summarize_e1_e2.py          # E1/E2 summary tables printed to the terminal
python tools/ilp_scaling.py              # ILP solve times for 2-4 APs and 4-16 devices
python tools/heuristic_gap.py --seed 7   # MRU-CoRA vs ILP on the development seed
```

### Where the output goes

- **Raw results:** `results/<experiment>/results.csv`, with one row per layout and method.
  The runner will not overwrite an existing `results.csv`; use `--force`, or pass another `--out`.
- **Figures and tables:** `figures/paper/`.
  - `fig_*.pdf` and `fig_*.png` are sized for an IEEE column.
  - `tab_*.tex` are LaTeX tables and need the `booktabs` and `array` packages.
  - `tab_*.csv` are the same tables as plain CSV.

### What should match

Rebuilding on the same machine gives byte-identical figures and tables. On another machine or
operating system, every number should match except the run times in `tab_optimality`, which depend on
the hardware. Text files can also differ in line endings on Windows.

## Results

All numbers are for the 4-AP office with 32 devices, averaged over 200 layouts.

| | Result |
|---|---|
| **MRUs (E1)** | The slowest device gets 33.5 % more throughput at 160 MHz (28.3 vs 21.2 Mb/s) and 22.5 % more at 320 MHz. It is better in 199/200 and 194/200 layouts. Total throughput rises 15.1 % and 10.8 %. |
| **Coordination (E2, 160 MHz)** | Compared with a fixed per-AP channel share, the slowest device gets 72.9 % more (better in all 200 layouts), and Jain's fairness index rises from 0.83 to 0.97. Total throughput gains only 2.5 %. |
| **Coordination overhead** | The fairness gain holds up to about 2.3 ms of overhead per 5.484 ms transmission. The total-throughput gain is gone at about 0.14 ms. |
| **Against prior work** | The slowest device gets about a third more than with the greedy coordinated method of earlier research (28.3 vs 21.4 Mb/s). |
| **Optimality** | MRU-CoRA reaches the proven optimum in every tested case: 480 networks with up to 16 devices, and 400 with 32. It takes about 40-110 ms, against about 7-55 s for the ILP. Without MRUs, the same method reaches the optimum in about 1 % of the 32-device cases. |

Limits:
- one office scenario;
- devices always have data waiting (full buffer);
- no latency or mobility;
- "optimal" means optimal for this model.
