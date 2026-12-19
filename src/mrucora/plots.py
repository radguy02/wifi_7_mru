"""Paper figures and tables (PLAN M8), built only from saved results.

    python -m mrucora.plots [--results results] [--out figures/paper]

Inputs (all under ``--results``, written by ``mrucora.run`` and ``tools/``):
    e1_mru_gain/          results.csv, points.yaml        E1 figures, E1 table, parameter table
    e2_coord_gain/        results.csv, points.yaml        E2 figure, E2 table, parameter table
    m4_gap/gap_eval.csv                                   optimality table, N <= 16
    g3_optimality_n32/    results.csv, timing.csv         optimality table, N = 32
    interference/         results.csv, points.yaml        interference figure and table

Every number comes from these files (CLAUDE.md: plots read CSVs). The one exception is the layout
figure, which draws topology 0 of the E1 configuration (stored in points.yaml) with the topology
model itself, since station positions are not a result.

Outputs: fig_*.pdf (vector, fonts embedded as TrueType for IEEE PDF eXpress) and fig_*.png
(300 dpi) at IEEE single-column width (3.5 in; the interference figure spans both columns,
7.16 in), tab_*.tex (LaTeX; needs the ``booktabs`` and
``array`` packages) and, for reading without LaTeX, tab_*.csv with the same numbers (plain ASCII;
mean and 95 % CI half-width in separate columns; the table's footnote as the last row).
Re-running on the same inputs gives byte-identical files (no timestamps in the PDF/PNG metadata).

Style: one fixed colour and marker per scheme in every figure (colours: the first five slots of
a categorical palette validated for colour-vision deficiency on white; markers give every line a
second, colour-free identity for grayscale print), hairline grid, values also in the tables.
MRU-CoRA's sharing ablations keep MRU-CoRA's colour and differ by line style and marker: they are
the same algorithm, so they get no hue of their own.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from mrucora.config import config_from_dict
from mrucora.eval.stats import mean_ci, paired_gain
from mrucora.net.topology import build_topology

# --- Style --------------------------------------------------------------------------------------

COLUMN_IN = 3.5
"""IEEE single-column width (inches)."""

TEXT_IN = 7.16
"""IEEE two-column (text) width (inches)."""

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

NAMES = {
    "ilp": "ILP",
    "mrucora": "MRU-CoRA",
    "co_ofdma_no_mru": "Co-OFDMA w/o MRU",
    "per_ap_mru": "Per-AP MRU",
    "equal_split": "Equal split",
    "greedy": "Greedy",
    "mrucora_no_phase3": "MRU-CoRA w/o Phase 3",
    "mrucora_proportional": "Proportional split",
    "proportional_split": "Proportional split",
    "mrucora_no_reuse": "MRU-CoRA, no sharing",
    "mrucora_naive_reuse": "MRU-CoRA, naive sharing",
}
"""Display name of each scheme (figures and tables)."""

COLORS = {
    "mrucora": "#257de0",
    "co_ofdma_no_mru": "#f47230",
    "per_ap_mru": "#00b894",
    "equal_split": "#f2a600",
    "greedy": "#ee7fac",
    "mrucora_no_reuse": "#257de0",
    "mrucora_naive_reuse": "#257de0",
}
"""Fixed colour per scheme, in categorical slot order (validated: no CVD or contrast check fails;
the four lighter hues are below 3:1 on white, so every line also carries a marker)."""

MARKERS = {
    "mrucora": "o",
    "co_ofdma_no_mru": "s",
    "per_ap_mru": "^",
    "equal_split": "D",
    "greedy": "v",
    "mrucora_no_reuse": "o",
    "mrucora_naive_reuse": "x",
}

LINESTYLES: dict[str, Any] = {
    "mrucora_no_reuse": (0, (4, 1.5)),
    "mrucora_naive_reuse": (0, (1, 1.2)),
}
"""Line style of MRU-CoRA's sharing ablations (every other scheme: solid)."""

E1_SCHEMES = ("mrucora", "co_ofdma_no_mru")
E2_SCHEMES = ("mrucora", "co_ofdma_no_mru", "per_ap_mru", "equal_split", "greedy")
INTERFERENCE_SCHEMES = ("mrucora", "mrucora_no_reuse", "mrucora_naive_reuse", "co_ofdma_no_mru",
                        "per_ap_mru", "greedy", "equal_split")  # fmt: skip

RC: dict[Any, Any] = {  # keys: matplotlib rcParams names
    "font.family": "DejaVu Sans",  # ships with matplotlib: identical output on every machine
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "grid.linestyle": "-",
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1.5,
    "lines.markersize": 4.5,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.hashsalt": "mrucora",
}


def _save(fig: Figure, out: Path, stem: str) -> list[Path]:
    """Write stem.pdf and stem.png without timestamps, then close the figure."""
    out.mkdir(parents=True, exist_ok=True)
    pdf, png = out / f"{stem}.pdf", out / f"{stem}.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None, "Producer": None,
                               "Creator": None})  # fmt: skip
    fig.savefig(png, dpi=300, metadata={"Software": None})
    plt.close(fig)
    return [pdf, png]


def _line_style(s: str) -> dict[str, Any]:
    """Colour, marker and line style of scheme ``s`` for line plots."""
    kw: dict[str, Any] = {"color": COLORS[s], "marker": MARKERS[s],
                          "linestyle": LINESTYLES.get(s, "-"), "markeredgecolor": "white",
                          "markeredgewidth": 0.6}  # fmt: skip
    if s == "mrucora_no_reuse":  # hollow marker
        kw.update(markerfacecolor="white", markeredgecolor=COLORS[s], markeredgewidth=0.9)
    elif MARKERS[s] == "x":  # a line marker has no face: draw its edge in the line colour
        kw.update(markeredgecolor=COLORS[s], markeredgewidth=1.0)
    return kw


def _panel_label(ax: Axes, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=8, color=INK, pad=4)


# --- Loading ------------------------------------------------------------------------------------


def _results(path: Path) -> pd.DataFrame:
    return pd.read_csv(path / "results.csv")


def _points(path: Path) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = yaml.safe_load((path / "points.yaml").read_text())
    return data


def _cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(values)
    return x, np.arange(1, len(x) + 1) / len(x)


# --- Figures ------------------------------------------------------------------------------------


def fig_layout(e1_dir: Path, out: Path, index: int = 0) -> list[Path]:
    """System model: topology ``index`` of the E1 configuration (APs, stations, association)."""
    cfg = config_from_dict(_points(e1_dir)[0]["config"])
    topo = build_topology(cfg, index)
    side = cfg.topology.ap_spacing_m * 2  # 2 x 2 grid of cells (M = 4)
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(COLUMN_IN, COLUMN_IN * 0.86))
        ax.grid(False)
        ax.add_patch(Rectangle((0, 0), side, side, fill=False, ec=AXIS, lw=0.8))
        for n in range(topo.n_stas):
            a = int(topo.assoc[n])
            ax.plot([topo.sta_xyz_m[n, 0], topo.ap_xyz_m[a, 0]],
                    [topo.sta_xyz_m[n, 1], topo.ap_xyz_m[a, 1]],
                    color=AXIS, lw=0.6, zorder=1)  # fmt: skip
        ax.scatter(topo.sta_xyz_m[:, 0], topo.sta_xyz_m[:, 1], s=16, c=COLORS["mrucora"],
                   edgecolors="white", linewidths=0.8, zorder=3, label="Station (1 m)")  # fmt: skip
        ax.scatter(topo.ap_xyz_m[:, 0], topo.ap_xyz_m[:, 1], s=46, marker="^", c=INK,
                   edgecolors="white", linewidths=0.8, zorder=4,
                   label="AP (ceiling, 3 m)")  # fmt: skip
        for m in range(topo.n_aps):
            xy = (float(topo.ap_xyz_m[m, 0]), float(topo.ap_xyz_m[m, 1]))
            ax.annotate(f"AP{m + 1}", xy, xytext=(5, 4), textcoords="offset points", fontsize=7,
                        color=INK)  # fmt: skip
        ax.set_xlim(-0.5, side + 0.5)
        ax.set_ylim(-0.5, side + 0.5)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_xticks(np.arange(0, side + 1, 5))
        ax.set_yticks(np.arange(0, side + 1, 5))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, handletextpad=0.3,
                  columnspacing=1.2)  # fmt: skip
        fig.tight_layout(pad=0.3)
        return _save(fig, out, "fig_layout")


def fig_e1_bars(e1_dir: Path, out: Path) -> list[Path]:
    """E1: worst-station and total throughput with and without MRUs, per bandwidth (95 % CI)."""
    df = _results(e1_dir)
    bws = sorted(df["phy.bandwidth_mhz"].unique())
    panels = (("min_mbps", "(a) Worst-station throughput"), ("total_mbps", "(b) Total throughput"))
    width = 0.34
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(COLUMN_IN, 2.1))
        for ax, (metric, title) in zip(axes, panels, strict=True):
            top = 0.0
            for k, s in enumerate(E1_SCHEMES):
                stats = [mean_ci(df[(df["phy.bandwidth_mhz"] == bw) & (df.scheme == s)][metric])
                         for bw in bws]  # fmt: skip
                means = [m for m, _ in stats]
                halves = [h for _, h in stats]
                x = np.arange(len(bws)) + (k - 0.5) * width
                ax.bar(x, means, width * 0.92, color=COLORS[s], label=NAMES[s], zorder=2)
                ax.errorbar(x, means, yerr=halves, fmt="none", ecolor=INK, elinewidth=0.7,
                            capsize=1.8, capthick=0.7, zorder=3)  # fmt: skip
                top = max(top, max(m + h for m, h in stats))
            for i, bw in enumerate(bws):  # paired gain of MRU-CoRA over the no-MRU variant
                sub = df[df["phy.bandwidth_mhz"] == bw].pivot_table(
                    index="index", columns="scheme", values=metric
                )
                g = paired_gain(sub["mrucora"], sub["co_ofdma_no_mru"])
                m_top = max(mean_ci(sub[s])[0] + mean_ci(sub[s])[1] for s in E1_SCHEMES)
                ax.annotate(f"+{g.rel_pct:.1f}%", (i, m_top), xytext=(0, 3),
                            textcoords="offset points", ha="center", va="bottom", fontsize=7,
                            color=INK)  # fmt: skip
            ax.set_xticks(np.arange(len(bws)), [f"{bw} MHz" for bw in bws])
            ax.set_ylim(0, top * 1.18)
            ax.set_ylabel("Mb/s")
            ax.tick_params(axis="x", length=0)
            _panel_label(ax, title)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0),
                   handlelength=1.0, columnspacing=1.5)  # fmt: skip
        fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9), w_pad=1.2)
        return _save(fig, out, "fig_e1_mru_gain")


def fig_e1_cdf(e1_dir: Path, out: Path) -> list[Path]:
    """E1: distribution over topologies of the worst-station throughput, per bandwidth."""
    df = _results(e1_dir)
    bws = sorted(df["phy.bandwidth_mhz"].unique())
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(bws), figsize=(COLUMN_IN, 2.0), sharey=True)
        for i, (ax, bw) in enumerate(zip(np.atleast_1d(axes), bws, strict=True)):
            for s in E1_SCHEMES:
                v = df[(df["phy.bandwidth_mhz"] == bw) & (df.scheme == s)]["min_mbps"].to_numpy()
                x, y = _cdf(v)
                ax.step(x, y, where="post", color=COLORS[s], label=NAMES[s],
                        marker=MARKERS[s], markevery=max(1, len(x) // 4), markersize=3.5,
                        markeredgecolor="white", markeredgewidth=0.5)  # fmt: skip
            ax.set_ylim(0, 1.02)
            ax.grid(True, axis="x")
            _panel_label(ax, f"({'ab'[i]}) {bw} MHz")
        np.atleast_1d(axes)[0].set_ylabel("CDF over topologies")
        fig.supxlabel("Worst-station throughput (Mb/s)", fontsize=8, y=0.02)
        handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0),
                   columnspacing=1.5)  # fmt: skip
        fig.tight_layout(pad=0.3, rect=(0, 0.04, 1, 0.9), w_pad=1.0)
        return _save(fig, out, "fig_e1_cdf")


def fig_e2_overhead(e2_dir: Path, out: Path) -> list[Path]:
    """E2: worst-station and total throughput versus coordination overhead per TXOP (95 % CI)."""
    df = _results(e2_dir)
    key = "traffic.coord_overhead_ms"
    oh = sorted(df[key].unique())
    panels = (("min_mbps", "(a) Worst-station throughput"), ("total_mbps", "(b) Total throughput"))
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(COLUMN_IN, 2.5))
        for ax, (metric, title) in zip(axes, panels, strict=True):
            for s in E2_SCHEMES:
                stats = [mean_ci(df[(df[key] == o) & (df.scheme == s)][metric]) for o in oh]
                ax.errorbar(oh, [m for m, _ in stats], yerr=[h for _, h in stats],
                            color=COLORS[s], marker=MARKERS[s], label=NAMES[s],
                            markeredgecolor="white", markeredgewidth=0.6, elinewidth=0.6,
                            capsize=1.5, capthick=0.6)  # fmt: skip
            ax.set_xticks(oh, [f"{o:g}" for o in oh])
            ax.set_ylabel("Mb/s")
            _panel_label(ax, title)
        axes[0].set_ylim(bottom=0)
        fig.supxlabel("Coordination overhead per TXOP (ms)", fontsize=8, y=0.02)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0),
                   columnspacing=1.0, handlelength=1.6)  # fmt: skip
        fig.tight_layout(pad=0.3, rect=(0, 0.04, 1, 0.85), w_pad=1.0)
        return _save(fig, out, "fig_e2_overhead")


_N_KEY, _D_KEY = "topology.n_stas", "topology.ap_spacing_m"


def fig_interference(inter_dir: Path, out: Path) -> list[Path]:
    """Interference scenario: worst-station throughput versus AP spacing, one panel per number of
    stations (95 % CI)."""
    df = _results(inter_dir)
    loads = sorted(df[_N_KEY].unique())
    spacings = sorted(df[_D_KEY].unique())
    schemes = [s for s in INTERFERENCE_SCHEMES if s in set(df.scheme)]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(loads), figsize=(TEXT_IN, 2.4))
        for i, (ax, n) in enumerate(zip(np.atleast_1d(axes), loads, strict=True)):
            for s in schemes:
                stats = [mean_ci(df[(df[_N_KEY] == n) & (df[_D_KEY] == d) & (df.scheme == s)]
                                 .min_mbps) for d in spacings]  # fmt: skip
                ax.errorbar(spacings, [m for m, _ in stats], yerr=[h for _, h in stats],
                            label=NAMES[s], elinewidth=0.6, capsize=1.5, capthick=0.6,
                            **_line_style(s))  # fmt: skip
            ax.set_xticks(spacings, [f"{d:g}" for d in spacings])
            ax.set_ylim(bottom=0)
            _panel_label(ax, f"({'abcdefgh'[i]}) {n} stations")
        np.atleast_1d(axes)[0].set_ylabel("Worst-station throughput (Mb/s)")
        fig.supxlabel("AP spacing (m)", fontsize=8, y=0.02)
        handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
        ncol = 4  # matplotlib fills legend columns first: reorder so that rows read in order
        rows = -(-len(handles) // ncol)
        order = [
            r * ncol + c for c in range(ncol) for r in range(rows) if r * ncol + c < len(handles)
        ]
        handles, labels = [handles[k] for k in order], [labels[k] for k in order]
        fig.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 1.0),
                   columnspacing=1.6, handlelength=2.4)  # fmt: skip
        fig.tight_layout(pad=0.3, rect=(0, 0.05, 1, 0.83), w_pad=1.5)
        return _save(fig, out, "fig_interference")


# --- Tables -------------------------------------------------------------------------------------


def _pm(m: float, h: float, digits: int = 1) -> str:
    return f"{m:.{digits}f} $\\pm$ {h:.{digits}f}"


def _table(path: Path, caption: str, label: str, colspec: str, head: Sequence[str],
           rows: Sequence[Sequence[str]], note: str = "", wide: bool = False,
           colsep_pt: float | None = None) -> Path:  # fmt: skip
    """Write a booktabs table; ``wide`` spans both columns (table*)."""
    env, width = ("table*", "\\textwidth") if wide else ("table", "\\columnwidth")
    lines = [
        "% Generated by mrucora.plots from results/ - do not edit by hand.",
        "% Needs \\usepackage{booktabs,array}.",
        f"\\begin{{{env}}}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\footnotesize",
        *([f"\\setlength{{\\tabcolsep}}{{{colsep_pt:g}pt}}"] if colsep_pt is not None else []),
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\toprule",
        *head,
        "\\midrule",
        *(" & ".join(r) + " \\\\" for r in rows),
        "\\bottomrule",
        "\\end{tabular}",
    ]
    if note:
        lines += ["\\par\\smallskip\\noindent", f"\\parbox{{{width}}}{{\\scriptsize {note}}}"]
    lines += [f"\\end{{{env}}}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


_PLAIN = (("$\\pm$", "+/-"), ("\\,$\\mu$s", " us"), ("$\\sigma$", "sigma"),
          ("$d_{BP}$", "d_BP"), ("$-174$", "-174"), ("$N \\le 16$", "N <= 16"), ("\\,", " "),
          ("\\%", "%"), ("--", "-"), ("$", ""))  # fmt: skip


def _plain(s: str) -> str:
    """LaTeX table text as plain ASCII (only the markup these tables use)."""
    for a, b in _PLAIN:
        s = s.replace(a, b)
    return s


def _csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[str]], note: str = "") -> Path:
    """Plain-text copy of a table: one header row, the data rows, then the footnote (if any)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
        if note:
            w.writerows([[], ["Note: " + _plain(note)]])
    return path


def tab_params(e1_dir: Path, e2_dir: Path, out: Path, inter_dir: Path | None = None) -> Path:
    """Simulation parameters, read from the configurations stored with the results."""
    e1 = [p["config"] for p in _points(e1_dir)]
    e2 = [p["config"] for p in _points(e2_dir)]
    c = e1[0]
    ph, tp, tr = c["phy"], c["topology"], c["traffic"]
    bw_e1 = "/".join(str(p["phy"]["bandwidth_mhz"]) for p in e1)
    oh_e2 = "/".join(f"{p['traffic']['coord_overhead_ms']:g}" for p in e2)
    rows = [
        ("Deployment", f"TGax enterprise office, {tp['n_aps']} APs on a "
                       f"{tp['ap_spacing_m']:g}\\,m ceiling grid, single channel"),
        ("Stations", f"{tp['n_stas']}, uniform in the office; strongest-AP association"),
        ("Heights", f"AP {tp['ap_height_m']:g}\\,m, station {tp['sta_height_m']:g}\\,m"),
        ("Path loss", f"TGax enterprise [11-14/0980r16], $d_{{BP}}$ = {tp['breakpoint_m']:g}\\,m, "
                      f"{tp['wall_loss_db']:g}\\,dB per wall"),
        ("Shadowing", f"log-normal, $\\sigma$ = {tp['shadowing_sigma_db']:g}\\,dB"),
        ("Carrier, AP power", f"{ph['carrier_freq_ghz']:g}\\,GHz, {ph['ap_tx_power_dbm']:g}\\,dBm "
                              "(flat over the channel)"),
        ("Bandwidth", f"{bw_e1}\\,MHz (E1), {e2[0]['phy']['bandwidth_mhz']}\\,MHz (E2)"),
        ("Noise", f"$-174$\\,dBm/Hz, noise figure {ph['noise_figure_db']:g}\\,dB"),
        ("MCS", "0--13, thresholds from IEEE 802.11be-2024 Table 36-67; 1 spatial stream"),
        ("Symbol", "12.8\\,$\\mu$s + 0.8\\,$\\mu$s guard interval"),
        ("RU/MRU set", "all OFDMA RUs and MRUs of IEEE 802.11be-2024 Clause 36"),
        ("Traffic, TXOP", f"full buffer, TXOP {tr['txop_ms']:g}\\,ms"),
        ("Coord. overhead", f"{oh_e2}\\,ms per TXOP (E2), coordinated schemes only"),
        *_interference_params(inter_dir),
        ("Objective", "max-min throughput"),
        ("Topologies", f"{c['n_topologies']} per point, seed {c['seed']}, "
                       "95\\% confidence intervals"),
    ]  # fmt: skip
    _csv(out / "tab_params.csv", ["Parameter", "Value"], [[_plain(a), _plain(b)] for a, b in rows])
    return _table(out / "tab_params.tex", "Simulation parameters.", "tab:params",
                  "@{}l>{\\raggedright\\arraybackslash}p{0.66\\columnwidth}@{}",
                  ["Parameter & Value \\\\"], [list(r) for r in rows])  # fmt: skip


def _gap_stats(h: pd.Series, ref: pd.Series) -> tuple[float, float, float]:
    """(% instances at the bound, mean gap %, worst gap %) of minima h against bounds ref."""
    gap = 100 * (ref - h) / ref
    return 100 * float((gap <= 1e-9).mean()), float(gap.mean()), float(gap.max())


def tab_optimality(gap_csv: Path, n32_dir: Path, out: Path) -> Path:
    """Max-min gap to the ILP bound and median run time, N <= 16 and N = 32.

    Every scheme, the ILP included, is scored by its realized worst-station rate (SINR with every AP
    on the same units) against the ILP's planning optimum, which bounds any allocation's realized
    worst station from above and equals the optimum where no stations of different APs may share
    units.
    """
    keys = ["bandwidth_mhz", "n_aps", "n_stas", "index"]
    small = pd.read_csv(gap_csv)
    small = small[small.scenario == "enterprise"]
    ilp_s = small[small.scheme == "ilp"].set_index(keys)
    big = _results(n32_dir)
    timing = pd.read_csv(n32_dir / "timing.csv")
    bw_key = "phy.bandwidth_mhz"
    bws = sorted(big[bw_key].unique())
    n_small = len(ilp_s)
    schemes = ["mrucora", "co_ofdma_no_mru", "proportional_split", "ilp"]
    rows, csv_rows = [], []
    for s in schemes:
        row = [NAMES[s]]
        h = small[small.scheme == s].set_index(keys)
        opt, mean, _ = _gap_stats(h.real_min_mbps, ilp_s.loc[h.index].min_mbps)
        ms = f"{h.time_ms.median():.0f}" if s == "ilp" else f"{h.time_ms.median():.1f}"
        row += [f"{opt:.1f}", f"{mean:.2f}", ms]
        csv_row = list(row)
        for bw in bws:
            b = big[big[bw_key] == bw]
            t = timing[(timing[bw_key] == bw) & (timing.scheme == s)].time_ms
            if s in set(b.scheme):
                ref = b[b.scheme == "ilp"].set_index("index").plan_min_mbps
                h2 = b[b.scheme == s].set_index("index").min_mbps
                opt, mean, _ = _gap_stats(h2, ref.loc[h2.index])
                cells = [f"{opt:.1f}", f"{mean:.2f}"]
                ms = f"{t.median() / 1000:.1f}\\,s" if s == "ilp" else f"{t.median():.0f}"
                row += [*cells, ms]
                csv_row += [*cells, f"{t.median():.0f}"]
            else:
                row += ["--", "--", "--"]
                csv_row += ["not run"] * 3
        rows.append(row)
        csv_rows.append(csv_row)
    n_big = int((big.scheme == "ilp").sum() / len(bws))
    proven = 100 * float((small[small.scheme == "ilp"].status == "OPTIMAL").mean())
    proven_big = 100 * float((big[big.scheme == "ilp"].status == "OPTIMAL").mean())
    head = [
        " & \\multicolumn{3}{c}{$N \\le 16$, 80/160\\,MHz} "
        + "".join(f"& \\multicolumn{{3}}{{c}}{{$N = 32$, {bw}\\,MHz}} " for bw in bws)
        + "\\\\",
        "".join(f"\\cmidrule(lr){{{2 + 3 * k}-{4 + 3 * k}}}" for k in range(1 + len(bws))),
        "Scheme" + " & Opt.\\,\\% & Gap\\,\\% & ms" * (1 + len(bws)) + " \\\\",
    ]
    note = (f"Opt.: share of instances where the scheme's realized worst-station rate reaches the "
            f"ILP's max-min optimum of the interference-free planning model; Gap: mean shortfall "
            f"below it. That optimum bounds every allocation's realized worst station from above "
            f"and is the exact optimum wherever stations of different APs cannot share units; the "
            f"ILP row scores the ILP's own allocation. ILP proven optimal in {proven:.0f}\\% "
            f"($N \\le 16$) and {proven_big:.0f}\\% ($N = 32$) of instances. ms: median run "
            f"time (ILP at $N = 32$ in seconds). $N \\le 16$: {n_small} instances (enterprise, "
            f"$M$ = 2--4, $N$ = 4--16, 20 topologies each); $N = 32$: the {n_big} topologies per "
            f"bandwidth of E1/E2 ($M$ = 4). Run times: one CP-SAT worker, 10 instances in "
            f"parallel on a 12-core machine; they vary by about 10\\% between runs.")  # fmt: skip
    groups = ["N <= 16 (80/160 MHz)", *(f"N = 32, {bw} MHz" for bw in bws)]
    csv_head = ["Scheme"] + [
        f"{g}: {c}" for g in groups for c in ("optimal (%)", "mean gap (%)", "median time (ms)")
    ]
    csv_note = (
        note.replace("Opt.:", "optimal:")
        .replace("Gap:", "mean gap:")
        .replace("ms: median run time (ILP at $N = 32$ in seconds)", "median time: in ms")
    )
    _csv(out / "tab_optimality.csv", csv_head, csv_rows, csv_note)
    return _table(out / "tab_optimality.tex",
                  "Gap to the ILP bound and run time (max-min objective).", "tab:optimality",
                  "@{}l" + "rrr" * (1 + len(bws)) + "@{}", head, rows, note, wide=True)  # fmt: skip


def _interference_params(inter_dir: Path | None) -> list[tuple[str, str]]:
    """The interference scenario's row of the parameter table (none without its results)."""
    if inter_dir is None:
        return []
    cfgs = [p["config"] for p in _points(inter_dir)]
    spacings = "/".join(f"{d:g}" for d in sorted({c["topology"]["ap_spacing_m"] for c in cfgs}))
    loads = "/".join(str(n) for n in sorted({c["topology"]["n_stas"] for c in cfgs}))
    bw = cfgs[0]["phy"]["bandwidth_mhz"]
    return [
        (
            "Interference scen.",
            f"AP spacing {spacings}\\,m, {loads} stations, {bw}\\,MHz, no coordination overhead",
        )
    ]


def tab_interference(inter_dir: Path, out: Path) -> Path:
    """Interference scenario: mean worst-station throughput per scheme and point, the paired gain
    of interference-aware sharing over no sharing, and the stations per-AP MRU leaves unserved."""
    df = _results(inter_dir)
    cfg = _points(inter_dir)[0]["config"]
    loads = sorted(df[_N_KEY].unique())
    spacings = sorted(df[_D_KEY].unique())
    schemes = [s for s in INTERFERENCE_SCHEMES if s in set(df.scheme)]
    short = {"mrucora": "MRU-CoRA", "mrucora_no_reuse": "No sharing",
             "mrucora_naive_reuse": "Naive sharing", "co_ofdma_no_mru": "w/o MRU",
             "per_ap_mru": "Per-AP", "greedy": "Greedy", "equal_split": "Equal"}  # fmt: skip
    rows, csv_rows = [], []
    half = 0.0
    for n in loads:
        for d in spacings:
            sub = df[(df[_N_KEY] == n) & (df[_D_KEY] == d)]
            cells = []
            for s in schemes:
                m, h = mean_ci(sub[sub.scheme == s].min_mbps)
                half = max(half, h)
                cells.append(f"{m:.1f}")
            w = sub.pivot_table(index="index", columns="scheme", values="min_mbps")
            g = paired_gain(w["mrucora"], w["mrucora_no_reuse"])
            per_ap = sub[sub.scheme == "per_ap_mru"]
            unserved = float((n - per_ap.n_served).mean())
            rows.append([str(n), f"{d:g}", *cells, f"{g.rel_pct:+.1f}\\% ({g.worse})",
                         f"{unserved:.2f}"])  # fmt: skip
            csv_rows.append([str(n), f"{d:g}", *cells, f"{g.rel_pct:+.1f}", str(g.worse),
                             f"{unserved:.2f}"])  # fmt: skip
    n_topo = int(cfg["n_topologies"])
    note = (f"Worst-station throughput in Mb/s, mean over {n_topo} topologies per point (95\\% CI "
            f"half-width at most {half:.1f}\\,Mb/s); {cfg['phy']['bandwidth_mhz']}\\,MHz, "
            f"{cfg['topology']['n_aps']} APs, no coordination overhead. Naive sharing: shared "
            f"units planned without the sharers' interference (MRU-CoRA's first version). Gain: "
            f"MRU-CoRA over MRU-CoRA without sharing, paired over topologies; in brackets the "
            f"topologies where it is lower. Unserved: stations per topology that per-AP MRU "
            f"leaves without any unit (mean); an unserved station counts as 0.")  # fmt: skip
    head = ["Stations & Spacing (m) & " + " & ".join(short[s] for s in schemes)
            + " & Gain (lower) & Unserved \\\\"]  # fmt: skip
    csv_head = ["Stations", "AP spacing (m)",
                *(f"{NAMES[s]}: worst station mean (Mb/s)" for s in schemes),
                "Sharing gain over no sharing (%)", "Topologies where sharing is lower",
                "Per-AP MRU unserved stations (mean)"]  # fmt: skip
    _csv(out / "tab_interference.csv", csv_head, csv_rows, note)
    return _table(out / "tab_interference.tex",
                  "Interference scenario: worst-station throughput as the APs move apart.",
                  "tab:interference", "@{}rr" + "r" * len(schemes) + "rr@{}", head, rows, note,
                  wide=True, colsep_pt=4)  # fmt: skip


_CSV_METRICS = (
    "Worst station mean (Mb/s)",
    "Worst station 95% CI (+/- Mb/s)",
    "Total mean (Mb/s)",
    "Total 95% CI (+/- Mb/s)",
    "Jain index (mean)",
)


def tab_e1(e1_dir: Path, out: Path) -> Path:
    """E1 per scheme (MRU-CoRA, its design checks, the no-MRU variant): mean $\\pm$ 95 % CI."""
    df = _results(e1_dir)
    bws = sorted(df["phy.bandwidth_mhz"].unique())
    order = ["mrucora", "mrucora_no_phase3", "mrucora_proportional", "co_ofdma_no_mru"]
    rows, csv_rows = [], []
    for bw in bws:
        sub = df[df["phy.bandwidth_mhz"] == bw]
        rows.append([f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{bw}\\,MHz}}}}"])
        for s in (o for o in order if o in set(sub.scheme)):
            d = sub[sub.scheme == s]
            mn, tot, jain = mean_ci(d.min_mbps), mean_ci(d.total_mbps), mean_ci(d.jain)[0]
            rows.append([f"\\quad {NAMES[s]}", _pm(*mn), _pm(*tot, 0), f"{jain:.3f}"])
            csv_rows.append([str(bw), NAMES[s], f"{mn[0]:.1f}", f"{mn[1]:.1f}", f"{tot[0]:.0f}",
                             f"{tot[1]:.0f}", f"{jain:.3f}"])  # fmt: skip
    gains = []
    for bw in bws:
        w = df[df["phy.bandwidth_mhz"] == bw].pivot_table(index="index", columns="scheme",
                                                          values="min_mbps")  # fmt: skip
        g = paired_gain(w["mrucora"], w["co_ofdma_no_mru"])
        gains.append(f"{bw}\\,MHz: +{g.rel_pct:.1f}\\% (better in {g.better}/{g.n})")
    note = (
        "MRU-CoRA w/o Phase 3 and Proportional split are design checks of MRU-CoRA. "
        "Worst-station gain of MRU-CoRA over Co-OFDMA w/o MRU, paired over topologies: "
        + "; ".join(gains)
        + ". Throughputs in Mb/s, mean $\\pm$ 95\\% CI over "
        f"{len(df[df.scheme == 'mrucora']) // len(bws)} topologies; Jain: mean index."
    )
    _csv(out / "tab_e1.csv", ["Bandwidth (MHz)", "Scheme", *_CSV_METRICS], csv_rows, note)
    return _table(out / "tab_e1.tex", "E1: gain from MRUs (32 stations, 4 APs).", "tab:e1",
                  "@{}lrrr@{}", ["Scheme & Worst station & Total & Jain \\\\"], rows, note,
                  colsep_pt=4)  # fmt: skip


def tab_e2(e2_dir: Path, out: Path) -> Path:
    """E2 per scheme at zero overhead, plus the break-even overhead against per-AP MRU."""
    df = _results(e2_dir)
    key = "traffic.coord_overhead_ms"
    zero = df[df[key] == 0]
    cfg = _points(e2_dir)[0]["config"]
    txop = float(cfg["traffic"]["txop_ms"])
    rows, csv_rows = [], []
    for s in E2_SCHEMES:
        d = zero[zero.scheme == s]
        coord = "yes" if bool(d.coordinated.iloc[0]) else "no"
        mn, tot, jain = mean_ci(d.min_mbps), mean_ci(d.total_mbps), mean_ci(d.jain)[0]
        rows.append([NAMES[s], coord, _pm(*mn), _pm(*tot, 0), f"{jain:.3f}"])
        csv_rows.append([NAMES[s], coord, f"{mn[0]:.1f}", f"{mn[1]:.1f}", f"{tot[0]:.0f}",
                         f"{tot[1]:.0f}", f"{jain:.3f}"])  # fmt: skip
    w = zero.pivot_table(index="index", columns="scheme", values="min_mbps")
    g = paired_gain(w["mrucora"], w["per_ap_mru"])
    be = {}
    for metric in ("min_mbps", "total_mbps"):
        c = zero[zero.scheme == "mrucora"][metric].mean()
        p = zero[zero.scheme == "per_ap_mru"][metric].mean()
        be[metric] = txop * (1 - p / c)  # coordinated throughput scales with (T - o) / T
    note = (f"Zero coordination overhead, {cfg['phy']['bandwidth_mhz']}\\,MHz. MRU-CoRA vs "
            f"per-AP MRU, worst station: +{g.rel_pct:.1f}\\% (better in {g.better}/{g.n} "
            f"topologies). Coordinated schemes lose a share $o/T$ of the TXOP "
            f"($T$ = {txop:g}\\,ms); MRU-CoRA stays ahead of per-AP MRU up to "
            f"$o$ = {be['min_mbps']:.2f}\\,ms (worst station) and {be['total_mbps']:.2f}\\,ms "
            f"(total). Throughputs in Mb/s, mean $\\pm$ 95\\% CI.")  # fmt: skip
    _csv(out / "tab_e2.csv", ["Scheme", "Coordinated", *_CSV_METRICS], csv_rows, note)
    return _table(out / "tab_e2.tex", "E2: gain from coordination (32 stations, 4 APs).",
                  "tab:e2", "@{}lcrrr@{}",
                  ["Scheme & Coord. & Worst station & Total & Jain \\\\"], rows, note,
                  colsep_pt=4)  # fmt: skip


# --- CLI ----------------------------------------------------------------------------------------


def make_all(results: Path, out: Path) -> list[Path]:
    """Every paper figure and table from ``results``; returns the files written."""
    e1, e2 = results / "e1_mru_gain", results / "e2_coord_gain"
    inter = results / "interference"
    files = [
        *fig_layout(e1, out),
        *fig_e1_bars(e1, out),
        *fig_e1_cdf(e1, out),
        *fig_e2_overhead(e2, out),
        *fig_interference(inter, out),
    ]
    for tex in (
        tab_params(e1, e2, out, inter),
        tab_optimality(results / "m4_gap" / "gap_eval.csv", results / "g3_optimality_n32", out),
        tab_e1(e1, out),
        tab_e2(e2, out),
        tab_interference(inter, out),
    ):
        files += [tex, tex.with_suffix(".csv")]
    return files


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build the paper figures and tables from results/.")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("figures") / "paper")
    args = ap.parse_args(argv)
    for f in make_all(args.results, args.out):
        print(f)


if __name__ == "__main__":
    main()
