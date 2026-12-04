"""Figure 1 of the final report: one participant's 2022 record (urinary LH and E3G, nightly skin temperature), with Mira phase shading, detected period starts and the five temporal test blocks.

Run from the repository root:  python -m figures.participant_timeline [a|b]   (a: LH and E3G; b: also skin temperature)
v8: three panels (resting heart rate dropped) and a shorter figure, to save space.
"""
from pathlib import Path

import sys
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
PID = 44  # regular cycles, complete Fitbit record, several LH surge days

PHASE_COLOURS = {"Menstrual": "#ee7fac", "Follicular": "#257de0", "Fertility": "#00b894", "Luteal": "#f2a600"}
INK, GRID = "#222222", "#d9d9d9"

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})

d = pd.read_csv(HERE.parent / "data" / "daily_table.csv")
p = d[d.id == PID].sort_values("day_in_study")
days = p.day_in_study.to_numpy()

ALL_ROWS = [("lh", "LH\n(mIU/mL)", True), ("estrogen", "E3G\n(ng/mL)", False),
        ("nightly_skin_temperature", "Skin temp.\n(°C)", False)]
VARIANT = sys.argv[1] if len(sys.argv) > 1 else "b"
rows = ALL_ROWS[:2] if VARIANT == "a" else ALL_ROWS
HEIGHT = {"a": 2.0, "b": 2.45}[VARIANT]
fig, axes = plt.subplots(len(rows), 1, figsize=(5.5, HEIGHT), sharex=True, gridspec_kw={"hspace": 0.12})

# phase runs as background bands
runs, start, cur = [], days[0], p.phase.iloc[0]
for day, ph in zip(days[1:], p.phase.iloc[1:]):
    if ph != cur:
        runs.append((start, day, cur)); start, cur = day, ph
runs.append((start, days[-1] + 1, cur))

for ax, (col, label, log) in zip(axes, rows):
    for a, b, ph in runs:
        if ph in PHASE_COLOURS:
            ax.axvspan(a - 0.5, b - 0.5, color=PHASE_COLOURS[ph], alpha=0.16, lw=0)
    for k in range(5):                                    # boundaries of the five test blocks
        ax.axvline(40.5 + 10 * k, color="#888888", lw=0.5, ls=":")
    ax.plot(days, p[col], color=INK, lw=1.0, marker="o", ms=1.6)
    if log:
        ax.set_yscale("log")
        ax.set_yticks([1, 3, 10, 30]); ax.set_yticklabels(["1", "3", "10", "30"]); ax.minorticks_off()
        ax.axhline(15, color="#c0392b", lw=0.8, ls="--")
        ax.text(89.5, 17, "15 mIU/mL", color="#c0392b", fontsize=6.5, va="bottom", ha="right")
    ax.set_ylabel(label, fontsize=7.5)
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7)

top = axes[0]
for s in p.day_in_study[p.period_start.astype(bool)]:
    top.annotate("", xy=(s, 1.0), xycoords=("data", "axes fraction"), xytext=(s, 1.11),
                 textcoords=("data", "axes fraction"), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7))
for k in range(5):
    top.text(45.5 + 10 * k, 1.2, f"test {k + 1}", transform=top.get_xaxis_transform(), ha="center",
             fontsize=6.5, color="#555555")
top.text(20.5, 1.2, "training only", transform=top.get_xaxis_transform(), ha="center", fontsize=6.5,
         color="#555555")

axes[-1].set_xlabel("Study day (2022)", fontsize=7.5)
axes[-1].set_xlim(0.5, 90.5)
handles = [Patch(facecolor=c, alpha=0.35, label=ph) for ph, c in PHASE_COLOURS.items()]
handles.append(plt.Line2D([], [], color=INK, marker=r"$\downarrow$", ls="", ms=6, label="period start (from flow diary)"))
fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=6.8, frameon=False, bbox_to_anchor=(0.55, 0.0),
           handlelength=1.2, columnspacing=1.0)
fig.align_ylabels(axes)
fig.subplots_adjust(left=0.12, right=0.99, top={"a": 0.86, "b": 0.88}[VARIANT], bottom={"a": 0.27, "b": 0.23}[VARIANT])
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig1_participant_timeline_{VARIANT}.{ext}", dpi=300)
print("saved", OUT / f"fig1_participant_timeline_{VARIANT}.pdf")
