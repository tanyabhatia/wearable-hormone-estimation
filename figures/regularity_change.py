"""How much each method's score changes from regular to irregular cycles (forest plot).

One row per main task; x = score in irregular cycles minus score in regular cycles, with the 95% participant-bootstrap
CI. Grey: calendar baseline. Blue: GRU + MD (the same model for every task, so nothing is cherry-picked). Solid
markers: CI excludes 0. Descriptive; not corrected for multiple comparisons.
Data: results/tables/temporal_by_regularity.csv (columns irregular_minus_regular, irregular_minus_regular_ci).

Run from the repository root:  python -m figures.regularity_change   (after evaluation.by_regularity)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(HERE.parent / "results" / "tables" / "temporal_by_regularity.csv")

TASKS = [("e3g_level", "E3G level"), ("e3g_level_rel", "E3G level, relative"),
         ("lh_level", "LH level"), ("lh_level_rel", "LH level, relative"),
         ("e3g_trend7", "E3G 7-day mean"), ("lh_trend7", "LH 7-day mean"),
         ("lh_surge", "LH surge"), ("e3g_tertile", "E3G grades, pooled cutoffs"),
         ("e3g_tertile_rel", "E3G grades, personal cutoffs"), ("lh_tertile_rel", "LH grades, personal cutoffs"),
         ("phase", "Mira phase (positive control)")]
REGRESSION = {"e3g_level", "e3g_level_rel", "lh_level", "lh_level_rel", "e3g_trend7", "lh_trend7"}
MODELS = [("calendar", "Calendar baseline", "#8a8a8a", 0.14), ("gru_md", "GRU + MD", "#1f5fbf", -0.14)]
INK, GRID = "#222222", "#e6e6e6"

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK})


def ci(s):
    lo, hi = s.strip("[]").split(",")
    return float(lo), float(hi)


fig, ax = plt.subplots(figsize=(5.0, 3.1))
n = len(TASKS)
for i, (task, label) in enumerate(TASKS):
    y = n - 1 - i
    if i % 2 == 0:
        ax.axhspan(y - 0.5, y + 0.5, color="#f6f6f6", lw=0, zorder=0)
    for model, _, col, dy in MODELS:
        r = d[(d.task == task) & (d.model == model)].iloc[0]
        m, (lo, hi) = r.irregular_minus_regular, ci(r.irregular_minus_regular_ci)
        solid = lo > 0 or hi < 0
        ax.hlines(y + dy, lo, hi, color=col, lw=1.1, zorder=2)
        ax.plot(m, y + dy, "o", ms=4.5, color=col, mfc=col if solid else "white", mew=1.1, zorder=3)
ax.axvline(0, color=INK, lw=0.7, zorder=1)
ax.set_yticks(range(n), [f"{lab}{' (Spearman)' if t in REGRESSION else ''}" for t, lab in reversed(TASKS)],
              fontsize=7)
ax.set_ylim(-0.6, n - 0.4)
ax.set_xlabel("Change in score, irregular $-$ regular cycles (95% CI)", fontsize=7.2)
ax.grid(axis="x", color=GRID, lw=0.5)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(axis="x", labelsize=6.8)
lo_x, hi_x = ax.get_xlim()
ax.text(lo_x, n - 0.25, "← worse in irregular cycles", fontsize=6.5, color="#555555", ha="left", va="bottom")
ax.text(hi_x, n - 0.25, "better in irregular cycles →", fontsize=6.5, color="#555555", ha="right", va="bottom")

handles = [Line2D([], [], color=c, marker="o", ms=4.5, lw=1.1, label=lab) for _, lab, c, _ in MODELS]
handles.append(Line2D([], [], color=INK, marker="o", ms=4.5, mfc="white", lw=0, label="CI includes 0"))
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.6, 1.0))
fig.subplots_adjust(left=0.36, right=0.98, top=0.86, bottom=0.13)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_regularity_change.{ext}", dpi=300)
print("saved", OUT / "fig_regularity_change.pdf")
