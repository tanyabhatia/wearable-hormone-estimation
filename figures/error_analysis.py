"""Error analysis figures for the final report: where the errors are, and why LH surges are missed.

    python -m figures.error_analysis      (from the repository root; after evaluation.evaluate)

Temporal split (test days 41-90), saved predictions only; no training. Models: GRU + MD (the report's main deep
model), the calendar baseline, and the person's median (the top-10% error share is also computed for every regression model). Seeds are averaged and the window is the one chosen on
validation, exactly as in the reported results (evaluation.evaluate helpers).

Figure E1 (fig_e1_where_the_error_is): LH and E3G error by measured level; share of total error from the highest days.
Figure E2 (fig_e2_missed_surges): around the first day of each LH surge (LH >= 15 mIU/mL), measured vs predicted LH,
the surge classifier's predicted probability, nightly skin temperature, and when surges occur.
All numbers shown are written to results/figures/numbers_error_analysis.md. Only summaries over participants and surges are shown.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
OUT = HERE.parent / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import config as C  # noqa: E402
from common.data import examples  # noqa: E402
from evaluation.evaluate import average_seeds, chosen_window, with_targets  # noqa: E402

from common.tasks import TASKS  # noqa: E402


def load(task, model, ex):
    """Saved test predictions of one model (seeds averaged, validation-chosen window), with the absolute error in
    original units and the bias on the log scale."""
    p = pd.read_csv(C.RESULTS / "predictions" / "temporal" / task / f"{model}.csv")
    if "null" in p:
        p = p[p.null == 0]
    if "window" in p:
        p = p[p.window == chosen_window("temporal", task, model, sorted(p.window.unique()))]
    d = average_seeds(with_targets(p, task, "temporal", ex), TASKS[task][0])
    d["abs_err"] = (np.expm1(d.pred) - np.expm1(d.y)).abs()
    d["bias_log"] = d.pred - d.y
    return d


INK, GRID, MEAS = "#222222", "#e6e6e6", "#111111"
COL = {"gru_md": "#1f5fbf", "calendar": "#8a8a8a", "person_median": "#c27c2c"}
NAME = {"gru_md": "GRU + MD", "calendar": "Calendar baseline", "person_median": "Person's median"}
SURGE = C.LH_SURGE
LAGS = np.arange(-7, 8)
rng = np.random.default_rng(0)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK})
numbers = []


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=6.8)


def boot_ci(v, n=1000):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan, np.nan
    b = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


ex = examples()
ex["row"] = np.arange(len(ex))

# ---------------------------------------------------------------- Figure E1: where the error is
fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.15), gridspec_kw={"width_ratios": [1, 1, 1.05], "wspace": 0.42})
for ax, (task, unit, label) in zip(axes[:2], [("lh_level", "mIU/mL", "LH"), ("e3g_level", "ng/mL", "E3G")]):
    preds = {m: load(task, m, ex) for m in COL}
    base = preds["gru_md"]
    edges = np.nanquantile(np.expm1(base.y), np.linspace(0, 1, 11))
    for m, d in preds.items():
        d = d.copy(); d["dec"] = np.clip(np.searchsorted(edges, np.expm1(d.y), side="right") - 1, 0, 9) + 1
        per = d.groupby(["dec", "id"]).abs_err.mean().groupby("dec")
        mae = per.mean(); ci = per.apply(lambda s: boot_ci(s.to_numpy()))
        ax.fill_between(mae.index, [c[0] for c in ci], [c[1] for c in ci], color=COL[m], alpha=0.12, lw=0)
        ax.plot(mae.index, mae.values, color=COL[m], lw=1.5, marker="o", ms=3, label=NAME[m])
        numbers.append(f"E1 {label} MAE by measured decile, {NAME[m]}: " + ", ".join(f"D{i} {v:.1f}" for i, v in mae.items()))
    ax.set_xticks(range(1, 11), [f"D{i}" if i in (1, 5, 10) else "" for i in range(1, 11)])
    ax.set_xlabel(f"Measured {label}, decile (low $\\to$ high)", fontsize=7)
    ax.set_ylabel(f"MAE ({unit})", fontsize=7)
    ax.set_title(f"{label} error by measured level", fontsize=7.5, pad=4)
    style(ax)
axes[0].legend(frameon=False, fontsize=6.5, loc="upper left")

ax = axes[2]                                   # cumulative share of the total absolute error, days sorted high -> low
for task, label, ls in [("lh_level", "LH", "-"), ("e3g_level", "E3G", "--")]:
    d = load(task, "gru_md", ex).sort_values("y", ascending=False)
    share = np.cumsum(d.abs_err.to_numpy()) / d.abs_err.sum()
    frac = np.arange(1, len(d) + 1) / len(d)
    top10 = share[int(np.ceil(0.1 * len(d))) - 1] * 100
    ax.plot(frac * 100, share * 100, color=COL["gru_md"], lw=1.5, ls=ls, label=f"{label}: top 10% of days = {top10:.0f}%")
    numbers.append(f"E1 {label}, GRU + MD: the 10% of test days with the highest measured {label} account for "
                   f"{top10:.0f}% of the total absolute error")
    ax.plot([10], [top10], "o", ms=3, color=COL["gru_md"])
ax.plot([0, 100], [0, 100], color="#aaaaaa", lw=0.6, ls=":")
ax.axvline(10, color="#aaaaaa", lw=0.6)
ax.set_xlim(0, 100); ax.set_ylim(0, 100)
ax.set_xlabel("Test days, highest measured first (%)", fontsize=7)
ax.set_ylabel("Share of total error (%)", fontsize=7)
ax.set_title("Error comes from the highest days", fontsize=7.5, pad=4)
ax.legend(frameon=False, fontsize=6.2, loc="lower right", title="GRU + MD, share of error", title_fontsize=6.2)

# the same top-10% share for every regression model (numbers only), to check the pattern is not specific to GRU + MD
ALL_MODELS = ["calendar", "person_median", "person_calendar", "linear", "tabpfn", "cnn", "cnn_md", "gru", "gru_md"]
for task, label in [("lh_level", "LH"), ("e3g_level", "E3G")]:
    tops = {}
    for m in ALL_MODELS:
        d = load(task, m, ex).sort_values("y", ascending=False)
        share = np.cumsum(d.abs_err.to_numpy()) / d.abs_err.sum()
        tops[m] = share[int(np.ceil(0.1 * len(d))) - 1] * 100
    numbers.append(f"E1 {label}, every model: the top 10% of days account for {min(tops.values()):.0f}-"
                   f"{max(tops.values()):.0f}% of the total absolute error ("
                   + ", ".join(f"{m} {v:.0f}%" for m, v in tops.items()) + ")")
style(ax)
for a, lab in zip(axes, "abc"):
    a.text(-0.2, 1.08, lab, transform=a.transAxes, fontsize=9, fontweight="bold", va="bottom")
fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.2)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_e1_where_the_error_is.{ext}", dpi=300)
plt.close(fig)

# ---------------------------------------------------------------- surges (consecutive days with LH >= 15)
daily = pd.read_csv(C.DATA / "daily_table.csv")
daily = daily[daily.study_interval == 2022] if "study_interval" in daily else daily
onsets = []
for pid, g in ex.sort_values(["id", "day_in_study"]).groupby("id"):
    s = g.set_index("day_in_study").lh >= SURGE
    days = s.index[s.to_numpy()]
    for dday in days:
        if (dday - 1) not in days:                                  # first day of a run of surge days
            length = 1
            while (dday + length) in days:
                length += 1
            dsp = g.set_index("day_in_study").days_since_period.get(dday, np.nan)
            onsets.append({"id": pid, "day": dday, "length": length, "days_since_period": dsp})
onsets = pd.DataFrame(onsets)
numbers.append(f"E2 surges (runs of LH >= {SURGE:g} mIU/mL, all 2022 hormone days): {len(onsets)} surges in "
               f"{onsets.id.nunique()} participants; length 1 day: {np.mean(onsets.length == 1) * 100:.0f}%, "
               f"1-2 days: {np.mean(onsets.length <= 2) * 100:.0f}%")


def aligned(values, keyed, only=None):
    """Mean of `values` (dict (id, day) -> value) at each lag from surge onset, with a bootstrap CI over surges."""
    rows = []
    for _, o in onsets.iterrows():
        if only is not None and not only(o):
            continue
        rows.append([values.get((o.id, o.day + k), np.nan) for k in LAGS])
    a = np.array(rows, float)
    mean = np.nanmean(a, 0)
    ci = np.array([boot_ci(a[:, j]) for j in range(a.shape[1])])
    return mean, ci, a


test_rows = set()
pred_lh = {}
for m in COL:
    d = load("lh_level", m, ex)
    d = d.merge(ex[["row", "day_in_study"]], on="row")
    pred_lh[m] = {(i, dd): v for i, dd, v in zip(d.id, d.day_in_study, np.expm1(d.pred))}
    if m == "gru_md":
        test_rows = {(i, dd) for i, dd in zip(d.id, d.day_in_study)}
meas = {(i, dd): v for i, dd, v in zip(ex.id, ex.day_in_study, ex.lh)}
in_test = lambda o: (o.id, o.day) in test_rows                      # noqa: E731

# surge classifier probability (GRU + MD), seeds averaged, validation-chosen window
p = pd.read_csv(C.RESULTS / "predictions" / "temporal" / "lh_surge" / "gru_md.csv")
if "window" in p:
    p = p[p.window == chosen_window("temporal", "lh_surge", "gru_md", sorted(p.window.unique()))]
p = average_seeds(with_targets(p, "lh_surge", "temporal", ex), "classification").merge(ex[["row", "day_in_study"]], on="row")
prob = {(i, dd): v for i, dd, v in zip(p.id, p.day_in_study, p.prob_1)}
flag = {(i, dd): v for i, dd, v in zip(p.id, p.day_in_study, p.pred)}

# nightly skin temperature, z-scored within participant (descriptive; all 2022 days)
st = daily[["id", "day_in_study", "nightly_skin_temperature"]].dropna()
st["z"] = st.groupby("id").nightly_skin_temperature.transform(lambda s: (s - s.mean()) / s.std())
skin = {(i, dd): v for i, dd, v in zip(st.id, st.day_in_study, st.z)}

fig, axes = plt.subplots(1, 4, figsize=(6.4, 2.2), gridspec_kw={"width_ratios": [1.15, 1, 1, 0.95], "wspace": 0.5})
ax = axes[0]
n_test = sum(in_test(o) for _, o in onsets.iterrows())
m_meas, ci_meas, _ = aligned(meas, None, only=in_test)
ax.fill_between(LAGS, ci_meas[:, 0], ci_meas[:, 1], color=MEAS, alpha=0.1, lw=0)
ax.plot(LAGS, m_meas, color=MEAS, lw=1.6, label="Measured")
for m in ["gru_md", "calendar", "person_median"]:
    mm, cc, _ = aligned(pred_lh[m], None, only=in_test)
    ax.plot(LAGS, mm, color=COL[m], lw=1.4, label={"gru_md": "GRU + MD", "calendar": "Calendar",
                                                    "person_median": "Person's median"}[m])
    numbers.append(f"E2a day 0 of test-set surges (n = {n_test}): measured LH {m_meas[7]:.1f} mIU/mL; "
                   f"{NAME[m]} predicts {mm[7]:.1f}")
ax.axhline(SURGE, color="#b03a2e", lw=0.6, ls="--")
ax.axvline(0, color="#aaaaaa", lw=0.5, ls=":")
ax.set_xlabel("Days from surge onset", fontsize=7); ax.set_ylabel("LH (mIU/mL)", fontsize=7)
ax.set_title(f"LH around test-set surges (n = {n_test})", fontsize=7.5, pad=4)
ax.set_ylim(0, 47); ax.set_yticks([0, 10, 20, 30])
ax.legend(frameon=False, fontsize=5.8, loc="upper right", ncol=2, handlelength=1.0, borderaxespad=0.1, columnspacing=0.8)
style(ax)

ax = axes[1]
mp, cp, _ = aligned(prob, None, only=in_test)
mf, _, _ = aligned(flag, None, only=in_test)
ax.fill_between(LAGS, cp[:, 0], cp[:, 1], color=COL["gru_md"], alpha=0.15, lw=0)
ax.plot(LAGS, mp, color=COL["gru_md"], lw=1.5, label="Predicted P(surge)")
ax.plot(LAGS, mf, color=COL["gru_md"], lw=1.0, ls="--", label="Share flagged as surge")
ax.axhline(0.5, color="#aaaaaa", lw=0.6, ls=":")
ax.axvline(0, color="#aaaaaa", lw=0.5, ls=":")
ax.set_ylim(0, 1)
ax.set_xlabel("Days from surge onset", fontsize=7); ax.set_ylabel("GRU + MD surge classifier", fontsize=7)
ax.set_title("Surge classifier output", fontsize=7.5, pad=4)
ax.legend(frameon=False, fontsize=6, loc="upper left", handlelength=1.6)
style(ax)
numbers.append(f"E2b GRU + MD surge classifier at onset (day 0): mean P(surge) {mp[7]:.2f}, flagged as surge on "
               f"{mf[7] * 100:.0f}% of onset days; 3 days before onset: P {mp[4]:.2f}, flagged {mf[4] * 100:.0f}%")

ax = axes[2]
ms, cs, a_skin = aligned(skin, None)
ax.fill_between(LAGS, cs[:, 0], cs[:, 1], color="#7a4fa3", alpha=0.15, lw=0)
ax.plot(LAGS, ms, color="#7a4fa3", lw=1.5)
ax.axhline(0, color="#aaaaaa", lw=0.6, ls=":")
ax.axvline(0, color="#aaaaaa", lw=0.5, ls=":")
ax.set_xlabel("Days from surge onset", fontsize=7); ax.set_ylabel("Skin temperature (z, within person)", fontsize=7)
ax.set_title(f"Wearable signal (all {len(onsets)} surges)", fontsize=7.5, pad=4)
style(ax)
numbers.append("E2c nightly skin temperature (z within person) around all surges: " +
               ", ".join(f"day {k:+d}: {v:+.2f}" for k, v in zip(LAGS, ms) if k in (-3, 0, 2, 4, 6)))

ax = axes[3]
dsp = onsets.days_since_period.dropna()
ax.hist(dsp, bins=np.arange(0, dsp.max() + 3, 2), color="#8a8a8a", edgecolor="white", lw=0.5)
ax.set_xlabel("Days since period start", fontsize=7); ax.set_ylabel("Surges", fontsize=7)
ax.set_title("When surges occur", fontsize=7.5, pad=4)
style(ax)
q5, q50, q95 = np.percentile(dsp, [5, 50, 95])
numbers.append(f"E2d surge onset, days since period start (n = {len(dsp)} with a known period start): median {q50:.0f}, "
               f"5th-95th percentile {q5:.0f}-{q95:.0f}")

for a, lab in zip(axes, "abcd"):
    a.text(-0.22, 1.08, lab, transform=a.transAxes, fontsize=9, fontweight="bold", va="bottom")
fig.subplots_adjust(left=0.065, right=0.99, top=0.86, bottom=0.2)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_e2_missed_surges.{ext}", dpi=300)
plt.close(fig)

(OUT / "numbers_error_analysis.md").write_text("# Numbers shown in the error-analysis figures\n\nGenerated by "
                                 "`figures.error_analysis`; temporal split, test days 41-90 unless stated.\n\n"
                                 + "\n".join(f"- {n}" for n in numbers) + "\n")
print("\n".join(numbers))
