"""Preprocess (step 1): build the model inputs and targets for every window length.

    python -m preprocess.build_model_inputs [--data-dir /path/to/mcphases-...-1.0.0]     (from the repository root)

Uses the cleaning and the 29 daily features of preprocess/preprocess_cs230.py (the final preprocessing script) unchanged, then
adds:
  - days since last period, as one extra input channel with an observed flag
  - inputs for each window length in config.WINDOWS
  - targets: log(1 + LH), log(1 + E3G); 7-day past-only trends; LH surge flags at 11 / 15 / 25 mIU/mL;
    Mira phase (positive control only, never an input)
  - per participant: regular vs irregular cycles (any complete cycle outside 24-38 days)
Fold-dependent targets (relative scaling, tertile bins) are made later from training days only.

Writes to data/ (participant-level, never share):
  daily_table.csv          cleaned daily table + days_since_period, period_start, start_uncertain
  examples.csv             one row per example (hormone day): id, day_in_study, targets, phase, regular
  windows_<w>d.npz         x [examples, w days, 60 channels], channel names; same row order as examples.csv
  step1_summary.txt        counts, including the checks promised in the plan (cap and gap effects)
"""
import argparse
import importlib.util
import shutil

import numpy as np
import pandas as pd

from common import config as C

PR = ["id", "study_interval"]


def load_preprocess():
    spec = importlib.util.spec_from_file_location("preprocess_cs230", C.PREPROCESS / "preprocess_cs230.py")
    pp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pp)
    pp.OUT = C.DATA                                   # heart-rate cache and outputs go to data/
    cache = C.DATA / "heart_rate_daily_stats.csv"   # optional cache of the heart-rate summaries, if present
    if cache.exists() and not (C.DATA / cache.name).exists():
        shutil.copy(cache, C.DATA / cache.name)       # avoids re-reading the 2 GB heart_rate.csv
    return pp


def period_starts(flow):
    """A period starts on a day with flow >= 2 when the previous PERIOD_FREE_DAYS days have flow 0-1 and the
    previous start is more than PERIOD_MAX_DAYS days earlier (bleeding within 10 days of a start is the same period).
    If one of those days is missing, the start is kept but marked uncertain; the first recorded days are uncertain
    too (bleeding may have begun before the record)."""
    f = flow.to_numpy(float)
    start = np.zeros(len(f), bool)
    uncertain = np.zeros(len(f), bool)
    last = -10 ** 6
    for i in range(len(f)):
        if not f[i] >= C.PERIOD_FLOW_MIN:
            continue
        prev = f[max(0, i - C.PERIOD_FREE_DAYS):i]
        if (prev >= C.PERIOD_FLOW_MIN).any():
            continue                                  # continuing bleed
        if i - last <= C.PERIOD_MAX_DAYS:
            continue                                  # a pause within the same period
        start[i] = True
        last = i
        uncertain[i] = len(prev) < C.PERIOD_FREE_DAYS or np.isnan(prev).any()
    return start, uncertain


def add_calendar(t):
    parts = []
    for _, g in t.groupby(PR):
        g = g.sort_values("day_in_study").copy()
        s, u = period_starts(g.diary_flow_volume)
        g["period_start"], g["start_uncertain"] = s, u
        last = pd.Series(np.where(s, g.day_in_study, np.nan), index=g.index).ffill()
        g["days_since_period"] = g.day_in_study - last          # NaN before the first start seen
        parts.append(g)
    return pd.concat(parts)


def regularity(t):
    """irregular = any complete cycle (certain start to certain start) outside 24-38 days."""
    rows = []
    for pid, g in t.groupby("id"):
        starts = g.day_in_study[g.period_start & ~g.start_uncertain].to_numpy()
        lengths = np.diff(starts)
        rows.append({"id": pid, "complete_cycles": len(lengths),
                     "irregular": bool(((lengths < 24) | (lengths > 38)).any()) if len(lengths) else np.nan})
    return pd.DataFrame(rows)


def targets(t):
    t = t.sort_values(["id", "day_in_study"]).copy()
    for c, name in [("lh", "lh"), ("estrogen", "e3g")]:
        t[f"log_{name}"] = np.log1p(t[c])
        t[f"trend7_{name}"] = t.groupby("id")[f"log_{name}"].transform(
            lambda s: s.rolling(C.TREND_DAYS, min_periods=C.TREND_MIN_DAYS).mean())    # past only
    for th in [C.LH_SURGE] + C.LH_SURGE_CHECKS:
        t[f"lh_surge_{int(th)}"] = np.where(t.lh.notna(), (t.lh >= th).astype(float), np.nan)
    return t


def windows(t, pp, w):
    fm = pd.DataFrame([{"feature": f, "modality": m, "source": pp.SOURCE[m]} for f, m in pp.MODALITY.items()])
    feats = list(fm.feature)
    sensor = list(fm.feature[fm.source != "diary"]); diary = list(fm.feature[fm.source == "diary"])
    X, keys = [], []
    for (pid, rnd), part in t.groupby(PR):
        part = part.sort_values("day_in_study").reset_index(drop=True)
        assert (np.diff(part.day_in_study) == 1).all()
        v = pd.concat([pp.scaled(part, sensor), pp.diary_scaled(part, diary)], axis=1)[feats]
        observed = v.notna().to_numpy()
        v[sensor] = v[sensor].ffill(limit=pp.FILL_DAYS)
        values = v.fillna(0).to_numpy(np.float32)
        dsp = part.days_since_period.to_numpy(float)
        dsp_obs = np.isfinite(dsp)
        dsp_val = np.where(dsp_obs, np.minimum(dsp, C.CYCLE_DAY_CAP) / C.CYCLE_DAY_CAP, 0).astype(np.float32)
        full = np.column_stack([values, dsp_val, observed.astype(np.float32), dsp_obs.astype(np.float32)])
        full = np.vstack([np.zeros((w - 1, full.shape[1]), np.float32), full])     # padding = not observed
        rows = np.flatnonzero(part.lh.notna().to_numpy() | part.estrogen.notna().to_numpy())
        for j in rows:
            X.append(full[j:j + w]); keys.append((pid, int(part.day_in_study[j])))
    channels = feats + ["days_since_period"] + [f"observed_{f}" for f in feats] + ["observed_days_since_period"]
    return np.stack(X), keys, channels


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(C.DATA_DIR_DEFAULT))
    a = ap.parse_args()
    C.DATA.mkdir(exist_ok=True)
    pp = load_preprocess()
    print("cleaning and daily features (preprocess_cs230.build)")
    t = targets(add_calendar(pp.build(__import__("pathlib").Path(a.data_dir))))
    reg = regularity(t)
    t.to_csv(C.DATA / "daily_table.csv", index=False)
    ex = t[t.lh.notna() | t.estrogen.notna()].merge(reg[["id", "irregular"]], on="id", how="left")
    cols = ["id", "study_interval", "day_in_study", "lh", "estrogen", "log_lh", "log_e3g", "trend7_lh", "trend7_e3g",
            "lh_surge_11", "lh_surge_15", "lh_surge_25", "phase", "days_since_period", "irregular"]
    ex = ex.sort_values(["id", "day_in_study"])[cols].reset_index(drop=True)
    ex.to_csv(C.DATA / "examples.csv", index=False)
    order = list(zip(ex.id, ex.day_in_study))
    for w in C.WINDOWS:
        X, keys, channels = windows(t, pp, w)
        assert keys == order, "window rows must match examples.csv"
        np.savez_compressed(C.DATA / f"windows_{w}d.npz", x=X, channels=np.array(channels))
        print(f"  windows_{w}d.npz: {X.shape}")
    # summary, including the counts promised in the plan
    ho = t[t.lh.notna() | t.estrogen.notna()]
    lines = [
        f"participants {ho.id.nunique()}; examples {len(ex)}; LH {ex.lh.notna().sum()}, E3G {ex.estrogen.notna().sum()}",
        f"period starts {int(t.period_start.sum())} (uncertain {int((t.period_start & t.start_uncertain).sum())})",
        f"examples with days_since_period missing (before first start seen): {ex.days_since_period.isna().mean():.1%}",
        f"examples with days_since_period > {C.CYCLE_DAY_CAP} (affected by the cap): {(ex.days_since_period > C.CYCLE_DAY_CAP).mean():.1%}",
        f"bleeds separated by exactly 2 flow-free days (a 3-day rule would merge them): "
        f"{int(sum(1 for _, g in t.groupby('id') for s in g.day_in_study[g.period_start] if ((g.day_in_study >= s - 3) & (g.day_in_study == s - 3) & (g.diary_flow_volume >= 2)).any()))}",
        "LH surge share of LH days: " + ", ".join(f">= {th:g}: {ex[f'lh_surge_{int(th)}'].mean():.1%}"
                                                   for th in [11, 15, 25]),
        f"participants irregular / regular / unknown: {int((reg.irregular == True).sum())} / "
        f"{int((reg.irregular == False).sum())} / {int(reg.irregular.isna().sum())}",
    ]
    (C.DATA / "step1_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
