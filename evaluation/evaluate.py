"""Evaluation (step 7): metrics, confidence intervals and comparisons with the baselines, for everything run so far.

    python -m evaluation.evaluate [--bootstrap 2000]     (from the repository root)

For every evaluation, task and model in results/predictions/:
  - window: the model's window with the best mean inner-validation score across folds (results/tuning/); test
    metrics for every window are also written
  - seeds: metrics for each seed (mean and range reported); CIs and paired comparisons use the seed-averaged
    prediction (regression: mean; classification: mean probabilities)
  - 95% participant-bootstrap CI; paired difference against the person-median (temporal) or overall-median
    (LOSO, no longer run) baseline and against the calendar baseline
  - linear models: the null check (shuffled training targets) as the mean and 95th percentile of the null runs
  - absolute and relative level regressions are also scored as classes (binned regression outputs)
Writes results/tables/<evaluation>_summary.csv, <evaluation>_all_windows.csv and results/tables/summary.md.
Only summaries over participants are written.
"""
import argparse
import json
import re

import numpy as np
import pandas as pd

from common import config as C
from common.data import examples, folds
from common.metrics import bootstrap, holm, metrics
from common.tasks import MAIN_TASKS, TASKS, bin_regression, make_target, n_classes, person_scale

MAIN_METRIC = {"regression": "within_person_spearman", "classification": "balanced_accuracy"}
BASELINES = ["person_median", "overall_median", "calendar", "ceiling", "person_calendar"]
TREND_TASKS = ["lh_trend7", "e3g_trend7", "lh_trend7_rel", "e3g_trend7_rel"]
_TEST_ONLY = {}


def test_only_trend(task, ex, gap=0):
    """{fold: array over rows}: the 7-day trend scored only from hormone days inside the fold's test block (temporal).

    The trend target of day d averages the log hormone of days d-6..d. Near the start of a test block those are
    training days (day 41's target shares 6 days with day 40's), so scoring against it rewards the training labels.
    This target averages days max(block start, d-6)..d, needing >= config.TREND_MIN_DAYS observed values; from the
    7th test day on it equals the normal trend. Relative tasks use the same per-person training median and IQR as
    common.tasks.make_target. Used for scoring only: training is unchanged ."""
    key = (task, gap)
    if key in _TEST_ONLY:
        return _TEST_ONLY[key]
    hormone = "log_lh" if task.startswith("lh") else "log_e3g"
    out = {}
    for fold, train, test, _ in folds("temporal", gap=gap):
        start = ex.day_in_study[test].min()
        y = np.full(len(ex), np.nan)
        for _, g in ex[test].groupby("id"):
            days, vals = g.day_in_study.to_numpy(), g[hormone].to_numpy(float)
            for day, r in zip(days, g.index):
                m = (days >= max(start, day - C.TREND_DAYS + 1)) & (days <= day) & np.isfinite(vals)
                if m.sum() >= C.TREND_MIN_DAYS:
                    y[r] = vals[m].mean()
        if task.endswith("_rel"):
            med, iqr = person_scale(ex, TASKS[task][1], train)
            y = (y - ex.id.map(med).to_numpy()) / ex.id.map(iqr).to_numpy()
        out[fold] = y
    _TEST_ONLY[key] = out
    return out


def gap_of(model_name):
    """Gap used to train a `<model>__gap<N>` sensitivity run (0 otherwise)."""
    m = re.search(r"__gap(\d+)", model_name)
    return int(m.group(1)) if m else 0


def with_targets(pred, task, evaluation, ex, gap=0):
    """Attach the measured target (made from each fold's training rows) to each prediction row. gap: use the same
    training rows the model was trained with (for `__gap<N>` runs, whose fold-dependent cutoffs differ)."""
    ys = {}
    if evaluation == "temporal" and task in TREND_TASKS:
        ys = test_only_trend(task, ex, gap)       # trend tasks: test-only targets (see test_only_trend)
    else:
        for fold, train, _, _ in folds(evaluation, gap=gap):
            ys[fold], _ = make_target(task, ex, train)
    pred = pred.copy()
    pred["y"] = [ys[f][r] for f, r in zip(pred.fold, pred.row)]
    pred["id"] = ex.id.to_numpy()[pred.row]
    return pred[~pred.y.isna()]


def average_seeds(p, kind):
    probs = [c for c in p.columns if c.startswith("prob_")]
    keys = ["row", "fold", "id", "y"]
    if "seed" not in p.columns:          # one run (baselines, linear models): keep its own predicted class
        return p[keys + ["pred"] + probs].drop_duplicates(["row", "fold"])
    if kind == "regression" or not probs:
        return p.groupby(keys, as_index=False).pred.mean()
    a = p.groupby(keys, as_index=False)[probs].mean()
    a["pred"] = a[probs].to_numpy().argmax(1).astype(float)
    return a


def chosen_window(evaluation, task, model, windows):
    d = C.RESULTS / "tuning" / evaluation / task
    score = {}
    for w in windows:
        v = [json.loads(f.read_text()).get("validation_score", np.nan) for f in d.glob(f"{model}_w{w}_fold*.json")]
        if v and not np.all(np.isnan(v)):
            score[w] = np.nanmean(v)
    return max(score, key=score.get) if score else min(windows)


def summarize(evaluation, task, ex, n_boot):
    kind = TASKS[task][0]; k = n_classes(task)
    original = task in ("lh_level", "e3g_level")
    pdir = C.RESULTS / "predictions" / evaluation / task
    if not pdir.exists():
        return [], []
    loaded = {f.stem: with_targets(pd.read_csv(f), task, evaluation, ex, gap_of(f.stem)) for f in sorted(pdir.glob("*.csv"))}
    ref = "person_median" if evaluation == "temporal" else "overall_median"
    rows, allw = [], []
    for model, p in loaded.items():
        if "null" in p:
            null, p = p[p.null > 0], p[p.null == 0]
        else:
            null = None
        if "window" in p:
            for w, g in p.groupby("window"):
                allw.append({"task": task, "model": model, "window": w,
                             **metrics(average_seeds(g, kind), kind, k, original)})
            w = chosen_window(evaluation, task, model, sorted(p.window.unique()))
            p = p[p.window == w]
            if null is not None:
                null = null[null.window == w]
        else:
            w = None
        seed_m = [metrics(g, kind, k, original) for _, g in p.groupby("seed")] if "seed" in p else []
        avg = average_seeds(p, kind)
        m = metrics(avg, kind, k, original)
        out = {"task": task, "model": model, "window": w, "test_days": len(avg), "participants": avg.id.nunique(), **m}
        for b in (ref, "calendar") + (("person_calendar",) if evaluation == "temporal" else ()):
            if b in loaded and b != model:
                bavg = average_seeds(loaded[b], kind).set_index(["row", "fold"]).loc[avg.set_index(["row", "fold"]).index].reset_index()
                ci, dci = bootstrap(avg, kind, k, original, other=bavg, n=n_boot)
                bm = metrics(bavg, kind, k, original)
                for key in m:
                    # paired: regression Spearman differences use the groups both models have (common.metrics)
                    out[f"{key}_minus_{b}"] = dci[key][3] if key in dci else m[key] - bm.get(key, np.nan)
                    if key in dci:
                        out[f"{key}_minus_{b}_ci"] = f"[{dci[key][0]:.3f}, {dci[key][1]:.3f}]"
                        out[f"{key}_minus_{b}_p"] = dci[key][2]
        ci, _ = bootstrap(avg, kind, k, original, n=n_boot)
        for key in m:
            if key in ci:
                out[f"{key}_ci"] = f"[{ci[key][0]:.3f}, {ci[key][1]:.3f}]"
        if seed_m:
            main = MAIN_METRIC[kind]
            v = [s[main] for s in seed_m]
            out[f"{main}_seed_range"] = f"{min(v):.3f}-{max(v):.3f}"
        if null is not None and len(null):
            main = MAIN_METRIC[kind]
            nv = [metrics(g, kind, k, original)[main] for _, g in null.groupby("null")]
            out[f"{main}_null_mean"], out[f"{main}_null_95th"] = np.mean(nv), np.percentile(nv, 95)
        rows.append(out)
        # binned regression outputs
        if kind == "regression":
            parts = []
            for fold, train, test, _ in folds(evaluation):
                g = avg[avg.fold == fold]
                if g.empty:
                    continue
                full = np.full(len(ex), np.nan); full[g.row] = g.pred
                res = bin_regression(task, full, ex, train)
                if res is None:
                    break
                ctask, cls = res
                yc, _ = make_target(ctask, ex, train)
                parts.append(pd.DataFrame({"row": g.row, "fold": fold, "id": g.id, "y": yc[g.row], "pred": cls[g.row]}))
            if parts:
                b = pd.concat(parts).dropna()
                rows.append({"task": f"{ctask} (binned from {task})", "model": model, "window": w,
                             "test_days": len(b), **metrics(b, "classification", n_classes(ctask))})
    return rows, allw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=C.N_BOOTSTRAP)
    a = ap.parse_args()
    ex = examples()
    out = C.RESULTS / "tables"; out.mkdir(parents=True, exist_ok=True)
    md = ["# Results summary", ""]
    for ev in ["temporal"]:                 # LOSO dropped 2026-11-30
        rows, allw = [], []
        for task in TASKS:
            r, w = summarize(ev, task, ex, a.bootstrap)
            rows += r; allw += w
        if not rows:
            continue
        s = pd.DataFrame(rows)
        # Holm-Bonferroni over the primary comparisons: every model vs the calendar baseline, on each task's main
        # metric, within this evaluation. Everything else is descriptive.
        s["primary_p"] = np.nan
        for kind, main in MAIN_METRIC.items():
            col = f"{main}_minus_calendar_p"
            if col in s:
                sel = (s[col].notna() & ~s.model.isin(BASELINES) & ~s.model.str.contains("__")   # ablations are descriptive
                       & s.task.isin([t for t in MAIN_TASKS if TASKS[t][0] == kind]))   # the 12 main tasks only
                s.loc[sel, "primary_p"] = s.loc[sel, col]
        sel = s.primary_p.notna()
        s["primary_p_holm"] = np.nan
        if sel.any():
            s.loc[sel, "primary_p_holm"] = holm(s.loc[sel, "primary_p"])
        # second family: every model vs the personalized calendar
        # (person's own level + cycle-day pattern), the fair comparator when the model knows the person's earlier days
        # Classification only: for regression, within-person Spearman against the personalized calendar equals that
        # against the calendar (a per-person constant doesn't change the ranking), so it would repeat family 1.
        s["personal_p"] = np.nan
        for kind, main in [("classification", MAIN_METRIC["classification"])]:
            col = f"{main}_minus_person_calendar_p"
            if col in s:
                sel = (s[col].notna() & ~s.model.isin(BASELINES) & ~s.model.str.contains("__")
                       & s.task.isin([t for t in MAIN_TASKS if TASKS[t][0] == kind]))
                s.loc[sel, "personal_p"] = s.loc[sel, col]
        sel = s.personal_p.notna()
        s["personal_p_holm"] = np.nan
        if sel.any():
            s.loc[sel, "personal_p_holm"] = holm(s.loc[sel, "personal_p"])
        s.to_csv(out / f"{ev}_summary.csv", index=False)
        pd.DataFrame(allw).to_csv(out / f"{ev}_all_windows.csv", index=False)
        cols = [c for c in ["task", "model", "window", "within_person_spearman", "within_person_spearman_ci", "mae",
                            "mae_original", "balanced_accuracy", "balanced_accuracy_ci", "macro_f1", "auc",
                            "primary_p_holm", "personal_p_holm"] if c in s]
        md += [f"## {ev}", "", "```", s[cols].round(3).to_string(index=False), "```", ""]
        print(f"{ev}: {len(s)} rows")
    (out / "summary.md").write_text("\n".join(md))


if __name__ == "__main__":
    main()
