"""Baselines (step 3): simple predictions every model must beat, for every task and evaluation.

    python -m baselines.run_baselines [--tasks lh_level e3g_level ...]     (from the repository root)

  person_median     each person's training median (regression) or most common class; temporal only
  overall_median    the training median or most common class over all participants
  calendar          regression: the median target for that cycle day (days since last period, capped at 38);
                    classification: class probabilities for that cycle day, predicting the class most over-represented
                    relative to its overall frequency. Learned on training rows; unseen or missing cycle day -> overall
  person_calendar   temporal only; the calendar made personal.
                    Regression: person's median + (calendar - overall median), i.e. the person's own level shifted by
                    the population's cycle-day pattern. Classification: class probabilities combining the cycle-day
                    and the person's own class frequencies (each shrunk toward the overall frequency, m = 10):
                    p(c | day, person) proportional to p(c | day) * p(c | person) / p(c); predicted class as for the
                    calendar. The fair comparator when the model knows the person's earlier days
  ceiling           regression only, a reference and NOT a fair baseline: yesterday's measured value for the same
                    person (falls back to the person's median when yesterday has no measurement). Meaningful for the
                    daily level tasks only: for 7-day trends, today's and yesterday's trend share 6 of 7 days
Writes results/predictions/<evaluation>/<task>/<baseline>.csv.
"""
import argparse

import numpy as np
import pandas as pd

from common import config as C
from common.data import evaluations_for, examples, folds, save_predictions
from common.tasks import TASKS, make_target, n_classes


def fit_value(y, kind):
    y = y[~np.isnan(y)]
    if kind == "regression":
        return float(np.median(y))
    return float(pd.Series(y).mode().iloc[0])


def class_probs(pred, k):
    return {f"prob_{c}": (pred == c).astype(float) for c in range(k)}


def run(task, evaluation, ex):
    kind = TASKS[task][0]; k = n_classes(task)
    cday = np.minimum(ex.days_since_period, C.CYCLE_DAY_CAP)
    out = {m: [] for m in ["person_median", "overall_median", "calendar", "ceiling", "person_calendar"]}
    cal_probs = {}
    for fold, train, test, _ in folds(evaluation):
        y, _ = make_target(task, ex, train)
        tr = train & ~np.isnan(y)
        overall = fit_value(y[tr], kind)
        preds = {"overall_median": np.full(len(ex), overall)}
        if evaluation == "temporal":
            per = pd.Series(y[tr]).groupby(ex.id[tr].to_numpy()).agg(lambda s: fit_value(s.to_numpy(), kind))
            preds["person_median"] = ex.id.map(per).fillna(overall).to_numpy(float)
        have = tr & cday.notna()
        if kind == "regression":
            prof = pd.Series(y[have]).groupby(cday[have].to_numpy()).median()
            preds["calendar"] = cday.map(prof).fillna(overall).to_numpy(float)
            if evaluation == "temporal":
                preds["person_calendar"] = preds["person_median"] + (preds["calendar"] - overall)
        else:
            # class probabilities per cycle day, shrunk toward the overall frequency (m-estimate, m = 10); predicted class = largest probability relative
            # to the overall class frequency, so rare classes (LH surge) can be predicted, matching the
            # class-weighted models and the balanced-accuracy metric
            prior = np.bincount(y[tr].astype(int), minlength=k) / tr.sum()
            counts = pd.crosstab(cday[have].to_numpy(), y[have].astype(int)).reindex(columns=range(k), fill_value=0)
            m_est = 10      # shrink each cycle day's class frequencies toward the overall frequency (m-estimate)
            prob_day = (counts + m_est * prior).div(counts.sum(axis=1) + m_est, axis=0)
            probs = prob_day.reindex(cday.to_numpy()).to_numpy()
            probs = np.where(np.isnan(probs), prior, probs)
            cal_probs[fold] = probs
            preds["calendar"] = (probs / np.maximum(prior, 1e-9)).argmax(1).astype(float)
            if evaluation == "temporal":
                pc = pd.crosstab(ex.id[tr].to_numpy(), y[tr].astype(int)).reindex(columns=range(k), fill_value=0)
                prob_person = (pc + m_est * prior).div(pc.sum(axis=1) + m_est, axis=0)
                pp_ = prob_person.reindex(ex.id.to_numpy()).to_numpy()
                pp_ = np.where(np.isnan(pp_), prior, pp_)
                comb = probs * pp_ / np.maximum(prior, 1e-9)
                comb = comb / comb.sum(1, keepdims=True)
                pcal_probs = cal_probs.setdefault("person_calendar", {})
                pcal_probs[fold] = comb
                preds["person_calendar"] = (comb / np.maximum(prior, 1e-9)).argmax(1).astype(float)
        if kind == "regression":
            prev = pd.Series(y, index=pd.MultiIndex.from_arrays([ex.id, ex.day_in_study]))
            yest = pd.Series([prev.get((i, d - 1), np.nan) for i, d in zip(ex.id, ex.day_in_study)]).to_numpy()
            base = preds.get("person_median", preds["overall_median"])
            preds["ceiling"] = np.where(np.isnan(yest), base, yest)
        for m, p in preds.items():
            d = pd.DataFrame({"row": np.flatnonzero(test), "fold": fold, "pred": p[test]})
            if kind == "classification":
                if m == "calendar":
                    d = d.assign(**{f"prob_{c}": cal_probs[fold][test, c] for c in range(k)})
                elif m == "person_calendar":
                    d = d.assign(**{f"prob_{c}": cal_probs["person_calendar"][fold][test, c] for c in range(k)})
                else:
                    d = d.assign(**{c: v[test] for c, v in class_probs(p, k).items()})
            out[m].append(d)
    for m, rows in out.items():
        if rows:
            save_predictions(evaluation, task, m, rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--evaluations", nargs="*", default=["temporal"], help="temporal (main); add loso (optional)")
    a = ap.parse_args()
    ex = examples()
    for task in a.tasks:
        for ev in [e for e in evaluations_for(task) if e in a.evaluations]:
            run(task, ev, ex)
            print(f"baselines done: {task} / {ev}")


if __name__ == "__main__":
    main()
