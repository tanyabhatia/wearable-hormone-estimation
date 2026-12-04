"""Linear models (step 4): ridge regression and logistic regression on the flattened window.

    python -m models.train_linear [--tasks ...] [--windows 7 14] [--evaluations temporal loso] [--no-null]

For each task, evaluation, window length and fold:
  - tune the penalty on the inner validation splits (nested; the test rows are never used)
    ridge: alpha in config.RIDGE_ALPHAS, scored by validation MSE
    logistic: C in config.LOGISTIC_C, class_weight="balanced", scored by validation balanced accuracy
  - refit on all of the fold's training rows and predict the test rows
  - null check: shuffle the targets within each person's training rows, refit with the chosen penalty,
    predict the real test rows; config.N_NULL times (temporal evaluation)
Writes results/predictions/<evaluation>/<task>/linear.csv (column `window`; null runs have null = 1..N_NULL).
"""
import argparse
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score

from common import config as C
from common.data import evaluations_for, examples, folds, save_predictions, windows
from common.tasks import MAIN_TASKS, TASKS, make_target, n_classes

warnings.filterwarnings("ignore", category=UserWarning)


def model_for(kind, p):
    if kind == "regression":
        return Ridge(alpha=p)
    return LogisticRegression(C=p, class_weight="balanced", max_iter=2000)


def score(kind, m, x, y):
    if kind == "regression":
        return -np.mean((m.predict(x) - y) ** 2)
    return balanced_accuracy_score(y, m.predict(x))


def standardize(y_tr, y_all, kind):
    if kind != "regression":
        return y_all, (0.0, 1.0)
    mu, sd = np.nanmean(y_tr), np.nanstd(y_tr) or 1.0
    return (y_all - mu) / sd, (mu, sd)


def run(task, evaluation, w, ex, null):
    kind = TASKS[task][0]; k = n_classes(task)
    x, _ = windows(w)
    flat = x.reshape(len(x), -1)
    grid = C.RIDGE_ALPHAS if kind == "regression" else C.LOGISTIC_C
    rows = []
    rng = np.random.default_rng(0)
    for fold, train, test, inner in folds(evaluation):
        # tuning: targets made from each inner training part (relative scaling and cutoffs use training rows only)
        scores = np.zeros(len(grid))
        for itr, iva in inner:
            yi, _ = make_target(task, ex, itr)
            a, b = itr & ~np.isnan(yi), iva & ~np.isnan(yi)
            ys, _ = standardize(yi[a], yi, kind)
            for j, p in enumerate(grid):
                m = model_for(kind, p).fit(flat[a], ys[a])
                scores[j] += score(kind, m, flat[b], ys[b])
        p = grid[int(np.argmax(scores))]
        tdir = C.RESULTS / "tuning" / evaluation / task; tdir.mkdir(parents=True, exist_ok=True)
        (tdir / f"linear_w{w}_fold{fold}.json").write_text(json.dumps(
            {"setting": p, "validation_score": float(scores.max() / len(inner)), "higher_is_better": True}))
        y, _ = make_target(task, ex, train)
        a = train & ~np.isnan(y)
        ys, (mu, sd) = standardize(y[a], y, kind)
        runs = [(0, ys)]
        if null and evaluation == "temporal":
            for r in range(1, C.N_NULL + 1):
                yp = ys.copy()
                for pid in np.unique(ex.id[a]):
                    idx = np.flatnonzero(a & (ex.id == pid).to_numpy())
                    yp[idx] = yp[rng.permutation(idx)]
                runs.append((r, yp))
        for r, yt in runs:
            m = model_for(kind, p).fit(flat[a], yt[a])
            d = pd.DataFrame({"row": np.flatnonzero(test), "fold": fold, "window": w, "null": r, "setting": p})
            if kind == "regression":
                d["pred"] = m.predict(flat[test]) * sd + mu
            else:
                prob = m.predict_proba(flat[test])
                full = np.zeros((len(prob), k)); full[:, m.classes_.astype(int)] = prob
                d["pred"] = full.argmax(1).astype(float)
                for c in range(k):
                    d[f"prob_{c}"] = full[:, c]
            rows.append(d)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=MAIN_TASKS + ["lh_surge_11", "lh_surge_25", "phase"])
    ap.add_argument("--windows", nargs="*", type=int, default=C.WINDOWS)
    ap.add_argument("--evaluations", nargs="*", default=["temporal"], help="temporal (main); add loso (optional)")
    ap.add_argument("--no-null", action="store_true")
    a = ap.parse_args()
    ex = examples()
    for task in a.tasks:
        for ev in [e for e in evaluations_for(task) if e in a.evaluations]:
            rows = []
            for w in a.windows:
                rows += run(task, ev, w, ex, null=not a.no_null)
                print(f"linear: {task} / {ev} / {w}d", flush=True)
            save_predictions(ev, task, "linear", rows)


if __name__ == "__main__":
    main()
