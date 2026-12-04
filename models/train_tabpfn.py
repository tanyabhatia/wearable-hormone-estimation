"""TabPFN v2 (step 5, foundation-model comparison): a pretrained tabular transformer on the flattened window.

    python -m models.train_tabpfn [--tasks ...] [--windows 7 14] [--folds 1] [--setting 48 512] [--device cuda]

Same inputs, folds and output format as models/train_linear.py, so TabPFN is scored exactly like every other model.
For each task, window length and fold (temporal evaluation only):
  - features: the flattened window, standardized on the fold's training rows, then PCA fit on the training rows
    (TabPFN v2 was pretrained on at most 500 features and ~10,000 rows)
  - context: a random subset (seed 0) of the labelled training rows, at most `context` rows
  - tuning (nested; the test rows are never used): every setting in config.TABPFN_GRID (PCA components x context
    size) is fit on each inner training part and scored on the inner validation part
    regression: validation MSE on standardized targets; classification: validation balanced accuracy, with the
    predicted class chosen with classes balanced (balanced_decision), as for the other models
  - refit with the chosen setting on the fold's training rows and predict the test rows
TabPFN v2 weights (open licence), n_estimators=1; CPU by default (slow: minutes per fit), --device cuda on a GPU. --setting C N fixes C components and N rows (no tuning).
Writes results/predictions/temporal/<task>/tabpfn.csv (column `window`) and results/tuning/temporal/<task>/tabpfn_w*.
"""
import argparse
import json
import os
import warnings

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score

from common import config as C
from common.data import examples, folds, save_predictions, windows
from common.tasks import MAIN_TASKS, TASKS, make_target, n_classes

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
SEED = 0
DEVICE = "cpu"


def features(flat, train, components):
    """Standardize on the training rows, then PCA fit on the training rows."""
    mu, sd = flat[train].mean(0), flat[train].std(0)
    sd[sd == 0] = 1.0
    z = (flat - mu) / sd
    pca = PCA(n_components=min(components, int(train.sum()), flat.shape[1]), random_state=SEED)
    return pca.fit(z[train]).transform(z)


def fit_predict(kind, k, f, y, train_rows, test, context):
    """Fits TabPFN on at most `context` of train_rows and predicts the test rows. Returns (pred, prob or None)."""
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn.constants import ModelVersion
    rng = np.random.default_rng(SEED)
    rows = train_rows if len(train_rows) <= context else np.sort(rng.choice(train_rows, context, replace=False))
    cls = TabPFNRegressor if kind == "regression" else TabPFNClassifier
    m = cls.create_default_for_version(ModelVersion.V2, device=DEVICE, n_estimators=1, random_state=SEED)
    if kind == "regression":
        m.fit(f[rows], y[rows])
        return m.predict(f[test]), None
    m.fit(f[rows], y[rows].astype(int))
    prob = m.predict_proba(f[test])
    full = np.zeros((len(prob), k)); full[:, m.classes_.astype(int)] = prob
    return balanced_decision(full, y[rows], k), full


def balanced_decision(prob, y_context, k):
    """Predicted class with classes balanced, as the other models are (class-weighted losses, class_weight="balanced"):
    each class's probability is divided by its frequency in the context rows, then the largest wins. TabPFN takes no
    class weights, and with the plain argmax a rare class (e.g. LH surge, ~5% of days) is never predicted. The
    probabilities themselves (and so AUC) are unchanged. Added 2026-11-30."""
    prior = np.bincount(y_context.astype(int), minlength=k) / len(y_context)
    weight = np.where(prior > 0, 1.0 / np.where(prior > 0, prior, 1.0), 0.0)
    return (prob * weight).argmax(1).astype(float)


def standardize(y_tr, y_all, kind):
    if kind != "regression":
        return y_all, (0.0, 1.0)
    mu, sd = np.nanmean(y_tr), np.nanstd(y_tr) or 1.0
    return (y_all - mu) / sd, (mu, sd)


def run(task, w, ex, n_folds, grid):
    kind = TASKS[task][0]; k = n_classes(task)
    x, _ = windows(w)
    flat = x.reshape(len(x), -1)
    rows = []
    tdir = C.RESULTS / "tuning" / "temporal" / task; tdir.mkdir(parents=True, exist_ok=True)
    for fold, train, test, inner in folds("temporal", n_folds):
        scores = np.zeros(len(grid))
        for itr, iva in inner:           # also run for a single setting: the score picks the window in evaluate
            yi, _ = make_target(task, ex, itr)
            a, b = itr & ~np.isnan(yi), iva & ~np.isnan(yi)
            ys, _ = standardize(yi[a], yi, kind)
            for j, s in enumerate(grid):
                f = features(flat, a, s["components"])
                pred, _ = fit_predict(kind, k, f, ys, np.flatnonzero(a), b, s["context"])
                scores[j] += (-np.mean((pred - ys[b]) ** 2) if kind == "regression"
                              else balanced_accuracy_score(ys[b], pred))
        scores /= len(inner)
        best = grid[int(np.argmax(scores))]
        (tdir / f"tabpfn_w{w}_fold{fold}.json").write_text(json.dumps(
            {"setting": best, "validation_score": float(scores.max()),
             "higher_is_better": True}))
        y, _ = make_target(task, ex, train)
        a = train & ~np.isnan(y)
        ys, (mu, sd) = standardize(y[a], y, kind)
        f = features(flat, a, best["components"])
        pred, prob = fit_predict(kind, k, f, ys, np.flatnonzero(a), test, best["context"])
        d = pd.DataFrame({"row": np.flatnonzero(test), "fold": fold, "window": w,
                          "setting": json.dumps(best),
                          "pred": pred * sd + mu if kind == "regression" else pred})
        if prob is not None:
            for c in range(k):
                d[f"prob_{c}"] = prob[:, c]
            d["decision"] = "balanced"              # see balanced_decision; models.rebalance_tabpfn skips these
        rows.append(d)
        print(f"  tabpfn {task} {w}d fold {fold}: {best}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=MAIN_TASKS)
    ap.add_argument("--windows", nargs="*", type=int, default=C.WINDOWS)
    ap.add_argument("--folds", type=int, default=None, help="run only the first n folds (for a quick test)")
    ap.add_argument("--setting", nargs=2, type=int, metavar=("COMPONENTS", "CONTEXT"),
                    help="skip tuning and use this one setting")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    a = ap.parse_args()
    global DEVICE
    DEVICE = a.device
    grid = ([{"components": a.setting[0], "context": a.setting[1]}] if a.setting else C.TABPFN_GRID)
    ex = examples()
    for task in a.tasks:
        rows = []
        for w in a.windows:
            rows += run(task, w, ex, a.folds, grid)
        save_predictions("temporal", task, "tabpfn", rows)
        print(f"tabpfn: {task} temporal done", flush=True)


if __name__ == "__main__":
    main()
