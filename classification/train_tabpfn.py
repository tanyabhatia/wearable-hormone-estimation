"""TabPFN v2 classifier on the gradient-boosting feature set. Standalone model.

    python -m classification.train_tabpfn --checkpoint /path/to/tabpfn-v2-classifier.ckpt [--tasks ...] [--folds n]

For each task and temporal fold: TabPFN sees the fold's training rows as its context (204 window summaries of
the 28-day window + person-context features, past-only encoding) and predicts the test rows. Fixed settings, no
tuning: 1 estimator, a context of 1,024 training rows sampled per seed (all rows if fewer),
balance_probabilities=True, 3 seeds (probabilities averaged in evaluation).
Writes results/predictions/temporal/<task>/tabpfn.csv (window 28) and a tuning record per fold, so
evaluation/evaluate.chosen_window finds the window.
"""
import argparse
import hashlib
import json
import os

os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
os.environ["TABPFN_ALLOW_CPU_LARGE_DATASET"] = "1"   # a CPU speed guard only (> 1,000 rows); the model supports 10,000

import numpy as np
import pandas as pd
import torch

from common import config as C
from common.data import examples, folds, save_predictions, windows
from common.tasks import CLASSIFICATION_TASKS, make_target, n_classes
from classification.context import context_features
from classification.features import window_features

torch.set_num_threads(1)
WINDOW = 28
N_ESTIMATORS = 1
CONTEXT = 1024            # training rows sampled per seed


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(task, ex, F, checkpoint, n_folds):
    from tabpfn import TabPFNClassifier
    k = n_classes(task)
    rows = []
    tdir = C.RESULTS / "tuning" / "temporal" / task; tdir.mkdir(parents=True, exist_ok=True)
    for fold, train, test, _ in folds("temporal", n_folds):
        y, _ = make_target(task, ex, train)
        ctx, _, _ = context_features(task, ex, train, y)
        X = np.column_stack([F, ctx]).astype(np.float32)
        a = train & np.isfinite(y)
        for seed in C.SEEDS:
            fit = np.flatnonzero(a)
            if len(fit) > CONTEXT:
                fit = np.sort(np.random.default_rng(seed).choice(fit, CONTEXT, replace=False))
            m = TabPFNClassifier(model_path=str(checkpoint), device="cpu", n_estimators=N_ESTIMATORS,
                                 balance_probabilities=True, n_jobs=1, random_state=seed)
            m.fit(X[fit], y[fit].astype(int))
            p = m.predict_proba(X[test])
            prob = np.zeros((test.sum(), k)); prob[:, m.classes_.astype(int)] = p
            d = pd.DataFrame({"row": np.flatnonzero(test), "fold": fold, "window": WINDOW, "seed": seed,
                              "pred": prob.argmax(1).astype(float)})
            for c in range(k):
                d[f"prob_{c}"] = prob[:, c]
            rows.append(d)
        (tdir / f"tabpfn_w{WINDOW}_fold{fold}.json").write_text(json.dumps(
            {"settings": {"n_estimators": N_ESTIMATORS, "context": CONTEXT, "balance_probabilities": True},
             "validation_score": 0.0, "higher_is_better": True, "note": "fixed settings, not tuned"}))
        print(f"  tabpfn {task} fold {fold}: {min(a.sum(), CONTEXT)} of {a.sum()} training rows as context", flush=True)
    save_predictions("temporal", task, "tabpfn", rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="local TabPFN v2 classifier checkpoint (.ckpt)")
    ap.add_argument("--tasks", nargs="*", default=CLASSIFICATION_TASKS + ["phase", "lh_surge_11", "lh_surge_25"])
    ap.add_argument("--folds", type=int, default=None)
    a = ap.parse_args()
    if not os.path.isfile(a.checkpoint):
        ap.error(f"checkpoint not found: {a.checkpoint}")
    print(f"checkpoint {a.checkpoint} sha256 {sha256(a.checkpoint)}", flush=True)
    ex = examples()
    x, channels = windows(WINDOW)
    F, _ = window_features(x, channels)
    for task in a.tasks:
        run(task, ex, F, a.checkpoint, a.folds)
        print(f"tabpfn: {task} done", flush=True)


if __name__ == "__main__":
    main()
