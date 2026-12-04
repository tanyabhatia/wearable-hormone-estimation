"""Apply the balanced class decision to TabPFN predictions that were saved without it (temporal split).

    python -m models.rebalance_tabpfn     (from the repository root)

The TabPFN runs of 2026-11-30 predicted the class with the largest probability. With imbalanced classes this never
predicts a rare class (LH surge: "no surge" on every test day), unlike every other model here, which balances classes
(class-weighted losses; logistic regression with class_weight="balanced"; the calendar's class-frequency ratio).
This script recomputes only the predicted class: each class's saved probability is divided by that class's
frequency in the fold's training rows (labelled), and the largest wins (the same rule as
models.train_tabpfn.balanced_decision, which new runs use). Probabilities, and so AUC, are unchanged.

For each classification task with results/predictions/temporal/<task>/tabpfn.csv:
  - files already marked balanced (column decision = "balanced", written by new runs and by this script) are skipped
  - otherwise the unbalanced predictions are kept as tabpfn__unbalanced.csv, outside the comparison families, and
    tabpfn.csv is rewritten with the balanced predicted class and the marker. Safe to run more than once.
Limits: the frequencies come from all labelled training rows of the fold, not only TabPFN's (random) context subset,
and the window and settings were chosen on validation with the old decision rule (a GPU rerun of
models/train_tabpfn.py would redo both with the balanced rule).
"""
import shutil

import numpy as np
import pandas as pd

from common import config as C
from common.data import examples, folds
from common.tasks import TASKS, make_target, n_classes
from models.train_tabpfn import balanced_decision


def main():
    ex = examples()
    fold_train = {fold: train for fold, train, _, _ in folds("temporal")}
    for task, (kind, _, _) in TASKS.items():
        if kind != "classification":
            continue
        d = C.RESULTS / "predictions" / "temporal" / task
        f, orig = d / "tabpfn.csv", d / "tabpfn__unbalanced.csv"
        if not f.exists():
            continue
        cur = pd.read_csv(f)
        if "decision" in cur and (cur.decision == "balanced").all():
            print(f"{task}: already balanced, skipped")
            continue
        if not orig.exists():
            shutil.copy(f, orig)
        p = pd.read_csv(orig)
        k = n_classes(task)
        probs = [f"prob_{c}" for c in range(k)]
        out = []
        for fold, g in p.groupby("fold"):
            y, _ = make_target(task, ex, fold_train[fold])
            yt = y[fold_train[fold] & ~np.isnan(y)]
            g = g.copy()
            g["pred"] = balanced_decision(g[probs].to_numpy(), yt, k)
            out.append(g)
        new = pd.concat(out).loc[p.index]
        new["decision"] = "balanced"
        new.to_csv(f, index=False)
        before = p.pred.value_counts().sort_index().to_dict()
        after = new.pred.value_counts().sort_index().to_dict()
        print(f"{task}: predicted classes {before} -> {after}")


if __name__ == "__main__":
    main()
