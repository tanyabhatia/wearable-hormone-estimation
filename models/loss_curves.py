"""Loss curves (diagnostic): training and validation loss per epoch for each task's chosen deep model.

    python -m models.loss_curves [--tasks ...] [--epochs 60]     (from the repository root)

For each task, the deep model chosen on validation (results/tuning/best_deep_model_by_validation.json; GRU + modality
dropout for tasks not in it) at its chosen window, with the settings it picked in each outer fold
(results/tuning/temporal/<task>/<model>_w<window>_fold<k>.json), is retrained on that fold's last (largest) inner
training part and scored on the inner validation part after every epoch, with early stopping switched off. This is
the same split that chose the settings and epochs; test days are never used. Seed = config.SEEDS[0].
Training loss is the mean batch loss as trained (with modality dropout and dropout on), so it can sit above the
validation loss early on.
Writes results/tables/loss_curves_temporal.csv (per task, fold, epoch); the figure is made by
figures.training_and_diagnostics.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from common import config as C
from common.data import examples, folds, windows
from common.tasks import EXTRA_TASKS, MAIN_TASKS, TASKS, n_classes
from evaluation.evaluate import chosen_window
from models.sequence_models import fit, modality_groups
from models.train_deep import prepare

torch.set_num_threads(1)
EV = "temporal"


def curves(task, model, epochs, ex):
    kind = TASKS[task][0]; k = n_classes(task) or 1
    w = chosen_window(EV, task, model, C.WINDOWS)
    x, channels = windows(w)
    groups = modality_groups(channels)
    rows = []
    for fold, train, test, inner in folds(EV):
        f = C.RESULTS / "tuning" / EV / task / f"{model}_w{w}_fold{fold}.json"
        if not f.exists():
            continue
        tj = json.loads(f.read_text())
        itr, iva = list(inner)[-1]
        y, a, (mu, sd), cw = prepare(task, ex, itr)
        b = iva & ~np.isnan(y)
        hist = []
        _, best_epoch, _ = fit(x[a], (y[a] - mu) / sd, model.split("_")[0], kind, k, tj["settings"], groups,
                               C.SEEDS[0], epochs, validation=(x[b], (y[b] - mu) / sd),
                               md_p=tj.get("modality_dropout", 0.0), class_weights=cw, history=hist, patience=10 ** 6)
        for h in hist:
            rows.append({"task": task, "model": model, "window": w, "fold": fold, **h,
                         "early_stopping_epoch": best_epoch, "epochs_used_in_refit": tj["epochs"]})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=MAIN_TASKS + EXTRA_TASKS + ["phase"])
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    csv = C.RESULTS / "tables" / "loss_curves_temporal.csv"
    ex = examples()
    best = json.loads((C.RESULTS / "tuning" / "best_deep_model_by_validation.json").read_text())
    old = pd.read_csv(csv) if csv.exists() else pd.DataFrame(columns=["task"])
    for t in a.tasks:
        model = best.get(t) or ("gru" if t == "phase" else "gru_md")
        rows = curves(t, model, a.epochs, ex)
        old = pd.concat([old[old.task != t], pd.DataFrame(rows)], ignore_index=True)
        old.to_csv(csv, index=False)
        print(f"{t} ({model}) done", flush=True)


if __name__ == "__main__":
    main()
