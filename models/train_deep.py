"""Deep models (step 5): 1D CNN and GRU, each with and without modality dropout.

    python -m models.train_deep --model gru [--tasks ...] [--windows 7 14] [--evaluations temporal] [--folds 1]
    models: cnn, gru, cnn_md, gru_md

For each task, evaluation, window and fold:
  1. tuning (nested, test rows never used): every setting in config.CNN_GRID / GRU_GRID is trained on each inner
     training part with early stopping on the inner validation loss; the setting with the lowest mean validation
     loss wins. For *_md models, the base setting is chosen first and then the dropout probability p from
     config.MODALITY_DROPOUT_GRID
  2. refit on all of the fold's training rows for the median best epoch, once per seed in config.SEEDS
  3. predict the test rows
Regression targets are standardized on the training rows; classification uses class weights from inverse class
frequency in the training rows. Settings chosen per fold are saved in results/tuning/.
Writes results/predictions/<evaluation>/<task>/<model>.csv (columns window, seed).
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from common import config as C
from common.data import evaluations_for, examples, folds, save_predictions, windows
from common.tasks import MAIN_TASKS, TASKS, make_target, n_classes
from models.sequence_models import fit, modality_groups, predict

torch.set_num_threads(1)


def prepare(task, ex, mask):
    """Targets for the rows in mask, standardized (regression) or with class weights (classification)."""
    kind = TASKS[task][0]
    y, _ = make_target(task, ex, mask)
    keep = mask & ~np.isnan(y)
    if kind == "regression":
        mu, sd = np.mean(y[keep]), np.std(y[keep]) or 1.0
        return y, keep, (mu, sd), None
    k = n_classes(task)
    counts = np.bincount(y[keep].astype(int), minlength=k).astype(float)
    w = np.where(counts > 0, counts.sum() / (k * np.maximum(counts, 1)), 0.0)
    return y, keep, (0.0, 1.0), torch.tensor(w, dtype=torch.float32)


def tune(task, ex, x, inner, arch, groups, grid, md_grid, seed, loss_name="mse"):
    """Returns the chosen settings, dropout p and median best epoch."""
    kind = TASKS[task][0]; k = n_classes(task) or 1

    def inner_loss(settings, p):
        losses, epochs = [], []
        for itr, iva in inner:
            y, a, (mu, sd), cw = prepare(task, ex, itr)
            b = iva & ~np.isnan(y)
            yt, yv = (y[a] - mu) / sd, (y[b] - mu) / sd
            _, ep, loss = fit(x[a], yt, arch, kind, k, settings, groups, seed, C.MAX_EPOCHS,
                              validation=(x[b], yv), md_p=p, class_weights=cw, loss=loss_name)
            losses.append(loss); epochs.append(ep)
        return np.mean(losses), int(np.median(epochs))

    results = [(inner_loss(s, 0.0), s) for s in grid]
    (best_loss, best_epoch), best = min(results, key=lambda r: r[0][0])
    p = 0.0
    if md_grid:
        md = [(inner_loss(best, q), q) for q in md_grid]
        (best_loss, best_epoch), p = min(md, key=lambda r: r[0][0])
    return best, p, best_epoch, float(best_loss)


def run(task, evaluation, w, ex, model_name, n_folds, gap=0, loss="mse"):
    arch = model_name.split("_")[0]
    use_md = model_name.endswith("_md")
    save_name = model_name + (f"__gap{gap}" if gap else "") + ("__l1" if loss == "l1" else "")
    kind = TASKS[task][0]; k = n_classes(task) or 1
    x, channels = windows(w)
    groups = modality_groups(channels)
    grid = C.CNN_GRID if arch == "cnn" else C.GRU_GRID
    rows = []
    tdir = C.RESULTS / "tuning" / evaluation / task
    tdir.mkdir(parents=True, exist_ok=True)
    for fold, train, test, inner in folds(evaluation, n_folds, gap):
        settings, p, epoch, vloss = tune(task, ex, x, inner, arch, groups, grid,
                                         C.MODALITY_DROPOUT_GRID if use_md else None, C.SEEDS[0], loss)
        (tdir / f"{save_name}_w{w}_fold{fold}.json").write_text(json.dumps(
            {"settings": settings, "modality_dropout": p, "epochs": epoch, "validation_score": -vloss,
             "higher_is_better": True}))
        y, a, (mu, sd), cw = prepare(task, ex, train)
        for seed in C.SEEDS:
            m, _, _ = fit(x[a], (y[a] - mu) / sd, arch, kind, k, settings, groups, seed, epoch,
                          md_p=p, class_weights=cw, loss=loss)
            pred, prob = predict(m, x[test], kind)
            d = pd.DataFrame({"row": np.flatnonzero(test), "fold": fold, "window": w, "seed": seed,
                              "pred": pred * sd + mu if kind == "regression" else pred})
            if prob is not None:
                for c in range(prob.shape[1]):
                    d[f"prob_{c}"] = prob[:, c]
            rows.append(d)
        print(f"  {save_name} {task} {evaluation} {w}d fold {fold}: {settings}, p={p}, epochs={epoch}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["cnn", "gru", "cnn_md", "gru_md"])
    ap.add_argument("--tasks", nargs="*", default=MAIN_TASKS)
    ap.add_argument("--windows", nargs="*", type=int, default=C.WINDOWS)
    ap.add_argument("--evaluations", nargs="*", default=["temporal"], help="temporal (main); add loso (optional)")
    ap.add_argument("--folds", type=int, default=None, help="run only the first n folds (for a quick test)")
    ap.add_argument("--gap", type=int, default=0, help="sensitivity check: drop training days within this many days "
                    "before each test and validation block; saved as <model>__gap<N>")
    ap.add_argument("--loss", default="mse", choices=["mse", "l1"],
                    help="regression loss; l1 (absolute error) targets the median, matching MAE; saved as <model>__l1")
    a = ap.parse_args()
    ex = examples()
    for task in a.tasks:
        for ev in [e for e in evaluations_for(task) if e in a.evaluations]:
            rows = []
            for w in a.windows:
                rows += run(task, ev, w, ex, a.model, a.folds, a.gap, a.loss)
            save_predictions(ev, task, a.model + (f"__gap{a.gap}" if a.gap else "") + ("__l1" if a.loss == "l1" else ""), rows)
            print(f"deep: {a.model} {task} {ev} done", flush=True)


if __name__ == "__main__":
    main()
