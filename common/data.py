"""Loading the model inputs, iterating over folds, and saving predictions in one shared format."""
import numpy as np
import pandas as pd

from . import config as C
from .tasks import is_relative

EVALUATIONS = ["temporal"]                 # LOSO dropped 2026-11-30 (team decision); folds_loso.csv is no longer used


def examples():
    return pd.read_csv(C.DATA / "examples.csv")


def windows(w):
    z = np.load(C.DATA / f"windows_{w}d.npz")
    return z["x"], list(z["channels"])


def folds(evaluation, n=None, gap=0):
    """Yields (fold, train_mask, test_mask, inner) with boolean masks over examples.csv rows.
    inner: list of (inner_train_mask, inner_validation_mask) for tuning (nested; never touches the test rows).
    gap (temporal only; sensitivity check, default 0 = the main analysis): also drop training days within `gap`
    days before the test block, and inner-training days within `gap` days before each inner validation block. For
    the 7-day trend targets, gap=6 means no training target shares a hormone day with a test target."""
    f = pd.read_csv(C.DATA / f"folds_{evaluation}.csv")
    day = examples().day_in_study.to_numpy() if gap else None
    for k, g in f.groupby("fold"):
        if n is not None and k >= n:
            break
        g = g.sort_values("row")
        train, test = (g.role == "train").to_numpy(), (g.role == "test").to_numpy()
        if evaluation == "temporal":
            inner = [((g[c] == "train").to_numpy(), (g[c] == "validation").to_numpy())
                     for c in g.columns if c.startswith("inner")]
            if gap:
                keep = day < day[test].min() - gap          # nothing used for training or tuning near the test block
                train = train & keep
                inner = [(itr & (day < day[iva].min() - gap), iva & keep) for itr, iva in inner]
        else:
            val = (g.role == "validation").to_numpy()
            inner = [(train, val)]
            train = train | val                   # refit on all 41 after tuning
        yield k, train, test, inner


def evaluations_for(task):
    """relative tasks need the person's own training days, so they run on the temporal split only."""
    return ["temporal"] if is_relative(task) else EVALUATIONS


def save_predictions(evaluation, task, model, rows):
    """rows: list of DataFrames with columns row, fold, pred (+ prob_k for classification), and optionally window,
    seed, null. Written to results/predictions/<evaluation>/<task>/<model>.csv."""
    out = C.RESULTS / "predictions" / evaluation / task
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(out / f"{model}.csv", index=False)
