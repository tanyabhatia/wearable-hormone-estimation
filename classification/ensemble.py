"""Ensembles: equal-weight mean of the members' class probabilities, each member averaged
over seeds and taken at its window chosen on validation.

    python -m classification.ensemble [--tasks ...]

  ensemble_deep  cnn_plus + gru_plus, deep members only
(The first planned ensemble, gbm + gru_plus, was dropped from the report.)
Writes results/predictions/temporal/<task>/<name>.csv.
"""
import argparse

import numpy as np
import pandas as pd

from common import config as C
from common.tasks import n_classes
from evaluation.evaluate import chosen_window

TABLE5_TASKS = ["lh_surge", "e3g_tertile", "lh_tertile_rel", "e3g_tertile_rel", "lh_severity", "e3g_severity",
                "lh_surge_11", "lh_surge_25", "phase"]
MEMBERS = {"ensemble_deep": ["cnn_plus", "gru_plus"]}


def seed_mean(task, model, k):
    p = pd.read_csv(C.RESULTS / "predictions" / "temporal" / task / f"{model}.csv")
    if "window" in p:
        p = p[p.window == chosen_window("temporal", task, model, sorted(p.window.unique()))]
    return p.groupby(["row", "fold"])[[f"prob_{c}" for c in range(k)]].mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=TABLE5_TASKS)
    a = ap.parse_args()
    name = "ensemble_deep"
    for task in a.tasks:
        k = n_classes(task)
        parts = [seed_mean(task, m, k) for m in MEMBERS[name]]
        assert parts[0].index.equals(parts[1].index), "members must predict the same rows"
        prob = sum(parts) / len(parts)
        d = prob.reset_index()
        d["pred"] = prob.to_numpy().argmax(1).astype(float)
        out = C.RESULTS / "predictions" / "temporal" / task
        d[["row", "fold", "pred"] + [f"prob_{c}" for c in range(k)]].to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {task} done")


if __name__ == "__main__":
    main()
