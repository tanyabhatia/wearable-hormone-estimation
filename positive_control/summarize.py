"""Positive control summary: how well each model predicts Mira's 4 phases (temporal split, from saved predictions).

    python -m positive_control.summarize [--bootstrap 2000]     (from the repository root)

Same window choice (validation), seed averaging, targets and participant bootstrap as evaluation.evaluate.
Writes, in results/tables/:
  positive_control_phase.csv          balanced accuracy and macro-F1 per model (95% CI), paired difference vs the
                                      calendar, and for the GRU with inputs removed, the paired difference vs the full GRU
  positive_control_phase_recall.csv   recall per phase (share of each true phase predicted correctly)
Descriptive: not part of the Holm family.
"""
import argparse

import numpy as np
import pandas as pd

from common import config as C
from common.data import examples
from common.metrics import bootstrap, metrics
from common.tasks import PHASES, TASKS, n_classes
from evaluation.evaluate import average_seeds, chosen_window, with_targets

EV, TASK = "temporal", "phase"
MODELS = ["overall_median", "person_median", "calendar", "person_calendar", "linear", "cnn", "cnn_md", "gru", "gru_md"]
ABLATED = "gru"
ABLATIONS = ["no_calendar", "wearables_only", "fitbit_only", "no_fitbit", "no_glucose", "no_symptoms"]
PUBLISHED = (0.63, 0.68)          # published 4-phase accuracy from wearables


def load(model, ex):
    f = C.RESULTS / "predictions" / EV / TASK / f"{model}.csv"
    if not f.exists():
        return None
    p = pd.read_csv(f)
    if "null" in p:
        p = p[p.null == 0]
    if "window" in p:
        p = p[p.window == chosen_window(EV, TASK, model, sorted(p.window.unique()))]
    return average_seeds(with_targets(p, TASK, EV, ex), TASKS[TASK][0])


def paired(d, ref, k, n):
    b = ref.set_index(["row", "fold"]).loc[d.set_index(["row", "fold"]).index].reset_index()
    _, dci = bootstrap(d, "classification", k, other=b, n=n)
    lo, hi, p, obs = dci["balanced_accuracy"]
    return obs, f"[{lo:.3f}, {hi:.3f}]", p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=C.N_BOOTSTRAP)
    a = ap.parse_args()
    ex = examples(); k = n_classes(TASK)
    P = {m: load(m, ex) for m in MODELS + [f"{ABLATED}__{ab}" for ab in ABLATIONS]}
    P = {m: d for m, d in P.items() if d is not None}
    rows, recall = [], []
    for m, d in P.items():
        met = metrics(d, "classification", k)
        ci, _ = bootstrap(d, "classification", k, n=a.bootstrap)
        r = {"model": m, "window": chosen_window(EV, TASK, m.split("__")[0], C.WINDOWS) if m not in MODELS[:4] else np.nan,
             "test_days": len(d), "balanced_accuracy": met["balanced_accuracy"],
             "balanced_accuracy_ci": "[{:.3f}, {:.3f}]".format(*ci["balanced_accuracy"]),
             "macro_f1": met["macro_f1"], "macro_f1_ci": "[{:.3f}, {:.3f}]".format(*ci["macro_f1"])}
        if m != "calendar" and "calendar" in P:
            r["minus_calendar"], r["minus_calendar_ci"], r["minus_calendar_p"] = paired(d, P["calendar"], k, a.bootstrap)
        if "__" in m and ABLATED in P:
            r["minus_full_gru"], r["minus_full_gru_ci"], r["minus_full_gru_p"] = paired(d, P[ABLATED], k, a.bootstrap)
        rows.append(r)
        y, yp = d.y.to_numpy(int), d.pred.to_numpy(int)
        for i, ph in enumerate(PHASES):
            recall.append({"model": m, "phase": ph, "days": int((y == i).sum()),
                           "recall": float((yp[y == i] == i).mean()) if (y == i).any() else np.nan})
        print(f"{m}: balanced accuracy {met['balanced_accuracy']:.3f}", flush=True)
    res, rec = pd.DataFrame(rows), pd.DataFrame(recall)
    res.to_csv(C.RESULTS / "tables" / "positive_control_phase.csv", index=False)
    rec.to_csv(C.RESULTS / "tables" / "positive_control_phase_recall.csv", index=False)


if __name__ == "__main__":
    main()
