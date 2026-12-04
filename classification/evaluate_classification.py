"""Evaluation of the classification problem .

    python -m classification.evaluate_classification [--bootstrap 2000]

For every classification task and model with predictions: balanced accuracy and macro-F1 with 95% participant-
bootstrap CIs, AUC (binary tasks), using the window chosen on validation and seed-averaged probabilities (as in
evaluation/evaluate.py). Paired comparisons:
  table5_deep (Holm, 8):   ensemble_deep (cnn_plus + gru_plus) vs gru_md on the 8 hormone rows of Table 5
  table5_tabpfn (Holm, 8): tabpfn vs gru_md, same rows
  vs_original:             ensemble_deep vs each other original model (descriptive)
  descriptive:             every new model vs calendar / person_calendar / gru_md; ablations vs their full model;
                           ensemble_deep vs person_calendar by cycle regularity
Writes results/tables/classification_summary.csv, classification_comparisons.csv, classification_by_regularity.csv.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import config as C
from common.data import examples
from common.metrics import bootstrap, classification_metrics, holm
from common.tasks import n_classes
from evaluation.evaluate import average_seeds, chosen_window, with_targets

# hormone classification tasks, plus Mira phase as a positive control
TABLE5_HORMONE = ["lh_surge", "e3g_tertile", "lh_tertile_rel", "e3g_tertile_rel", "lh_severity", "e3g_severity",
                  "lh_surge_11", "lh_surge_25"]
TASKS = TABLE5_HORMONE + ["phase"]
MODELS = ["person_median", "overall_median", "calendar", "person_calendar", "linear", "cnn", "gru", "cnn_md", "gru_md",
          "gru_plus", "cnn_plus", "ensemble_deep", "tabpfn", "gru_plus__noprior", "gru_plus__nocontext",
          "gru_plus__nophase"]
ORIGINAL = ["linear", "cnn", "gru", "cnn_md", "gru_md"]
NEW = ["gru_plus", "cnn_plus", "ensemble_deep", "tabpfn"]
ABLATIONS = {"gru_plus__noprior": "gru_plus", "gru_plus__nocontext": "gru_plus", "gru_plus__nophase": "gru_plus"}


def load(task, model, ex):
    f = C.RESULTS / "predictions" / "temporal" / task / f"{model}.csv"
    if not f.exists():
        return None, None
    p = with_targets(pd.read_csv(f), task, "temporal", ex)
    if "null" in p:
        p = p[p.null == 0]
    w = None
    if "window" in p:
        w = chosen_window("temporal", task, model, sorted(p.window.unique()))
        p = p[p.window == w]
    return average_seeds(p, "classification").sort_values(["fold", "row"]).reset_index(drop=True), w


def auc(d, k):
    if k != 2 or "prob_1" not in d or d.y.nunique() < 2 or d.prob_1.nunique() < 2:
        return np.nan
    return roc_auc_score(d.y, d.prob_1)


def compare(a, b, k, n):
    b = b.set_index(["row", "fold"]).loc[a.set_index(["row", "fold"]).index].reset_index()
    _, dci = bootstrap(a, "classification", k, other=b, n=n)
    lo, hi, p, obs = dci["balanced_accuracy"]
    return {"difference": obs, "ci_low": lo, "ci_high": hi, "p": p}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=C.N_BOOTSTRAP)
    a = ap.parse_args()
    ex = examples()
    out = C.RESULTS / "tables"
    summary, comps, reg = [], [], []
    for task in TASKS:
        k = n_classes(task)
        preds = {}
        for model in MODELS:
            d, w = load(task, model, ex)
            if d is None:
                continue
            preds[model] = d
            ci, _ = bootstrap(d, "classification", k, n=a.bootstrap)
            m = classification_metrics(d, k)
            summary.append({"task": task, "model": model, "window": w, "test_days": len(d),
                            "participants": d.id.nunique(), "balanced_accuracy": m["balanced_accuracy"],
                            "ba_low": ci["balanced_accuracy"][0], "ba_high": ci["balanced_accuracy"][1],
                            "macro_f1": m["macro_f1"], "f1_low": ci["macro_f1"][0], "f1_high": ci["macro_f1"][1],
                            "auc": auc(d, k)})
        pairs = [(m, b, "descriptive") for m in NEW for b in ["calendar", "person_calendar", "gru_md"]]
        pairs += [(ab, full, "ablation") for ab, full in ABLATIONS.items()]
        pairs += [(m, "person_calendar", "descriptive") for m in ORIGINAL]
        pairs += [("ensemble_deep", m, "vs_original") for m in ORIGINAL if m != "gru_md"]
        if task in TABLE5_HORMONE:                  # rules for when the new models are used
            pairs += [("ensemble_deep", "gru_md", "table5_deep"), ("tabpfn", "gru_md", "table5_tabpfn")]
        for m, b, family in pairs:
            if m in preds and b in preds:
                comps.append({"task": task, "model": m, "versus": b, "family": family,
                              **compare(preds[m], preds[b], k, a.bootstrap)})
        if "ensemble_deep" in preds and "person_calendar" in preds:
            irr = ex.irregular.to_numpy()
            for label, val in [("regular", False), ("irregular", True)]:
                keep = lambda d: d[pd.Series(irr[d.row]).eq(val).to_numpy()]
                e, pc = keep(preds["ensemble_deep"]), keep(preds["person_calendar"])
                if e.id.nunique() >= 5:
                    r = compare(e, pc, k, a.bootstrap)
                    reg.append({"task": task, "group": label, "participants": e.id.nunique(),
                                "deep_ensemble": classification_metrics(e, k)["balanced_accuracy"],
                                "person_calendar": classification_metrics(pc, k)["balanced_accuracy"], **r})
        print(f"evaluated {task}", flush=True)
    s, c = pd.DataFrame(summary), pd.DataFrame(comps)
    c["p_holm"] = np.nan
    for fam in ["table5_deep", "table5_tabpfn"]:
        sel = c.family == fam
        if sel.any():
            c.loc[sel, "p_holm"] = holm(c.loc[sel, "p"])
    prim = c.family.isin(["table5_deep", "table5_tabpfn"])
    s.to_csv(out / "classification_summary.csv", index=False)
    c.to_csv(out / "classification_comparisons.csv", index=False)
    pd.DataFrame(reg).to_csv(out / "classification_by_regularity.csv", index=False)
    print(c[prim].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
