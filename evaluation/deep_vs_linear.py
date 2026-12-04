"""Deep sequence models vs the traditional ML model (ridge / logistic regression), temporal split.

    python -m evaluation.deep_vs_linear [--bootstrap 2000]     (from the repository root)

For every main task and the phase positive control: each deep model (1D CNN, 1D CNN + MD, GRU, GRU + MD) minus
ridge / logistic regression on the main metric (within-person Spearman or balanced accuracy), paired on the same
test days and groups, with a participant-bootstrap 95% CI and p-value (as evaluation.evaluate). Two Holm-Bonferroni
families on the main tasks (phase, the positive control, is reported but in neither):
  p_holm_best  primary: each task's best deep model, chosen on validation only
               (results/tuning/best_deep_model_by_validation.json), vs linear: 12 comparisons
  p_holm_all   all 4 deep models vs linear: 48 comparisons (strict: the 4 models on a task are highly correlated)
Same window choice, seeds and targets (test-only trend targets) as evaluation.evaluate. Ridge / logistic sees the
same 60 channels, with the window flattened. Writes results/tables/temporal_deep_vs_linear.csv.
"""
import argparse
import json

import pandas as pd

from common import config as C
from common.data import examples
from common.metrics import bootstrap, holm
from common.tasks import MAIN_TASKS, TASKS, n_classes
from evaluation.evaluate import MAIN_METRIC, average_seeds, chosen_window, with_targets

EV = "temporal"
DEEP = ["cnn", "cnn_md", "gru", "gru_md"]


def load(task, model, ex):
    f = C.RESULTS / "predictions" / EV / task / f"{model}.csv"
    if not f.exists():
        return None
    p = pd.read_csv(f)
    if "null" in p:
        p = p[p.null == 0]
    if "window" in p:
        p = p[p.window == chosen_window(EV, task, model, sorted(p.window.unique()))]
    return average_seeds(with_targets(p, task, EV, ex), TASKS[task][0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=C.N_BOOTSTRAP)
    a = ap.parse_args()
    ex = examples()
    best = json.loads((C.RESULTS / "tuning" / "best_deep_model_by_validation.json").read_text())
    rows = []
    for task in MAIN_TASKS + ["phase"]:
        kind = TASKS[task][0]; k = n_classes(task); main = MAIN_METRIC[kind]
        lin = load(task, "linear", ex)
        if lin is None:
            continue
        for m in DEEP:
            d = load(task, m, ex)
            if d is None:
                continue
            b = lin.set_index(["row", "fold"]).loc[d.set_index(["row", "fold"]).index].reset_index()
            _, dci = bootstrap(d, kind, k, other=b, n=a.bootstrap)
            lo, hi, p, obs = dci[main]
            rows.append({"task": task, "model": m, "is_best_deep": best.get(task) == m, "metric": main, "minus_linear": obs,
                         "ci": f"[{lo:.3f}, {hi:.3f}]", "p": p})
        print(f"{task} done", flush=True)
    res = pd.DataFrame(rows)
    fam = res.task.isin(MAIN_TASKS)
    res.loc[fam, "p_holm_all"] = holm(res.loc[fam, "p"].to_numpy())
    prim = fam & res.is_best_deep
    res.loc[prim, "p_holm_best"] = holm(res.loc[prim, "p"].to_numpy())
    res.to_csv(C.RESULTS / "tables" / f"{EV}_deep_vs_linear.csv", index=False)
    f, b = res[fam], res[prim]
    print(f"all deep models: deep > linear in {(f.minus_linear > 0).sum()} of {len(f)}; Holm p < 0.05 in "
          f"{(f.p_holm_all < 0.05).sum()}; nominal p < 0.05 in {(f.p < 0.05).sum()} "
          f"(deep worse: {((f.p < 0.05) & (f.minus_linear < 0)).sum()})")
    print(f"best deep model per task: deep > linear in {(b.minus_linear > 0).sum()} of {len(b)}; "
          f"Holm p < 0.05 in {(b.p_holm_best < 0.05).sum()}")


if __name__ == "__main__":
    main()
