"""Ablations (step 5b): the same deep model (architecture, window) trained and tested with some inputs removed.
Settings are re-tuned on the inner splits for each ablation, as for the full model, so each version gets its own
best settings.

    python -m models.train_ablations --model gru --ablation wearables_only [--tasks ...] [--windows 14]

Ablations. Removed channels (values and their observed flags) are set to 0 in training and
test:
  no_calendar      without days since last period: how much the calendar input adds
  no_symptoms      without the 12 symptom items and flow (days since period kept): does the result rely on the diary?
  wearables_only   Fitbit and glucose only: do passive sensors carry signal beyond the calendar baseline?
  no_fitbit, no_glucose   each other modality's contribution
The window defaults to the one the full model chose on validation (results/tuning/), or pass --windows.
Writes results/predictions/<evaluation>/<task>/<model>__<ablation>.csv; evaluation.evaluate picks these up.
"""
import argparse
import json

import numpy as np
import pandas as pd

from common import config as C
from common.data import evaluations_for, examples, folds, save_predictions, windows
from common.tasks import MAIN_TASKS, TASKS, n_classes
from models.sequence_models import fit, modality_groups, predict
from models.train_deep import prepare, tune

ABLATIONS = {
    "no_calendar":    lambda c: c.removeprefix("observed_") == "days_since_period",
    "no_symptoms":    lambda c: c.removeprefix("observed_").startswith("diary_"),
    "wearables_only": lambda c: c.removeprefix("observed_").startswith("diary_") or c.removeprefix("observed_") == "days_since_period",
    "no_glucose":     lambda c: c.removeprefix("observed_").startswith("glucose"),
    "fitbit_only":    lambda c: c.removeprefix("observed_").startswith(("glucose", "diary_")) or c.removeprefix("observed_") == "days_since_period",
    "no_fitbit":      lambda c: not (c.removeprefix("observed_").startswith(("glucose", "diary_")) or c.removeprefix("observed_") == "days_since_period"),
}


def chosen_window(evaluation, task, model):
    d = C.RESULTS / "tuning" / evaluation / task
    score = {}
    for w in C.WINDOWS:
        v = [json.loads(f.read_text()).get("validation_score", np.nan) for f in d.glob(f"{model}_w{w}_fold*.json")]
        if v:
            score[w] = np.nanmean(v)
    return max(score, key=score.get) if score else 7


def run(task, evaluation, w, ex, model_name, ablation):
    arch = model_name.split("_")[0]; use_md = model_name.endswith("_md")
    kind = TASKS[task][0]; k = n_classes(task) or 1
    x, channels = windows(w)
    drop = [i for i, c in enumerate(channels) if ABLATIONS[ablation](c)]
    x = x.copy(); x[:, :, drop] = 0
    groups = modality_groups(channels)
    grid = C.CNN_GRID if arch == "cnn" else C.GRU_GRID
    rows = []
    for fold, train, test, inner in folds(evaluation):
        settings, p, epoch, _ = tune(task, ex, x, inner, arch, groups, grid,
                                     C.MODALITY_DROPOUT_GRID if use_md else None, C.SEEDS[0])
        y, a, (mu, sd), cw = prepare(task, ex, train)
        for seed in C.SEEDS:
            m, _, _ = fit(x[a], (y[a] - mu) / sd, arch, kind, k, settings, groups, seed, epoch, md_p=p, class_weights=cw)
            pred, prob = predict(m, x[test], kind)
            d = pd.DataFrame({"row": np.flatnonzero(test), "fold": fold, "seed": seed,
                              "pred": pred * sd + mu if kind == "regression" else pred})
            if prob is not None:
                for c in range(prob.shape[1]):
                    d[f"prob_{c}"] = prob[:, c]
            rows.append(d)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="best", choices=["best", "cnn", "gru", "cnn_md", "gru_md"],
                    help="best: each task's best deep model by mean validation score "
                         "(results/tuning/best_deep_model_by_validation.json)")
    ap.add_argument("--ablation", required=True, choices=list(ABLATIONS))
    ap.add_argument("--tasks", nargs="*", default=MAIN_TASKS)
    ap.add_argument("--windows", nargs="*", type=int, default=None)
    ap.add_argument("--evaluations", nargs="*", default=["temporal"])
    a = ap.parse_args()
    ex = examples()
    best = json.loads((C.RESULTS / "tuning" / "best_deep_model_by_validation.json").read_text()) if a.model == "best" else {}
    for task in a.tasks:
        model = best.get(task, "gru") if a.model == "best" else a.model
        for ev in [e for e in evaluations_for(task) if e in a.evaluations]:
            w = a.windows[0] if a.windows else chosen_window(ev, task, model)
            save_predictions(ev, task, f"{model}__{a.ablation}", run(task, ev, w, ex, model, a.ablation))
            print(f"ablation {a.ablation}: {model} {task} {ev} ({w}d) done", flush=True)


if __name__ == "__main__":
    main()
