"""Pick each task's best deep model on validation (step 5a, before the ablations and loss curves).

    python -m models.choose_best_deep [--models cnn gru cnn_md gru_md] [--write]     (from the repository root)

For each task and deep model: the window with the best mean inner-validation score (as in evaluation.evaluate), and
that window's mean validation score over the outer folds (validation_score = minus the inner validation loss, saved
by models.train_deep). The model with the highest score wins. Test days are never used. All four models share the
loss (masked MSE on the standardized target, or weighted cross-entropy), so the scores are comparable.
Prints the table; with --write, saves results/tuning/best_deep_model_by_validation.json (used by
models.train_ablations --model best and models.loss_curves). Only models with all 5 folds at that window count.
"""
import argparse
import json

import numpy as np

from common import config as C
from common.tasks import MAIN_TASKS
from evaluation.evaluate import chosen_window


def score(task, model):
    d = C.RESULTS / "tuning" / "temporal" / task
    w = chosen_window("temporal", task, model, C.WINDOWS)
    v = [json.loads(f.read_text())["validation_score"] for f in sorted(d.glob(f"{model}_w{w}_fold*.json"))]
    return (w, float(np.mean(v))) if len(v) == 5 else (w, np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=["cnn", "gru", "cnn_md", "gru_md"])
    ap.add_argument("--tasks", nargs="*", default=MAIN_TASKS)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    best = {}
    for t in a.tasks:
        s = {m: score(t, m) for m in a.models}
        ok = {m: v for m, v in s.items() if not np.isnan(v[1])}
        if ok:
            best[t] = max(ok, key=lambda m: ok[m][1])
        print(f"{t:17s} " + "  ".join(f"{m}: {v[1]:.4f} ({v[0]}d)" for m, v in s.items()) + f"  -> {best.get(t)}")
    if a.write:
        f = C.RESULTS / "tuning" / "best_deep_model_by_validation.json"
        f.write_text(json.dumps(best, indent=1))
        print("wrote", f)


if __name__ == "__main__":
    main()
