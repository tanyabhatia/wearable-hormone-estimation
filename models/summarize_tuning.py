"""Which settings the nested tuning chose (temporal split), as tables for the repo.

    python -m models.summarize_tuning     (from the repository root)

Reads results/tuning/temporal/<task>/<model>_w<window>_fold<k>.json (written by models.train_deep; hyperparameters
only, no participant data) for the main models (no ablations or __gap / __l1 variants). Writes:
  results/tables/tuning_chosen_settings.csv   one row per task, model, window and fold: the chosen setting,
                                              modality dropout p, refit epochs and validation score
  results/tables/tuning_settings_counts.csv   how often each value of each setting was chosen, per model
The grid is in common/config.py (CNN_GRID, GRU_GRID, MODALITY_DROPOUT_GRID).
"""
import json
import re

import pandas as pd

from common import config as C

MODELS = ["cnn", "gru", "cnn_md", "gru_md"]
NAME = re.compile(r"^(cnn|gru|cnn_md|gru_md)_w(\d+)_fold(\d+)\.json$")


def main():
    rows = []
    for f in sorted((C.RESULTS / "tuning" / "temporal").glob("*/*.json")):
        m = NAME.match(f.name)
        if not m:
            continue                                   # ablations and variants are named differently
        model, w, fold = m.group(1), int(m.group(2)), int(m.group(3))
        d = json.loads(f.read_text())
        rows.append({"task": f.parent.name, "model": model, "window": w, "fold": fold, **d["settings"],
                     "modality_dropout": d.get("modality_dropout", 0.0), "epochs": d.get("epochs"),
                     "validation_score": d.get("validation_score")})
    t = pd.DataFrame(rows).sort_values(["task", "model", "window", "fold"])
    out = C.RESULTS / "tables"
    t.to_csv(out / "tuning_chosen_settings.csv", index=False)
    counts = []
    for model, g in t.groupby("model"):
        for s in ["channels", "hidden", "dropout", "weight_decay", "modality_dropout"]:
            if s in g and g[s].notna().any():
                for v, n in g[s].value_counts().sort_index().items():
                    counts.append({"model": model, "setting": s, "value": v, "times_chosen": n, "share": n / g[s].notna().sum()})
    c = pd.DataFrame(counts)
    c.to_csv(out / "tuning_settings_counts.csv", index=False)
    print(f"{len(t)} tuned fits; wrote tuning_chosen_settings.csv and tuning_settings_counts.csv")
    print(c.to_string(index=False))


if __name__ == "__main__":
    main()
