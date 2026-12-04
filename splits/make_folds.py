"""Splits (step 2): write the fold assignments, so every later step and every collaborator uses the same folds.

    python -m splits.make_folds     (from the repository root)

Writes data/folds_temporal.csv (one row per example and outer fold: role = train / test, plus the two inner
splits' roles) and data/folds_loso.csv (one row per example and fold: train / validation / test), and prints a
summary (test days per participant). Folds are defined in src/folds.py.
"""
import numpy as np
import pandas as pd

from common import config as C
from common.folds import inner_temporal_splits, loso_folds, temporal_folds

ex = pd.read_csv(C.DATA / "examples.csv")
rows = []
for k, tr_days, te_days in temporal_folds():
    role = np.where(ex.day_in_study.isin(te_days), "test", np.where(ex.day_in_study.isin(tr_days), "train", "unused"))
    d = pd.DataFrame({"row": ex.index, "fold": k, "role": role})
    for m, (itr, iva) in enumerate(inner_temporal_splits(tr_days)):
        d[f"inner{m}"] = np.where(ex.day_in_study.isin(iva), "validation", np.where(ex.day_in_study.isin(itr), "train", "unused"))
    rows.append(d)
ft = pd.concat(rows); ft.to_csv(C.DATA / "folds_temporal.csv", index=False)
rows = []
for k, tr, va, te in loso_folds(ex.id):
    role = np.select([ex.id == te, ex.id.isin(va), ex.id.isin(tr)], ["test", "validation", "train"], "unused")
    rows.append(pd.DataFrame({"row": ex.index, "fold": k, "role": role}))
fl = pd.concat(rows); fl.to_csv(C.DATA / "folds_loso.csv", index=False)

test = ft[ft.role == "test"].merge(ex[["id"]], left_on="row", right_index=True)
per = test.groupby("id").size().reindex(sorted(ex.id.unique()), fill_value=0)
for k, tr, te in [(k, tr, te) for k, tr, te in temporal_folds()]:
    print(f"temporal fold {k}: train days {tr.min()}-{tr.max()}, test days {te.min()}-{te.max()}, "
          f"test examples {(ft[(ft.fold == k)].role == 'test').sum()}")
print(f"temporal test examples per participant: median {per.median():.0f}, min {per.min()}, max {per.max()}; "
      f"participants never tested: {int((per == 0).sum())}")
print(f"LOSO: {fl.fold.nunique()} folds")
