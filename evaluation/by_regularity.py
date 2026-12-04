"""Results split by cycle regularity. Descriptive only.

    python -m evaluation.by_regularity [--bootstrap 2000]     (from the repository root)

A participant is "irregular" if any complete 2022 cycle (onset to onset) lies outside FIGO's 24-38 days, and
"unknown" if they have no complete cycle in 2022. For each task and model (window chosen on validation, seeds
averaged, as in evaluation.evaluate), it reports the main metric in each group with a participant-bootstrap 95% CI,
the model minus the calendar baseline in each group, irregular minus regular (participants resampled within
each group), and whether the model's gain over the calendar differs between the groups
(gain_irregular_minus_regular). Only 1-3 cycles per person and 13 vs 18 people, so read this as descriptive.
Tasks: the 12 main tasks, the severity grades, and phase (the positive control).
Writes results/tables/temporal_by_regularity.csv.
"""
import argparse

import numpy as np
import pandas as pd

from common import config as C
from common.data import examples
from common.metrics import _from_confusion, _per_participant, group_spearman
from common.tasks import EXTRA_TASKS, MAIN_TASKS, TASKS, n_classes
from evaluation.evaluate import MAIN_METRIC, average_seeds, chosen_window, with_targets

GROUPS = {"regular": False, "irregular": True}


def group_value(parts, ids, kind, main):
    if kind == "regression":
        return parts.reindex(ids)[main].mean()
    return _from_confusion(sum(parts[i] for i in ids))[main]


def draws(parts, ids, kind, main, rng, n):
    ids = np.asarray(ids)
    return np.array([group_value(parts, rng.choice(ids, len(ids)), kind, main) for _ in range(n)])


def load(task, model, ex):
    f = C.RESULTS / "predictions" / "temporal" / task / f"{model}.csv"
    kind = TASKS[task][0]
    p = with_targets(pd.read_csv(f), task, "temporal", ex)
    if "null" in p:
        p = p[p.null == 0]
    if "window" in p:
        p = p[p.window == chosen_window("temporal", task, model, sorted(p.window.unique()))]
    return average_seeds(p, kind)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=C.N_BOOTSTRAP)
    a = ap.parse_args()
    ex = examples()
    status = ex.groupby("id").irregular.first()
    rows = []
    for task in MAIN_TASKS + EXTRA_TASKS + ["phase"]:          # phase: positive control (added 2026-11-30)
        pdir = C.RESULTS / "predictions" / "temporal" / task
        if not (pdir / "calendar.csv").exists():
            continue
        kind = TASKS[task][0]; k = n_classes(task); main = MAIN_METRIC[kind]
        cal = load(task, "calendar", ex)
        models = [f.stem for f in sorted(pdir.glob("*.csv")) if "__" not in f.stem and f.stem not in ("ceiling",)]
        for model in models:
            p = load(task, model, ex)
            c = cal.set_index(["row", "fold"]).loc[p.set_index(["row", "fold"]).index].reset_index()
            pp, pc = _per_participant(p, kind, k, False), _per_participant(c, kind, k, False)
            if kind == "regression":   # model vs calendar on the (participant, fold) groups both have
                common = set(group_spearman(p)[0].index) & set(group_spearman(c)[0].index)
                ppc, pcc = _per_participant(p, kind, k, False, common), _per_participant(c, kind, k, False, common)
            else:
                ppc, pcc = pp, pc
            have = set(pp.index if kind == "regression" else pp.keys())
            out = {"task": task, "model": model}
            boot, gain = {}, {}
            for g, flag in GROUPS.items():
                ids = sorted(i for i in have if status.get(i) == flag)
                seed = 0 if g == "regular" else 1          # independent resamples across the two groups
                rng = np.random.default_rng(seed)
                dm = draws(pp, ids, kind, main, rng, a.bootstrap)
                rng = np.random.default_rng(seed)       # same resamples within a group: paired model - calendar
                dmc = draws(ppc, ids, kind, main, rng, a.bootstrap)
                rng = np.random.default_rng(seed)
                dc = draws(pcc, ids, kind, main, rng, a.bootstrap)
                boot[g] = dm
                gain[g] = dmc - dc
                out[f"{g}_participants"] = len(ids)
                out[f"{g}_{main}"] = group_value(pp, ids, kind, main)
                out[f"{g}_ci"] = "[{:.3f}, {:.3f}]".format(*np.nanpercentile(dm, [2.5, 97.5]))
                out[f"{g}_minus_calendar"] = group_value(ppc, ids, kind, main) - group_value(pcc, ids, kind, main)
                out[f"{g}_minus_calendar_ci"] = "[{:.3f}, {:.3f}]".format(*np.nanpercentile(dmc - dc, [2.5, 97.5]))
            out["irregular_minus_regular"] = out[f"irregular_{main}"] - out[f"regular_{main}"]
            out["irregular_minus_regular_ci"] = "[{:.3f}, {:.3f}]".format(
                *np.nanpercentile(boot["irregular"] - boot["regular"], [2.5, 97.5]))
            # is the model's gain over the calendar larger in irregular cycles? (independent resamples per group)
            out["gain_irregular_minus_regular"] = out["irregular_minus_calendar"] - out["regular_minus_calendar"]
            out["gain_irregular_minus_regular_ci"] = "[{:.3f}, {:.3f}]".format(
                *np.nanpercentile(gain["irregular"] - gain["regular"], [2.5, 97.5]))
            out["metric"] = main
            rows.append(out)
        print(f"{task} done", flush=True)
    out = C.RESULTS / "tables" / "temporal_by_regularity.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
