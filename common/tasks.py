"""Task definitions: what each model predicts, and how fold-dependent targets are made.

Every task is built from columns of data/examples.csv. Relative targets and bin cutoffs depend on the training days
of the fold, so they are made here, inside each fold, from training rows only.

    y, info = make_target(task, ex, train_mask)

y is a float array (NaN = no target for that example). For classification, y holds class numbers 0..k-1.
"""
import numpy as np

from . import config as C

# name: (kind, source column, how it is made)
TASKS = {
    # absolute regression (log scale)
    "lh_level":         ("regression", "log_lh", "absolute"),
    "e3g_level":        ("regression", "log_e3g", "absolute"),
    "lh_trend7":        ("regression", "trend7_lh", "absolute"),
    "e3g_trend7":       ("regression", "trend7_e3g", "absolute"),
    # relative regression: (value - person's training median) / person's training IQR
    "lh_level_rel":     ("regression", "log_lh", "relative"),
    "e3g_level_rel":    ("regression", "log_e3g", "relative"),
    "lh_trend7_rel":    ("regression", "trend7_lh", "relative"),
    "e3g_trend7_rel":   ("regression", "trend7_e3g", "relative"),
    # absolute classification
    "lh_surge":         ("classification", "lh_surge_15", "fixed"),     # LH >= 15 mIU/mL
    "lh_surge_11":      ("classification", "lh_surge_11", "fixed"),     # sensitivity check
    "lh_surge_25":      ("classification", "lh_surge_25", "fixed"),     # sensitivity check
    "e3g_tertile":      ("classification", "log_e3g", "pooled_tertile"),
    # severity grades: low (< training median), moderate, high (>= training 90th percentile), pooled over people.
    # Same cutoffs as Zhiyong's temporal experiment. Added after the first results (see EXTRA_TASKS).
    "lh_severity":      ("classification", "log_lh", "pooled_severity"),
    "e3g_severity":     ("classification", "log_e3g", "pooled_severity"),
    # relative classification: the person's own tertiles
    "lh_tertile_rel":   ("classification", "log_lh", "person_tertile"),
    "e3g_tertile_rel":  ("classification", "log_e3g", "person_tertile"),
    # positive control (not a research result): Mira's 4 phases
    "phase":            ("classification", "phase", "phase"),
}
MAIN_TASKS = ["lh_level", "e3g_level", "lh_trend7", "e3g_trend7", "lh_level_rel", "e3g_level_rel",
              "lh_trend7_rel", "e3g_trend7_rel", "lh_surge", "e3g_tertile", "lh_tertile_rel", "e3g_tertile_rel"]
# Added after the first results were seen: reported, but kept out of the Holm-Bonferroni family (descriptive).
EXTRA_TASKS = ["lh_severity", "e3g_severity"]
# hormone classification tasks used by the CNN+ / GRU+ and TabPFN classification scripts (classification/)
CLASSIFICATION_TASKS = ["lh_surge", "e3g_tertile", "lh_tertile_rel", "e3g_tertile_rel", "lh_severity", "e3g_severity"]
PHASES = ["Menstrual", "Follicular", "Fertility", "Luteal"]


def is_relative(task):
    return TASKS[task][2] in ("relative", "person_tertile")


def n_classes(task):
    kind, _, how = TASKS[task]
    if kind == "regression":
        return 0
    return {"fixed": 2, "pooled_tertile": C.N_BINS, "pooled_severity": 3, "person_tertile": C.N_BINS, "phase": 4}[how]


def person_scale(ex, col, train_mask):
    """Each person's median and IQR of `col` on training rows; IQR of 0 -> pooled training IQR."""
    tr = ex[train_mask & ex[col].notna()]
    med = tr.groupby("id")[col].median()
    iqr = tr.groupby("id")[col].quantile(0.75) - tr.groupby("id")[col].quantile(0.25)
    pooled = tr[col].quantile(0.75) - tr[col].quantile(0.25)
    iqr = iqr.where(iqr > 0, pooled)
    return med, iqr


def make_target(task, ex, train_mask):
    kind, col, how = TASKS[task]
    train_mask = np.asarray(train_mask, bool)
    info = {}
    if how == "absolute":
        y = ex[col].to_numpy(float)
    elif how == "relative":
        med, iqr = person_scale(ex, col, train_mask)
        y = ((ex[col] - ex.id.map(med)) / ex.id.map(iqr)).to_numpy(float)
        info = {"median": med, "iqr": iqr}
    elif how == "fixed":
        y = ex[col].to_numpy(float)
    elif how == "pooled_tertile":
        v = ex[col].to_numpy(float)
        cuts = np.nanquantile(v[train_mask], [1 / 3, 2 / 3])
        y = np.where(np.isnan(v), np.nan, np.digitize(v, cuts).astype(float))
        info = {"cuts": cuts}
    elif how == "pooled_severity":
        v = ex[col].to_numpy(float)
        cuts = np.nanquantile(v[train_mask], C.SEVERITY_QUANTILES)
        y = np.where(np.isnan(v), np.nan, np.digitize(v, cuts).astype(float))
        info = {"cuts": cuts}
    elif how == "person_tertile":
        v = ex[col]
        tr = ex[train_mask & v.notna()]
        q1 = ex.id.map(tr.groupby("id")[col].quantile(1 / 3))
        q2 = ex.id.map(tr.groupby("id")[col].quantile(2 / 3))
        y = np.where(v.isna() | q1.isna(), np.nan, (v > q1).astype(float) + (v > q2).astype(float))
        info = {"q1": q1, "q2": q2}
    elif how == "phase":
        y = ex[col].map({p: i for i, p in enumerate(PHASES)}).to_numpy(float)
    return y, info


def bin_regression(task, pred, ex, train_mask):
    """Cut regression predictions at the classification bins of the matching task, so both framings are scored
    on the same classes. Returns (classification task, predicted classes) or None."""
    match = {"lh_level": ("lh_surge", None), "e3g_level": ("e3g_tertile", None),
             "lh_level_rel": ("lh_tertile_rel", "log_lh"), "e3g_level_rel": ("e3g_tertile_rel", "log_e3g")}
    if task not in match:
        return None
    ctask, col = match[task]
    if ctask == "lh_surge":
        return ctask, (np.expm1(pred) >= C.LH_SURGE).astype(float)
    if ctask == "e3g_tertile":
        _, info = make_target(ctask, ex, train_mask)
        return ctask, np.digitize(pred, info["cuts"]).astype(float)
    # relative: back to the log scale, then the person's own tertiles
    med, iqr = person_scale(ex, col, train_mask)
    logv = pred * ex.id.map(iqr).to_numpy() + ex.id.map(med).to_numpy()
    _, info = make_target(ctask, ex, train_mask)
    return ctask, (logv > info["q1"].to_numpy()).astype(float) + (logv > info["q2"].to_numpy()).astype(float)
