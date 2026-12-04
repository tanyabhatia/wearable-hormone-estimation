"""Person-context features for the classification models.

    ctx, log_prior, names = context_features(task, ex, fit_mask, y, encoding="past")

From labelled rows in fit_mask (the training rows of a fold, or of an inner split):
  p_person   the person's class frequencies
  p_day      the class frequencies on that cycle day (days since period, capped at 38); unknown day -> overall
  p_comb     p_day * p_person / p_overall, normalized: the personalized-calendar probabilities
             (the same formula and shrinkage as baselines/run_baselines.py, m = 10)
  med_lh, med_e3g   the person's median log LH and log E3G
Rows outside fit_mask (validation, test) use all fit rows: on test rows p_comb equals the personalized-calendar
baseline exactly.

Rows inside fit_mask must not see their own label. Two encodings:
  "past" (default, used for all reported models): fit rows are cut into 10-day blocks of study days; a row in block
         b gets features from fit rows in earlier blocks only (none -> overall frequencies / medians). This is the
         situation of a test row (features from earlier days), and no row's features depend on its own label.
  "loo"  (the encoding first planned, kept only to reproduce that run): the row's own label is removed from the
         counts. It LEAKS: within a person, the class whose frequency drops is the row's label, so a model can read
         the label off the features (100% balanced accuracy on training rows).
log_prior = log(p_comb), used as the offset of gru_plus.
"""
import numpy as np
import pandas as pd

from common import config as C
from common.tasks import is_relative, n_classes

M_EST = 10
BLOCK_DAYS = C.TEST_BLOCK


def _onehot(y, lab, k):
    oh = np.zeros((len(y), k))
    oh[lab, y[lab].astype(int)] = 1.0
    return oh


def _from(ex, k, src_lab, src_fit, y, prior, rows, overall_meds):
    """Features for `rows` computed from labelled source rows src_lab (frequencies) and fit rows src_fit (medians)."""
    ids = ex.id.to_numpy()
    oh = _onehot(y, src_lab, k)
    cday = np.minimum(ex.days_since_period.to_numpy(float), C.CYCLE_DAY_CAP)

    def shrunk(keys, valid):
        df = pd.DataFrame(oh[src_lab & valid], columns=range(k))
        df["key"] = keys[src_lab & valid]
        sums = df.groupby("key").sum()
        cnt = np.nan_to_num(sums.reindex(keys[rows]).to_numpy())
        p = (cnt + M_EST * prior) / (cnt.sum(1, keepdims=True) + M_EST)
        p[~valid[rows]] = prior
        return p

    p_person = shrunk(ids, np.ones(len(ex), bool))
    known = np.isfinite(cday)
    p_day = shrunk(np.where(known, cday, -1), known)
    comb = p_day * p_person / prior
    comb = comb / comb.sum(1, keepdims=True)
    meds = []
    for col, overall in zip(["log_lh", "log_e3g"], overall_meds):
        v = ex[col].to_numpy(float)
        ok = src_fit & np.isfinite(v)
        med = pd.Series(v[ok]).groupby(ids[ok]).median()
        meds.append(pd.Series(ids[rows]).map(med).fillna(overall).to_numpy())
    return np.column_stack([p_person, p_day, np.log(comb), *meds])


def context_features(task, ex, fit_mask, y, encoding="past"):
    k = n_classes(task)
    n = len(ex)
    fit_mask = np.asarray(fit_mask, bool)
    lab = fit_mask & np.isfinite(y)
    prior = np.maximum(_onehot(y, lab, k)[lab].sum(0) / max(lab.sum(), 1), 1e-3)
    prior = prior / prior.sum()
    overall_meds = [np.nanmedian(ex[c].to_numpy(float)[fit_mask]) for c in ["log_lh", "log_e3g"]]
    ctx = np.zeros((n, 3 * k + 2))
    outside = ~fit_mask
    ctx[outside] = _from(ex, k, lab, fit_mask, y, prior, outside, overall_meds)
    if encoding == "past":
        block = (ex.day_in_study.to_numpy() - 1) // BLOCK_DAYS
        for b in np.unique(block[fit_mask]):
            rows = fit_mask & (block == b)
            earlier = block < b
            ctx[rows] = _from(ex, k, lab & earlier, fit_mask & earlier, y, prior, rows, overall_meds)
    elif encoding == "loo":
        for i in np.flatnonzero(fit_mask):                # slow but only kept for reproduction
            src = lab.copy(); src[i] = False
            ctx[i] = _from(ex, k, src, fit_mask, y, prior, np.arange(n) == i, overall_meds)[0]
    else:
        raise ValueError(encoding)
    if is_relative(task):
        # person-relative targets (own tertiles) are, by construction, 1/3 per class within each person's training
        # days: the person's frequencies and medians carry no information at test time, and past-only versions
        # are anti-informative on training rows (classes missing so far must come later). Keep only the cycle day.
        ctx[:, :k] = prior
        comb = ctx[:, k:2 * k] / ctx[:, k:2 * k].sum(1, keepdims=True)
        ctx[:, 2 * k:3 * k] = np.log(comb)
        ctx[:, 3 * k:] = overall_meds
    ctx = ctx.astype(np.float32)
    names = ([f"p_person_{c}" for c in range(k)] + [f"p_day_{c}" for c in range(k)]
             + [f"log_p_comb_{c}" for c in range(k)] + ["person_median_log_lh", "person_median_log_e3g"])
    return ctx, ctx[:, 2 * k:3 * k].copy(), names
