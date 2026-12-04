"""Metrics, participant-bootstrap confidence intervals and paired comparisons.

Regression:
  within_person_spearman  Spearman correlation between predicted and measured values within each participant and
                          fold (>= 5 test days), averaged over a participant's folds, then over participants
  mae                     on the target's own scale (log for absolute tasks), per participant then averaged
  mae_original            absolute level tasks only: MAE in mIU/mL or ng/mL, per participant then averaged
Classification (pooled over test days; uncertainty from resampling participants):
  balanced_accuracy, macro_f1, auc (binary tasks, from predicted probabilities)
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from . import config as C

MIN_DAYS_SPEARMAN = 5


def group_spearman(d, groups=None):
    """Spearman per (participant, fold) group with >= MIN_DAYS_SPEARMAN days and some variation in both the target
    and the prediction (a constant prediction has no correlation). groups: optional set of keys to keep, so two
    models can be compared on the same groups."""
    keys = ["id", "fold"] if "fold" in d else ["id"]
    rho = pd.Series({k: spearmanr(g.y, g.pred)[0] for k, g in d.groupby(keys)
                     if len(g) >= MIN_DAYS_SPEARMAN and g.y.nunique() > 1 and g.pred.nunique() > 1}, dtype=float)
    if groups is not None:
        rho = rho[[k in groups for k in rho.index]]
    return rho, len(keys) == 2


def regression_metrics(d, original=False, groups=None):
    """d: DataFrame with id, y, pred (rows with a target only)."""
    out = {}
    # within each participant AND fold: predictions from different folds come from different models, so pooling
    # folds would mix fold-to-fold shifts into the correlation. Per participant, average over their folds first.
    rho, two = group_spearman(d, groups)
    keys = ["id", "fold"] if two else ["id"]
    if len(rho):
        per_person = rho.groupby(level=0).mean() if len(keys) == 2 else rho
        out["within_person_spearman"] = float(per_person.mean())
    else:
        out["within_person_spearman"] = np.nan
    out["mae"] = float(d.assign(e=(d.y - d.pred).abs()).groupby("id").e.mean().mean())
    if original:
        e = (np.expm1(d.y) - np.expm1(d.pred)).abs()
        out["mae_original"] = float(d.assign(e=e).groupby("id").e.mean().mean())
    return out


def classification_metrics(d, n_classes):
    out = {"balanced_accuracy": balanced_accuracy_score(d.y, d.pred),
           "macro_f1": f1_score(d.y, d.pred, average="macro")}
    if n_classes == 2 and "prob_1" in d and d.y.nunique() == 2:
        out["auc"] = roc_auc_score(d.y, d.prob_1)
    return out


def metrics(d, kind, n_classes=0, original=False):
    return regression_metrics(d, original) if kind == "regression" else classification_metrics(d, n_classes)


def _per_participant(d, kind, n_classes, original, groups=None):
    """Per-participant pieces from which every metric can be rebuilt for any resample of participants."""
    if kind == "regression":
        rho, two = group_spearman(d, groups)
        if not len(rho):
            rho = pd.Series(dtype=float)              # no scorable groups (e.g. vs a constant predictor)
        elif two:
            rho = rho.groupby(level=0).mean()
        out = pd.DataFrame({"within_person_spearman": rho,
                            "mae": d.assign(e=(d.y - d.pred).abs()).groupby("id").e.mean()})
        if original:
            out["mae_original"] = d.assign(e=(np.expm1(d.y) - np.expm1(d.pred)).abs()).groupby("id").e.mean()
        return out
    k = max(n_classes, 2)
    conf = {i: np.bincount((g.y.astype(int) * k + g.pred.astype(int)).to_numpy(), minlength=k * k).reshape(k, k)
            for i, g in d.groupby("id")}
    return conf


def _from_confusion(c):
    with np.errstate(invalid="ignore", divide="ignore"):
        support = c.sum(1); pred_n = c.sum(0); tp = np.diag(c)
        recall = tp / support
        precision = np.where(pred_n > 0, tp / np.maximum(pred_n, 1), 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
        present = support > 0
        return {"balanced_accuracy": float(np.nanmean(recall[present])), "macro_f1": float(np.mean(f1[present]))}


def bootstrap(d, kind, n_classes=0, original=False, other=None, n=C.N_BOOTSTRAP, seed=0):
    """95% percentile CI by resampling participants (participant-level pieces are computed once, so each draw is
    fast). With `other` (a second prediction table on the same rows), also the paired difference d - other and a
    two-sided bootstrap p-value. Classification CIs cover balanced accuracy and macro-F1 (AUC: point estimate).
    Paired regression comparisons use only the (participant, fold) groups where both models have a Spearman, so
    both sides of the difference cover the same days. Returns ci {metric: (lo, hi)} and, with `other`,
    dci {metric: (lo, hi, p, observed difference)}."""
    rng = np.random.default_rng(seed)
    groups = None
    if other is not None and kind == "regression":
        groups = set(group_spearman(d)[0].index) & set(group_spearman(other)[0].index)
    a = _per_participant(d, kind, n_classes, original, groups)
    b = _per_participant(other, kind, n_classes, original, groups) if other is not None else None
    ids = np.array(sorted(a.index if kind == "regression" else a.keys()))
    draws, diffs = [], []
    for _ in range(n):
        pick = rng.choice(ids, len(ids))
        if kind == "regression":
            m = a.loc[pick].mean().to_dict()
            mo = b.loc[pick].mean().to_dict() if b is not None else None
        else:
            m = _from_confusion(sum(a[i] for i in pick))
            mo = _from_confusion(sum(b[i] for i in pick)) if b is not None else None
        draws.append(m)
        if mo is not None:
            diffs.append({k: m[k] - mo[k] for k in m})
    ci = {k: np.nanpercentile([x[k] for x in draws], [2.5, 97.5]) for k in draws[0]}
    dci = None
    if diffs:
        dci = {}
        if kind == "regression":
            obs = {k: a[k].mean() - b[k].mean() for k in a.columns}
        else:
            ca, cb = _from_confusion(sum(a.values())), _from_confusion(sum(b.values()))
            obs = {k: ca[k] - cb[k] for k in ca}
        for k in diffs[0]:
            v = np.array([x[k] for x in diffs]); v = v[~np.isnan(v)]
            lo, hi = np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)
            # two-sided p-value from the bootstrap standard error (normal approximation) around the observed
            # difference. Unlike counting draws beyond 0, it has no floor at 1/n, so Holm adjustments stay valid.
            se = v.std(ddof=1) if len(v) > 1 else np.nan
            pval = float(2 * norm.sf(abs(obs[k] / se))) if se and se > 0 and not np.isnan(obs[k]) else np.nan
            dci[k] = (lo, hi, pval, obs[k])
    return ci, dci


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj
