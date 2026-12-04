"""Engineered window features for the gradient-boosting model.

    F, names = window_features(x, channels)       x: [examples, days, 60] from data/windows_<w>d.npz

For each of the 29 daily inputs (values are already z-scored per person on earlier days only, diary items scaled
to 0-1): the last day's value, observed-day means over the last 3, 7 and all days, the 3-day and 7-day means minus
the whole-window mean (a recent shift, e.g. the temperature rise after ovulation), and the 7-day slope.
Unobserved days are left out of every summary (NaN if no day is observed; LightGBM handles NaN). Plus days since
the last period (NaN if unknown).
"""
import numpy as np

from common import config as C


def _wmean(v, o):
    c = o.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, (v * o).sum(1) / np.maximum(c, 1), np.nan)


def _wslope(v, o):
    t = np.arange(v.shape[1], dtype=float)[None, :, None]
    c = o.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        tm = (t * o).sum(1) / np.maximum(c, 1)
        vm = (v * o).sum(1) / np.maximum(c, 1)
        cov = (o * (t - tm[:, None]) * (v - vm[:, None])).sum(1)
        var = (o * (t - tm[:, None]) ** 2).sum(1)
        return np.where((c >= 3) & (var > 0), cov / np.where(var > 0, var, 1), np.nan)


def window_features(x, channels):
    channels = list(channels)
    feats = [c for c in channels if not c.startswith("observed_") and c != "days_since_period"]
    vi = [channels.index(f) for f in feats]
    oi = [channels.index(f"observed_{f}") for f in feats]
    v, o = x[:, :, vi].astype(float), x[:, :, oi].astype(float)
    last = np.where(o[:, -1] > 0, v[:, -1], np.nan)
    m3, m7, mall = _wmean(v[:, -3:], o[:, -3:]), _wmean(v[:, -7:], o[:, -7:]), _wmean(v, o)
    slope7 = _wslope(v[:, -7:], o[:, -7:])
    blocks = {"last": last, "mean3": m3, "mean7": m7, "mean_all": mall,
              "shift3": m3 - mall, "shift7": m7 - mall, "slope7": slope7}
    F = np.column_stack(list(blocks.values()))
    names = [f"{f}__{b}" for b in blocks for f in feats]
    d = x[:, -1, channels.index("days_since_period")].astype(float)
    dobs = x[:, -1, channels.index("observed_days_since_period")] > 0
    F = np.column_stack([F, np.where(dobs, d * C.CYCLE_DAY_CAP, np.nan)])
    return F.astype(np.float32), names + ["days_since_period"]
