"""Evaluation folds: time-series cross-validation on study day, and leave-one-subject-out.
"""
import numpy as np
from sklearn.model_selection import TimeSeriesSplit

from . import config as C

STUDY_DAYS = np.arange(1, 91)          # 2022: every participant starts on day 1 or 2, most end on day 90


def temporal_folds():
    """TimeSeriesSplit(n_splits=5, test_size=10) on study days 1-90. Yields (fold, train_days, test_days)."""
    tss = TimeSeriesSplit(n_splits=C.N_OUTER_FOLDS, test_size=C.TEST_BLOCK)
    for k, (tr, te) in enumerate(tss.split(STUDY_DAYS)):
        yield k, STUDY_DAYS[tr], STUDY_DAYS[te]


def inner_temporal_splits(train_days):
    """nested tuning: TimeSeriesSplit(n_splits=2, test_size=10) on the outer fold's training days."""
    tss = TimeSeriesSplit(n_splits=C.N_INNER_SPLITS, test_size=C.TEST_BLOCK)
    for tr, va in tss.split(train_days):
        yield train_days[tr], train_days[va]


def loso_folds(ids, seed=0):
    """one fold per participant: test = that participant; validation = 8 other participants (seeded);
    training = the remaining 33. Yields (fold, train_ids, val_ids, test_id)."""
    ids = np.array(sorted(set(ids)))
    rng = np.random.default_rng(seed)
    for k, test_id in enumerate(ids):
        others = ids[ids != test_id]
        val = rng.choice(others, C.LOSO_N_VALIDATION, replace=False)
        yield k, np.setdiff1d(others, val), val, test_id
