"""Expanding-window walk-forward folds on calendar boundaries.

Fold k trains on [train_start, test_start_k - 1 day] and tests on [test_start_k, test_end_k].
Training windows expand; test windows are contiguous, non-overlapping blocks of `test_months`.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Fold:
    k: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_folds(index: pd.DatetimeIndex, first_test_start: str = "2022-07-01", test_months: int = 6,
               min_test_days: int = 40) -> list[Fold]:
    index = pd.DatetimeIndex(index).sort_values()
    train_start, last = index[0], index[-1]
    folds, start, k = [], pd.Timestamp(first_test_start), 0
    while start <= last:
        end = min(start + pd.DateOffset(months=test_months) - pd.Timedelta(days=1), last)
        n_test = int(((index >= start) & (index <= end)).sum())
        if n_test >= min_test_days:
            folds.append(Fold(k, train_start, start - pd.Timedelta(days=1), start, end))
            k += 1
        start = start + pd.DateOffset(months=test_months)
    return folds


def slice_for_fold(prices: pd.DataFrame, fold: Fold) -> tuple[pd.DataFrame, int]:
    """Prices up to the end of the test window, and the number of training rows."""
    sub = prices[(prices.index >= fold.train_start) & (prices.index <= fold.test_end)]
    n_train = int((sub.index <= fold.train_end).sum())
    return sub, n_train
