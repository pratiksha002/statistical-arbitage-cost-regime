"""Price-series validation for the research pipeline.

Flags (does not silently fix) problems that would corrupt a backtest:
  non-monotonic/duplicate index, non-positive prices, long gaps, stale (repeated) closes, and
  large one-day moves that may be unadjusted corporate actions (splits, mergers, demergers).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def validate_prices(s: pd.Series, name: str = "", max_gap_days: int = 6, stale_run: int = 5,
                    jump_log_ret: float = 0.25) -> dict:
    issues = []
    s = s.copy()
    if not s.index.is_monotonic_increasing:
        issues.append("index not sorted")
    if s.index.has_duplicates:
        issues.append("duplicate dates")
    s = s[~s.index.duplicated(keep="first")].sort_index()
    n_missing_vals = int(s.isna().sum())
    s = s.dropna()
    if (s <= 0).any():
        issues.append(f"{int((s <= 0).sum())} non-positive prices")
    gaps = s.index.to_series().diff().dt.days.dropna()
    long_gaps = gaps[gaps > max_gap_days]
    if len(long_gaps):
        issues.append(f"{len(long_gaps)} gaps > {max_gap_days} calendar days (max {int(long_gaps.max())})")
    same = (s.diff() == 0).astype(int)
    run = same.groupby((same != same.shift()).cumsum()).cumsum()
    if len(run) and run.max() >= stale_run:
        issues.append(f"stale price run of {int(run.max())} identical closes")
    lr = np.log(s[s > 0]).diff().dropna()
    jumps = lr[lr.abs() > jump_log_ret]
    jump_dates = [d.date() for d in jumps.index]
    if len(jumps):
        issues.append(f"{len(jumps)} one-day moves > {jump_log_ret:.0%} (check corporate actions): "
                      + ", ".join(f"{d.date()} ({v:+.0%})" for d, v in jumps.head(5).items()))
    return dict(symbol=name, n=len(s), start=s.index.min(), end=s.index.max(),
                n_missing_values=n_missing_vals, issues=issues, ok=len(issues) == 0,
                jump_dates=jump_dates)
