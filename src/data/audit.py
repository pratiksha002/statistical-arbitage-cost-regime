"""Adjustment audit: compare raw and vendor-adjusted closes to find where the vendor applied
corporate-action adjustments, and where raw prices jump without any adjustment.

factor_t = adj_t / raw_t.  A day-over-day change in log(factor) marks an adjustment applied on that date
(dividends are small; splits, bonuses and demergers are large). A misdated adjustment (e.g. a bonus
adjusted on the wrong day) shows up as a factor change on one date and a raw jump on another."""
from __future__ import annotations

import numpy as np
import pandas as pd


def adjustment_audit(raw: pd.Series, adj: pd.Series, factor_thr: float = 0.03, raw_jump_thr: float = 0.25) -> dict:
    d = pd.concat([raw.rename("raw"), adj.rename("adj")], axis=1).dropna()
    lf = np.log(d["adj"] / d["raw"]).diff().dropna()
    lr = np.log(d["raw"]).diff().dropna()
    adj_events = lf[lf.abs() > factor_thr]
    raw_jumps = lr[lr.abs() > raw_jump_thr]
    adj_dates = {x.date() for x in adj_events.index}
    unmatched_raw = [x.date() for x in raw_jumps.index if x.date() not in adj_dates]      # raw jump, no adjustment that day
    unmatched_adj = [x.date() for x in adj_events.index if x not in raw_jumps.index]      # adjustment, no raw jump that day
    return dict(adjustment_dates=[x.date() for x in adj_events.index], raw_jump_dates=[x.date() for x in raw_jumps.index],
                raw_jump_without_adjustment=unmatched_raw, adjustment_without_raw_jump=unmatched_adj)
