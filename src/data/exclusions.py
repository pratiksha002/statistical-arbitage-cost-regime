"""Fold-level data exclusions. Rule (docs/DESIGN.md section 2-3): a symbol is excluded from a fold if
  * it has no data, OR
  * a flagged one-day jump inside [train_start, test_end] is not reviewed in data/universe/data_events.csv, OR
  * a reviewed event inside that window is not 'keep' (corporate-action discontinuity, vendor error, pending).
Exclusions are listed with reasons, never patched. The rule looks at data-quality events only, not returns."""
from __future__ import annotations

from datetime import date

import pandas as pd


def _dates(s) -> list[date]:
    if s is None or (isinstance(s, float) and pd.isna(s)) or s == "":
        return []
    return [date.fromisoformat(x) for x in str(s).split(";") if x]


def fold_exclusions(report: pd.DataFrame, events: pd.DataFrame, fold) -> pd.DataFrame:
    ev = events.copy()
    ev["date"] = pd.to_datetime(ev["date"]).dt.date
    lo, hi = fold.train_start.date(), fold.test_end.date()
    rows = []
    for r in report.itertuples():
        if r.status in ("no_data", "download_failed"):
            rows.append((r.symbol, f"no data ({r.status})")); continue
        sym_ev = ev[ev.symbol == r.symbol]
        covered = set(sym_ev.date)
        for d in _dates(r.jump_dates):
            if lo <= d <= hi and d not in covered:
                rows.append((r.symbol, f"unreviewed jump {d}"))
        for e in sym_ev.itertuples():
            if lo <= e.date <= hi and e.action != "keep":
                rows.append((r.symbol, f"{e.kind} on {e.date} (action={e.action})"))
    return pd.DataFrame(rows, columns=["symbol", "reason"])


def usable_symbols(report: pd.DataFrame, events: pd.DataFrame, fold) -> tuple[set[str], pd.DataFrame]:
    ex = fold_exclusions(report, events, fold)
    return set(report.symbol) - set(ex.symbol), ex
