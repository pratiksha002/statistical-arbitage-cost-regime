"""Build the research price panel for every symbol that is ever a Nifty 50 member in the window,
and write a data-quality report. Download errors, missing series and validation flags are
RECORDED, never silently dropped or patched (see docs/DESIGN.md section 2-3)."""
from __future__ import annotations

from datetime import date
from typing import Callable

import pandas as pd

from src.data.validate import validate_prices
from src.universe import Universe


def build_panel(universe: Universe, start: str, end: str,
                download_fn: Callable[[str, str, str], pd.Series]) -> tuple[pd.DataFrame, pd.DataFrame]:
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    cols, rows = {}, []
    for sym in sorted(universe.all_symbols_between(d0, d1)):
        yahoo = universe.yahoo(sym)
        row = dict(symbol=sym, yahoo=yahoo, status="", n=0, first=None, last=None, issues="", jump_dates="")
        try:
            s = download_fn(yahoo, start, end)
        except Exception as ex:                       # network, missing ticker, library error
            row.update(status="download_failed", issues=str(ex)[:200]); rows.append(row); continue
        if s is None or len(s) == 0:
            row.update(status="no_data"); rows.append(row); continue
        rep = validate_prices(s, sym)
        row.update(n=rep["n"], first=rep["start"].date(), last=rep["end"].date(),
                   issues=" | ".join(rep["issues"]), jump_dates=";".join(str(d) for d in rep["jump_dates"]),
                   status="ok" if rep["ok"] else "flagged")
        cols[sym] = s[~s.index.duplicated(keep="first")].sort_index()
        rows.append(row)
    panel = pd.DataFrame(cols).sort_index()
    return panel, pd.DataFrame(rows)
