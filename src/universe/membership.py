"""Point-in-time Nifty 50 membership and same-industry candidate pairs.

Membership is rebuilt from the Dec-2025 constituent list by reversing/applying the dated
replacement events in data/universe/nifty50_changes.csv. Nifty 50 eligibility requires the stock
to be in the NSE F&O segment, so membership implies F&O eligibility at that date.

Industry groups (data/universe/symbols.csv) are a FIXED classification made before looking at any
price data; pairs are only formed within a group (groups starting with SINGLE_ have one member).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from itertools import combinations
from pathlib import Path

import pandas as pd

BASE_DATE = date(2025, 12, 8)
BASE_MEMBERS = (
    "ADANIENT ADANIPORTS APOLLOHOSP ASIANPAINT AXISBANK BAJAJ-AUTO BAJFINANCE BAJAJFINSV BEL "
    "BHARTIARTL CIPLA COALINDIA DRREDDY EICHERMOT ETERNAL GRASIM HCLTECH HDFCBANK HDFCLIFE HINDALCO "
    "HINDUNILVR ICICIBANK INDIGO INFY ITC JIOFIN JSWSTEEL KOTAKBANK LT M&M MARUTI MAXHEALTH "
    "NESTLEIND NTPC ONGC POWERGRID RELIANCE SBILIFE SHRIRAMFIN SBIN SUNPHARMA TCS TATACONSUM TMPV "
    "TATASTEEL TECHM TITAN TRENT ULTRACEMCO WIPRO").split()


@dataclass(frozen=True)
class Universe:
    symbols: pd.DataFrame           # symbol, name, yahoo, group
    changes: pd.DataFrame           # effective_date (date), out_symbol, in_symbol

    def members_on(self, d: date) -> set[str]:
        m = set(BASE_MEMBERS)
        ch = self.changes
        if d >= BASE_DATE:
            for r in ch[(ch.effective_date > BASE_DATE) & (ch.effective_date <= d)].sort_values("effective_date").itertuples():
                m.remove(r.out_symbol); m.add(r.in_symbol)
        else:
            for r in ch[(ch.effective_date > d) & (ch.effective_date <= BASE_DATE)].sort_values("effective_date", ascending=False).itertuples():
                m.remove(r.in_symbol); m.add(r.out_symbol)
        return m

    def group_of(self, symbol: str) -> str:
        return self.symbols.set_index("symbol").loc[symbol, "group"]

    def yahoo(self, symbol: str) -> str:
        return self.symbols.set_index("symbol").loc[symbol, "yahoo"]

    def candidate_pairs_on(self, d: date) -> list[tuple[str, str]]:
        """All same-group pairs among members on date d, symbols sorted alphabetically."""
        by_group: dict[str, list[str]] = {}
        for s in sorted(self.members_on(d)):
            by_group.setdefault(self.group_of(s), []).append(s)
        return [p for g, v in sorted(by_group.items()) if len(v) > 1 for p in combinations(v, 2)]

    def all_symbols_between(self, start: date, end: date) -> set[str]:
        """Every symbol that is a member at any change date inside [start, end] (for data download)."""
        pts = [start, end] + [d for d in self.changes.effective_date if start <= d <= end]
        out: set[str] = set()
        for p in pts:
            out |= self.members_on(p)
        return out


def relevant_symbols(universe: "Universe", folds) -> set[str]:
    """Symbols that can ever enter a candidate pair: members (same-group partner present) on any fold's
    TRAINING END date, which is when pairs are selected. Everything else cannot affect results."""
    out: set[str] = set()
    for f in folds:
        for a, b in universe.candidate_pairs_on(f.train_end.date()):
            out.add(a); out.add(b)
    return out


def load_universe(root: str | Path = "data/universe") -> Universe:
    root = Path(root)
    sym = pd.read_csv(root / "symbols.csv")
    ch = pd.read_csv(root / "nifty50_changes.csv")
    ch["effective_date"] = pd.to_datetime(ch["effective_date"]).dt.date
    return Universe(sym, ch[["effective_date", "out_symbol", "in_symbol"]])
