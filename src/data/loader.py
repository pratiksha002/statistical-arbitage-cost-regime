"""Price loading for the exploratory real-pair tab (yfinance with CSV cache / upload fallback)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def fetch_pair(ticker_a: str, ticker_b: str, start: str, end: str,
               cache_dir: str = "data/raw") -> pd.DataFrame:
    """Adjusted daily closes for two NSE tickers (e.g. 'TCS.NS'), inner-joined, no look-ahead fill."""
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    f = Path(cache_dir) / f"{ticker_a}_{ticker_b}_{start}_{end}.csv"
    if f.exists():
        return pd.read_csv(f, index_col=0, parse_dates=True)
    import yfinance as yf  # imported lazily so the rest of the project works without it
    raw = yf.download([ticker_a, ticker_b], start=start, end=end, auto_adjust=True, progress=False)
    close = raw["Close"][[ticker_a, ticker_b]].dropna()
    close.columns = ["A", "B"]
    close.index = pd.to_datetime(close.index).tz_localize(None)
    if len(close) < 300:
        raise ValueError(f"Only {len(close)} rows downloaded; check tickers/dates/network.")
    close.to_csv(f)
    return close


def load_uploaded_csv(file) -> pd.DataFrame:
    """CSV with columns: date, A, B (daily closes)."""
    df = pd.read_csv(file, index_col=0, parse_dates=True)
    df = df[["A", "B"]].dropna().sort_index()
    return df


def yf_download_close(ticker: str, start: str, end: str) -> pd.Series:
    """Adjusted daily close for one ticker (lazy yfinance import)."""
    import yfinance as yf
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or len(raw) == 0:
        return pd.Series(dtype=float)
    close = raw["Close"]
    close = close.iloc[:, 0] if hasattr(close, "columns") else close
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.astype(float)


def yf_download_raw_and_adjusted(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Columns raw, adj: unadjusted close and vendor-adjusted close (for the adjustment audit)."""
    import yfinance as yf
    r = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
    if r is None or len(r) == 0:
        return pd.DataFrame(columns=["raw", "adj"])
    def col(name):
        c = r[name]
        return c.iloc[:, 0] if hasattr(c, "columns") else c
    out = pd.DataFrame({"raw": col("Close"), "adj": col("Adj Close")}).astype(float)
    out.index = pd.to_datetime(out.index).tz_localize(None)
    return out
