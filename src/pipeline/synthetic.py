"""Synthetic stand-in panel built on REAL universe symbols, so the whole pipeline can be exercised
without touching real market data. Five cointegrated pairs (one of which breaks in 2025), plus
random-walk partners that should NOT be selected."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.strategy.simulate import simulate_pair
from src.universe import Universe

PAIRS = [("HDFCBANK", "ICICIBANK", 11, None), ("INFY", "TCS", 12, None), ("M&M", "MARUTI", 13, None),
         ("CIPLA", "SUNPHARMA", 14, None), ("NTPC", "POWERGRID", 15, 1200)]
NOISE = ["KOTAKBANK", "AXISBANK", "HCLTECH", "TECHM"]


def make_synthetic_panel(start: str = "2020-07-01", end: str = "2026-11-30", seed: int = 0) -> pd.DataFrame:
    idx = pd.bdate_range(start, end)
    cols = {}
    for a, b, s, brk in PAIRS:
        kw = dict(break_at=brk, break_phi=1.0, break_jump=0.03) if brk else {}
        d = simulate_pair(n=len(idx), seed=seed + s, phi=0.88, sigma_s=0.01, start=start, **kw)
        cols[a], cols[b] = d["A"].to_numpy(), d["B"].to_numpy()
    rng = np.random.default_rng(seed + 99)
    for n in NOISE:
        cols[n] = 100 * np.exp(np.cumsum(0.012 * rng.standard_normal(len(idx))))
    return pd.DataFrame(cols, index=idx)


def make_clean_report(universe: Universe) -> pd.DataFrame:
    return pd.DataFrame({"symbol": universe.symbols.symbol, "status": "ok", "jump_dates": ""})
