import numpy as np
import pandas as pd

from src.data.panel import build_panel
from src.universe import load_universe

U = load_universe("data/universe")


def _fake(ticker, start, end):
    if ticker == "HDFC.NS":
        raise RuntimeError("404 not found")
    if ticker == "INDUSTOWER.NS":
        return pd.Series(dtype=float)
    idx = pd.bdate_range(start, end)
    rng = np.random.default_rng(abs(hash(ticker)) % 2 ** 32)
    s = pd.Series(100 * np.exp(np.cumsum(0.01 * rng.standard_normal(len(idx)))), index=idx)
    if ticker == "VEDL.NS":
        s.iloc[700:] *= 0.4                              # unadjusted demerger-style drop
    return s


def test_panel_records_failures_flags_and_keeps_good_series():
    panel, rep = build_panel(U, "2020-07-01", "2026-11-30", _fake)
    st = rep.set_index("symbol")["status"]
    assert st["HDFC"] == "download_failed" and st["INFRATEL"] == "no_data"
    assert st["VEDL"] == "flagged" and rep.set_index("symbol").loc["VEDL", "jump_dates"] != ""
    assert st["TCS"] == "ok" and "TCS" in panel.columns
    assert "HDFC" not in panel.columns and "INFRATEL" not in panel.columns
    assert len(rep) == len(U.all_symbols_between(pd.Timestamp("2020-07-01").date(), pd.Timestamp("2026-11-30").date()))
