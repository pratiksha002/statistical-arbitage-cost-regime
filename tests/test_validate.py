import numpy as np
import pandas as pd

from src.data.validate import validate_prices


def _clean(n=500):
    idx = pd.bdate_range("2021-01-01", periods=n)
    rng = np.random.default_rng(0)
    return pd.Series(100 * np.exp(np.cumsum(0.01 * rng.standard_normal(n))), index=idx)


def test_clean_series_passes():
    r = validate_prices(_clean(), "X")
    assert r["ok"] and r["issues"] == []


def test_flags_jump_gap_stale_and_bad_prices():
    s = _clean()
    s.iloc[200:] *= 0.5                                     # unadjusted 2:1 split
    assert any("one-day moves" in i for i in validate_prices(s)["issues"])
    g = _clean().drop(_clean().index[100:115])             # ~3 week gap
    assert any("gaps" in i for i in validate_prices(g)["issues"])
    st = _clean(); st.iloc[50:58] = st.iloc[50]            # stale run
    assert any("stale" in i for i in validate_prices(st)["issues"])
    neg = _clean(); neg.iloc[10] = -1.0
    assert any("non-positive" in i for i in validate_prices(neg)["issues"])
    dup = pd.concat([_clean(), _clean().iloc[:3]])
    assert any("duplicate" in i for i in validate_prices(dup)["issues"])
