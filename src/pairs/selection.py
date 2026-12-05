"""Training-window-only pair selection with multiple-testing control.

For each candidate (same-industry) pair, using ONLY training data:
  1. log-price OLS  ln A = alpha + beta ln B   (A, B in alphabetical order)
  2. Engle-Granger cointegration p-value, conservative = max over both orderings
  3. half-life of mean reversion from an AR(1) fit to the residual
Then Benjamini-Hochberg FDR across ALL candidates tested in the fold, a half-life window and
beta > 0; survivors are ranked by p-value and capped at `max_pairs`.

The cointegration test uses statsmodels.coint when available. Otherwise a coarse numpy fallback
(ADF with 1 lag vs MacKinnon critical values) is used ONLY so tests can run; results then carry
approx=True and must not be reported.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SelectionConfig:
    min_obs: int = 400
    fdr_q: float = 0.10
    hl_min: float = 2.0
    hl_max: float = 15.0
    max_pairs: int = 10


def benjamini_hochberg(p: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """Returns (reject mask, BH-adjusted p-values)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    adj_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m); adj[order] = np.minimum(adj_sorted, 1.0)
    return adj <= q, adj


def half_life(spread: np.ndarray) -> float:
    """Half-life from  d s_t = a + b s_{t-1} + e  (phi = 1 + b). inf if not mean-reverting."""
    s = np.asarray(spread, dtype=float)
    ds, lag = np.diff(s), s[:-1]
    b = np.polyfit(lag, ds, 1)[0]
    phi = 1.0 + b
    return float(-np.log(2) / np.log(phi)) if 0.0 < phi < 1.0 else float("inf")


def _adf_tstat(x: np.ndarray, lags: int = 1) -> float:
    dx = np.diff(x)
    y = dx[lags:]
    cols = [x[lags:-1]] + [dx[lags - i - 1: len(dx) - i - 1] for i in range(lags)]
    X = np.column_stack(cols + [np.ones_like(y)])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    s2 = resid @ resid / (len(y) - X.shape[1])
    cov = s2 * np.linalg.inv(X.T @ X)
    return float(beta[0] / np.sqrt(cov[0, 0]))


def _fallback_eg_pvalue(y: np.ndarray, x: np.ndarray) -> float:
    b, a = np.polyfit(x, y, 1)
    t = _adf_tstat(y - b * x - a)
    if t <= -3.90:
        return 0.005
    if t <= -3.04:
        return float(np.interp(t, [-3.90, -3.34, -3.04], [0.01, 0.05, 0.10]))
    return float(min(0.5, 0.10 + 0.40 * min(1.0, (t + 3.04) / 1.5)))


def eg_pvalue(y: np.ndarray, x: np.ndarray) -> tuple[float, bool]:
    """(p-value, approx_flag). Uses statsmodels when importable."""
    try:
        from statsmodels.tsa.stattools import coint
        return float(coint(y, x)[1]), False
    except ImportError:
        return _fallback_eg_pvalue(y, x), True


def select_pairs(train_prices: pd.DataFrame, candidates: list[tuple[str, str]],
                 cfg: SelectionConfig = SelectionConfig(),
                 coint_fn: Optional[Callable[[np.ndarray, np.ndarray], tuple[float, bool]]] = None) -> pd.DataFrame:
    """train_prices: columns = symbols, TRAINING rows only. Returns one row per candidate."""
    coint_fn = coint_fn or eg_pvalue
    rows = []
    for a, b in candidates:
        r = dict(a=a, b=b, n_obs=0, beta=np.nan, alpha=np.nan, p_value=np.nan, half_life=np.nan,
                 approx=False, reason="")
        if a not in train_prices or b not in train_prices:
            r["reason"] = "missing data"; rows.append(r); continue
        d = train_prices[[a, b]].dropna()
        r["n_obs"] = len(d)
        if len(d) < cfg.min_obs:
            r["reason"] = f"only {len(d)} overlapping obs"; rows.append(r); continue
        ya, xb = np.log(d[a].to_numpy()), np.log(d[b].to_numpy())
        beta, alpha = np.polyfit(xb, ya, 1)
        p1, ap1 = coint_fn(ya, xb)
        p2, ap2 = coint_fn(xb, ya)
        r.update(beta=float(beta), alpha=float(alpha), p_value=max(p1, p2), approx=ap1 or ap2,
                 half_life=half_life(ya - beta * xb - alpha))
        rows.append(r)
    df = pd.DataFrame(rows)
    df["fdr_pass"], df["p_adj_bh"] = False, np.nan
    tested = df["p_value"].notna()
    if tested.any():
        rej, adj = benjamini_hochberg(df.loc[tested, "p_value"].to_numpy(), cfg.fdr_q)
        df.loc[tested, "fdr_pass"], df.loc[tested, "p_adj_bh"] = rej, adj
    df["selected"] = (df["fdr_pass"] & (df["beta"] > 0) & df["half_life"].between(cfg.hl_min, cfg.hl_max))
    df.loc[df["fdr_pass"] & ~df["selected"] & (df["reason"] == ""), "reason"] = "failed beta/half-life filter"
    df.loc[tested & ~df["fdr_pass"] & (df["reason"] == ""), "reason"] = "not cointegrated (FDR)"
    sel = df[df["selected"]].sort_values("p_value")
    drop = sel.index[cfg.max_pairs:]
    df.loc[drop, "selected"] = False
    df.loc[drop, "reason"] = "over max_pairs cap"
    return df
