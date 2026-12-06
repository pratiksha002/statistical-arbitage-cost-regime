"""Portfolio aggregation, performance metrics and block-bootstrap confidence intervals.

Portfolio return on a day = sum of pair net P&L / capital deployed in that fold (sum over selected pairs of
leg_notional*(1+beta)). Days with no pairs deployed count as 0. Bootstrap uses MOVING BLOCKS of days
(default 10) so autocorrelation in daily returns is respected; paired comparisons resample the same days
for both series."""
from __future__ import annotations

import numpy as np
import pandas as pd


def perf_metrics(r: pd.Series | np.ndarray) -> dict:
    x = np.asarray(r, dtype=float)
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    eq = np.cumsum(x)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    k = max(1, int(np.ceil(0.05 * len(x))))
    return dict(total_return_pct=float(x.sum() * 100), sharpe=float(x.mean() / sd * np.sqrt(252)) if sd > 0 else float("nan"),
                max_drawdown_pct=float((eq - peak).min() * 100) if len(x) else 0.0,
                cvar95_daily_pct=float(np.sort(x)[:k].mean() * 100) if len(x) else 0.0)


def _block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    block = max(1, min(block, n))
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]


def block_bootstrap_ci(x, stat, block: int = 10, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05):
    x = np.asarray(x, dtype=float); rng = np.random.default_rng(seed)
    vals = np.array([stat(x[_block_indices(len(x), block, rng)]) for _ in range(n_boot)])
    vals = vals[~np.isnan(vals)]
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_block_bootstrap_ci(a, b, stat, block: int = 10, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05):
    """CI of stat(a) - stat(b) resampling the same days for both series."""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float); rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = _block_indices(len(a), block, rng)
        d.append(stat(a[i]) - stat(b[i]))
    d = np.array(d); d = d[~np.isnan(d)]
    return float(stat(a) - stat(b)), float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2))


def portfolio_returns(daily: pd.DataFrame, pair_results: pd.DataFrame, fold_info: pd.DataFrame,
                      index: pd.DatetimeIndex) -> dict:
    """{(variant, scenario): Series of daily portfolio returns over all test days}."""
    fi = fold_info.copy()
    for c in ("test_start", "test_end"):
        fi[c] = pd.to_datetime(fi[c])
    fold_of_day = pd.Series(np.nan, index=index)
    for r in fi.itertuples():
        fold_of_day[(index >= r.test_start) & (index <= r.test_end)] = r.fold
    test_days = fold_of_day.dropna().index
    cap = (pair_results[(pair_results.variant == "ungated") & (pair_results.scenario == "actual")]
           .groupby("fold")["capital"].sum())
    day_cap = fold_of_day.loc[test_days].map(cap).fillna(0.0)
    out = {}
    for (v, s), g in daily.groupby(["variant", "scenario"]):
        pnl = g.groupby("date")["net_pnl"].sum().reindex(test_days, fill_value=0.0)
        out[(v, s)] = (pnl / day_cap.replace(0.0, np.nan)).fillna(0.0)
    return out


def summarize_walk_forward(returns: dict, pair_results: pd.DataFrame, block: int = 10, n_boot: int = 1000,
                           seed: int = 42) -> pd.DataFrame:
    g = (pair_results.groupby(["variant", "scenario"])
         .agg(pair_folds=("pair", "size"), trades=("n_trades", "sum"), gross_pnl=("gross_pnl", "sum"),
              total_costs=("total_costs", "sum"), net_pnl=("net_pnl", "sum")).reset_index())
    g["retained_share"] = np.where(g.gross_pnl > 0, g.net_pnl / g.gross_pnl, np.nan)
    rows = []
    for r in g.itertuples():
        d = r._asdict()
        ret = returns.get((r.variant, r.scenario))
        if ret is not None and len(ret):
            d.update(perf_metrics(ret))
            for name, fn in (("total_return_pct", lambda x: x.sum() * 100), ("sharpe", lambda x: perf_metrics(x)["sharpe"]),
                             ("max_drawdown_pct", lambda x: perf_metrics(x)["max_drawdown_pct"])):
                lo, hi = block_bootstrap_ci(ret.to_numpy(), fn, block, n_boot, seed)
                d[f"{name}_lo"], d[f"{name}_hi"] = lo, hi
        rows.append(d)
    return pd.DataFrame(rows).drop(columns=["Index"], errors="ignore")


def gate_comparisons(returns: dict, scenario: str = "actual", block: int = 10, n_boot: int = 1000,
                     seed: int = 42) -> pd.DataFrame:
    """Paired differences (a minus b): H3 compares gates to ungated, H4 compares the two gates."""
    pairs = [("ks_psi", "ungated", "H3"), ("coint_adf", "ungated", "H3"), ("ks_psi", "coint_adf", "H4")]
    metrics = {"max_drawdown_pct": lambda x: perf_metrics(x)["max_drawdown_pct"],
               "cvar95_daily_pct": lambda x: perf_metrics(x)["cvar95_daily_pct"],
               "total_return_pct": lambda x: x.sum() * 100}
    rows = []
    for a, b, h in pairs:
        if (a, scenario) not in returns or (b, scenario) not in returns:
            continue
        ra, rb = returns[(a, scenario)].to_numpy(), returns[(b, scenario)].to_numpy()
        for m, fn in metrics.items():
            diff, lo, hi = paired_block_bootstrap_ci(ra, rb, fn, block, n_boot, seed)
            rows.append(dict(hypothesis=h, a=a, b=b, scenario=scenario, metric=m, diff_a_minus_b=diff, ci_lo=lo, ci_hi=hi,
                             ci_excludes_zero=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(rows)
