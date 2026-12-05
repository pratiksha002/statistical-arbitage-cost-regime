"""Break-even edge vs cost, per cost regime (simplified analytical model).

A trade enters at |z| = z_in and exits at |z| = z_out. If the spread fully reverts as assumed,
the gross gain in log-spread units is (z_in - z_out) * sigma_s, i.e. in basis points of the leg-A
notional: gross_bps = (z_in - z_out) * sigma_s * 1e4. Costs are for both legs (A: 1x, B: beta x).
This is an upper bound on edge: real spreads revert partially, stop out, or time out.
"""
from __future__ import annotations

import pandas as pd

from src.costs import Schedule, order_cost
from src.strategy.backtest import REGIME_DATES

CRORE = 1e7


def edge_vs_cost(sigma_s: float, z_in: float, z_out: float, beta: float, slippage_bps: float,
                 schedule: Schedule) -> pd.DataFrame:
    gross_bps = (z_in - z_out) * sigma_s * 1e4
    rows = []
    for name, d in REGIME_DATES.items():
        cost = 0.0
        for v in (CRORE, beta * CRORE):
            cost += (order_cost(v, "buy", d, schedule, slippage_bps).total
                     + order_cost(v, "sell", d, schedule, slippage_bps).total)
        cost_bps = cost / CRORE * 1e4
        rows.append(dict(regime=name, gross_edge_bps=gross_bps, cost_bps=cost_bps,
                         net_edge_bps=gross_bps - cost_bps, cost_share_pct=cost_bps / gross_bps * 100 if gross_bps else float("inf"),
                         breakeven_sigma_s_bps=cost_bps / (z_in - z_out)))
    return pd.DataFrame(rows)
