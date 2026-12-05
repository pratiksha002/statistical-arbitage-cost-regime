"""Daily pairs-trading backtester with causal signals and dated cost replay.

Timing (no look-ahead): the signal at day d uses prices up to and including d. Orders
execute at the close of day d + delay (delay=1 default). Hedge ratio and intercept come
from the TRAINING window only (static OLS on log prices).

Position: long spread = long A (notional N) + short B (notional beta*N); short spread is the
reverse. Entry when |z| > z_in (and gate open), exit when |z| < z_out, stop when |z| > z_stop,
or after max_hold days (single-stock futures expire monthly, so positions are closed/rolled
before expiry rather than held through it).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from src.costs import Schedule, order_cost


@dataclass(frozen=True)
class StratParams:
    z_in: float = 2.0
    z_out: float = 0.25
    z_stop: float = 4.0
    z_window: int = 60
    max_hold: int = 20
    delay: int = 1
    leg_notional: float = 1e7       # Rs per leg A; leg B = beta * this
    slippage_bps: float = 0.0       # per side, per leg


def calibrate_static(ln_a: np.ndarray, ln_b: np.ndarray, n_train: int) -> tuple[float, float]:
    """OLS ln A = alpha + beta ln B on the training window only. Returns (alpha, beta)."""
    beta, alpha = np.polyfit(ln_b[:n_train], ln_a[:n_train], 1)
    return float(alpha), float(beta)


def spread_and_z(ln_a: np.ndarray, ln_b: np.ndarray, alpha: float, beta: float,
                 z_window: int) -> tuple[np.ndarray, np.ndarray]:
    s = ln_a - beta * ln_b - alpha
    ser = pd.Series(s)
    mu = ser.rolling(z_window).mean().to_numpy()
    sd = ser.rolling(z_window).std().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sd > 0, (s - mu) / sd, np.nan)
    return s, z


def generate_trades(prices: pd.DataFrame, z: np.ndarray, beta: float, n_train: int,
                    p: StratParams, gate: Optional[np.ndarray] = None):
    """Returns (trades DataFrame without costs, gross_daily P&L array in Rs)."""
    pa, pb = prices["A"].to_numpy(), prices["B"].to_numpy()
    n = len(prices)
    gross_daily = np.zeros(n)
    trades, pending = [], {}
    pos = 0
    ent = None

    def do_enter(t, side, z_at):
        nonlocal pos, ent
        qa = p.leg_notional / pa[t]
        qb = beta * p.leg_notional / pb[t]
        pos, ent = side, dict(idx=t, side=side, qa=qa, qb=qb, z=z_at)

    def do_exit(t, reason):
        nonlocal pos, ent
        e = ent
        gross = e["side"] * (e["qa"] * (pa[t] - pa[e["idx"]]) - e["qb"] * (pb[t] - pb[e["idx"]]))
        for tau in range(e["idx"] + 1, t + 1):
            gross_daily[tau] += e["side"] * (e["qa"] * (pa[tau] - pa[tau - 1])
                                             - e["qb"] * (pb[tau] - pb[tau - 1]))
        trades.append(dict(entry_idx=e["idx"], exit_idx=t, side=e["side"], qa=e["qa"], qb=e["qb"],
                           pa_in=pa[e["idx"]], pb_in=pb[e["idx"]], pa_out=pa[t], pb_out=pb[t],
                           z_entry=e["z"], reason=reason, hold=t - e["idx"], gross=gross))
        pos, ent = 0, None

    def schedule(t_dec, action, payload=None):
        t_exec = t_dec + p.delay
        if p.delay == 0:
            execute(t_exec, action, payload)
        elif t_exec < n:
            pending[t_exec] = (action, payload)

    def execute(t, action, payload):
        if action == "enter" and pos == 0:
            do_enter(t, *payload)
        elif action == "exit" and pos != 0:
            do_exit(t, payload)

    for t in range(n_train, n):
        if t in pending:
            a, pl = pending.pop(t)
            execute(t, a, pl)
        zt = z[t]
        if np.isnan(zt) or beta <= 0:
            continue
        if pos == 0 and not any(a == "enter" for a, _ in pending.values()):
            if abs(zt) > p.z_in and abs(zt) < p.z_stop and not (gate is not None and gate[t]):
                side = -1 if zt > 0 else 1        # z high => short spread
                schedule(t, "enter", (side, zt))
        elif pos != 0 and not any(a == "exit" for a, _ in pending.values()):
            held = t - ent["idx"]
            if abs(zt) < p.z_out:
                schedule(t, "exit", "z_exit")
            elif abs(zt) > p.z_stop:
                schedule(t, "exit", "stop")
            elif held >= p.max_hold:
                schedule(t, "exit", "max_hold")
    if pos != 0:
        do_exit(n - 1, "eod")
    return pd.DataFrame(trades), gross_daily


_REGIME_DATES = {"R1": date(2021, 1, 4), "R2": date(2024, 1, 3),
                 "R3": date(2025, 6, 2), "R4": date(2026, 6, 1)}
REGIME_DATES = dict(_REGIME_DATES)


def price_trades(trades: pd.DataFrame, index: pd.DatetimeIndex, schedule_: Schedule,
                 cost_date: Optional[date] = None, slippage_bps: float = 0.0) -> pd.DataFrame:
    """Attach costs. cost_date=None: each order pays the regime of its own execution date.
    cost_date=d: replay all orders under the regime in force on d."""
    if trades.empty:
        return trades.assign(cost_open=[], cost_close=[], slip=[], net=[])
    rows = []
    for tr in trades.itertuples():
        d_in = cost_date or index[tr.entry_idx].date()
        d_out = cost_date or index[tr.exit_idx].date()
        # leg A: long spread => buy A then sell A; short spread => sell A then buy A. Leg B opposite.
        a_open, a_close = ("buy", "sell") if tr.side == 1 else ("sell", "buy")
        b_open, b_close = ("sell", "buy") if tr.side == 1 else ("buy", "sell")
        va_in, vb_in = tr.qa * tr.pa_in, tr.qb * tr.pb_in
        va_out, vb_out = tr.qa * tr.pa_out, tr.qb * tr.pb_out
        o = (order_cost(va_in, a_open, d_in, schedule_, slippage_bps)
             + order_cost(vb_in, b_open, d_in, schedule_, slippage_bps))
        c = (order_cost(va_out, a_close, d_out, schedule_, slippage_bps)
             + order_cost(vb_out, b_close, d_out, schedule_, slippage_bps))
        rows.append((o.statutory_and_fees, c.statutory_and_fees, o.slippage + c.slippage))
    cost_open, cost_close, slip = (np.array(x) for x in zip(*rows))
    out = trades.copy()
    out["cost_open"], out["cost_close"], out["slip"] = cost_open, cost_close, slip
    out["net"] = out["gross"] - cost_open - cost_close - slip
    return out


def summarize(costed: pd.DataFrame, gross_daily: np.ndarray, n_train: int, capital: float) -> dict:
    n = len(gross_daily)
    cost_daily = np.zeros(n)
    if not costed.empty:
        np.add.at(cost_daily, costed["entry_idx"].to_numpy(), costed["cost_open"].to_numpy())
        np.add.at(cost_daily, costed["exit_idx"].to_numpy(),
                  (costed["cost_close"] + costed["slip"]).to_numpy())
        # entry-side slippage booked on exit day with exit costs: fine for totals, not for timing
    net_daily = gross_daily - cost_daily
    r = net_daily[n_train:] / capital
    equity = np.cumsum(net_daily[n_train:])
    peak = np.maximum.accumulate(np.concatenate([[0.0], equity]))[1:]
    dd = equity - peak
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    k = max(1, int(np.ceil(0.05 * len(r))))
    nt = len(costed)
    return dict(
        n_trades=nt,
        gross_pnl=float(costed["gross"].sum()) if nt else 0.0,
        total_costs=float((costed["cost_open"] + costed["cost_close"] + costed["slip"]).sum()) if nt else 0.0,
        net_pnl=float(costed["net"].sum()) if nt else 0.0,
        net_return_pct=float(equity[-1] / capital * 100) if len(equity) else 0.0,
        sharpe=float(r.mean() / sd * np.sqrt(252)) if sd > 0 else float("nan"),
        max_drawdown_inr=float(dd.min()) if len(dd) else 0.0,
        max_drawdown_pct_capital=float(dd.min() / capital * 100) if len(dd) else 0.0,
        cvar95_daily_pct=float(np.sort(r)[:k].mean() * 100) if len(r) else 0.0,
        win_rate=float((costed["net"] > 0).mean()) if nt else float("nan"),
        avg_hold=float(costed["hold"].mean()) if nt else float("nan"),
        avg_gross_bps=float(costed["gross"].mean() / capital * 1e4) if nt else float("nan"),
        avg_cost_bps=float((costed["cost_open"] + costed["cost_close"] + costed["slip"]).mean() / capital * 1e4) if nt else float("nan"),
        equity=equity, net_daily=net_daily[n_train:], drawdown=dd,
    )


def run_variant(prices: pd.DataFrame, n_train: int, p: StratParams, schedule_: Schedule,
                gate_cfg: Optional[dict] = None, cost_date: Optional[date] = None) -> dict:
    """Full run: calibrate on training window, signals, optional gate, trades, costs, metrics."""
    from src.gates.drift import drift_gate
    ln_a, ln_b = np.log(prices["A"].to_numpy()), np.log(prices["B"].to_numpy())
    alpha, beta = calibrate_static(ln_a, ln_b, n_train)
    s, z = spread_and_z(ln_a, ln_b, alpha, beta, p.z_window)
    gate = alerts = None
    if gate_cfg:
        gate, alerts = drift_gate(s, n_train, **gate_cfg)
    raw, gross_daily = generate_trades(prices, z, beta, n_train, p, gate)
    capital = p.leg_notional * (1.0 + beta)
    costed = price_trades(raw, prices.index, schedule_, cost_date, p.slippage_bps)
    res = summarize(costed, gross_daily, n_train, capital)
    res.update(trades=costed, raw_trades=raw, gross_daily=gross_daily, spread=s, z=z, gate=gate,
               alerts=alerts, alpha=alpha, beta=beta, capital=capital, n_train=n_train, params=p)
    return res


def replay_regimes(res: dict, index: pd.DatetimeIndex, schedule_: Schedule,
                   slippage_bps: float = 0.0) -> dict:
    """Re-price the SAME trades under each regime. Returns {regime: summary}."""
    out = {}
    for name, d in REGIME_DATES.items():
        costed = price_trades(res["raw_trades"], index, schedule_, d, slippage_bps)
        out[name] = summarize(costed, res["gross_daily"], res["n_train"], res["capital"])
    return out
