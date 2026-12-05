"""Dated transaction-cost engine for NSE single-stock futures.

Cost components per executed order (one side):
    STT          : sell side only          = stt_sell_pct/100 * value
    Stamp duty   : buy side only           = stamp_buy_pct/100 * value
    Exchange     : both sides              = exchange_total_per_crore_inr * value / 1e7
    SEBI fee     : both sides              = sebi_per_crore_inr * value / 1e7
    Brokerage    : both sides              = min(flat, pct_cap/100 * value)
    GST          : gst_pct/100 * (brokerage + exchange + SEBI fee)
    Slippage     : optional, bps of value, both sides (not a tax; reported separately)

Simplifications (documented, not hidden):
    * No per-order rounding of STT to whole rupees.
    * GST is applied to the SEBI fee in all regimes (it applies from 2022-07-18; the
      effect before that is < 0.001 bps).
    * Rolling/expiry costs and physical-settlement STT are NOT modelled here; the
      backtester must close or roll positions before expiry and pay costs per order.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal, Optional

import yaml

CRORE = 1e7
Side = Literal["buy", "sell"]


@dataclass(frozen=True)
class CostRegime:
    name: str
    effective_from: date
    effective_to: Optional[date]
    stt_sell_pct: float
    stamp_buy_pct: float
    exchange_total_per_crore_inr: float
    sebi_per_crore_inr: float

    def covers(self, d: date) -> bool:
        return d >= self.effective_from and (self.effective_to is None or d <= self.effective_to)


@dataclass(frozen=True)
class BrokerModel:
    flat_inr_per_order: float = 20.0
    pct_cap: float = 0.03  # percent of order value

    def brokerage(self, value: float) -> float:
        return min(self.flat_inr_per_order, self.pct_cap / 100.0 * value)


@dataclass(frozen=True)
class Schedule:
    regimes: tuple[CostRegime, ...]
    broker: BrokerModel
    gst_pct: float

    def regime_for(self, d: date) -> CostRegime:
        for r in self.regimes:
            if r.covers(d):
                return r
        raise ValueError(f"No cost regime covers {d}. Schedule starts {self.regimes[0].effective_from}.")


@dataclass(frozen=True)
class CostBreakdown:
    stt: float
    stamp: float
    exchange: float
    sebi: float
    brokerage: float
    gst: float
    slippage: float

    @property
    def statutory_and_fees(self) -> float:
        """Everything except slippage."""
        return self.stt + self.stamp + self.exchange + self.sebi + self.brokerage + self.gst

    @property
    def total(self) -> float:
        return self.statutory_and_fees + self.slippage

    def __add__(self, other: "CostBreakdown") -> "CostBreakdown":
        return CostBreakdown(*(a + b for a, b in zip(self._t(), other._t())))

    def _t(self) -> tuple[float, ...]:
        return (self.stt, self.stamp, self.exchange, self.sebi, self.brokerage, self.gst, self.slippage)


def load_schedule(path: str | Path = "config/cost_schedule.yaml") -> Schedule:
    """Load the dated schedule from YAML."""
    cfg = yaml.safe_load(Path(path).read_text())
    regimes = tuple(
        CostRegime(
            name=r["name"],
            effective_from=r["effective_from"],
            effective_to=r.get("effective_to"),
            stt_sell_pct=float(r["stt_sell_pct"]),
            stamp_buy_pct=float(r["stamp_buy_pct"]),
            exchange_total_per_crore_inr=float(r["exchange_total_per_crore_inr"]),
            sebi_per_crore_inr=float(r["sebi_per_crore_inr"]),
        )
        for r in cfg["regimes"]
    )
    # integrity: sorted, contiguous, non-overlapping
    for a, b in zip(regimes, regimes[1:]):
        if a.effective_to is None or (b.effective_from - a.effective_to).days != 1:
            raise ValueError(f"Regimes {a.name} and {b.name} are not contiguous.")
    bm = cfg["broker_model"]
    broker = BrokerModel(float(bm["flat_inr_per_order"]), float(bm["pct_cap"]))
    return Schedule(regimes, broker, float(cfg["gst_pct"]))


def order_cost(value_inr: float, side: Side, on: date, schedule: Schedule,
               slippage_bps: float = 0.0, broker: Optional[BrokerModel] = None) -> CostBreakdown:
    """Cost of ONE executed order of `value_inr` rupees traded value."""
    if value_inr < 0:
        raise ValueError("value_inr must be non-negative")
    if side not in ("buy", "sell"):
        raise ValueError("side must be 'buy' or 'sell'")
    r = schedule.regime_for(on)
    b = broker or schedule.broker
    stt = r.stt_sell_pct / 100.0 * value_inr if side == "sell" else 0.0
    stamp = r.stamp_buy_pct / 100.0 * value_inr if side == "buy" else 0.0
    exchange = r.exchange_total_per_crore_inr * value_inr / CRORE
    sebi = r.sebi_per_crore_inr * value_inr / CRORE
    brokerage = b.brokerage(value_inr)
    gst = schedule.gst_pct / 100.0 * (brokerage + exchange + sebi)
    slip = slippage_bps / 1e4 * value_inr
    return CostBreakdown(stt, stamp, exchange, sebi, brokerage, gst, slip)


def round_trip_cost(value_inr: float, open_side: Side, open_date: date, close_date: date,
                    schedule: Schedule, slippage_bps: float = 0.0,
                    broker: Optional[BrokerModel] = None) -> CostBreakdown:
    """One leg opened on `open_date` and closed on `close_date`.

    Each order is costed under the regime in force on its own execution date, so a trade
    that straddles a tax change pays the old rate on entry and the new rate on exit.
    """
    close_side: Side = "sell" if open_side == "buy" else "buy"
    return (order_cost(value_inr, open_side, open_date, schedule, slippage_bps, broker)
            + order_cost(value_inr, close_side, close_date, schedule, slippage_bps, broker))
