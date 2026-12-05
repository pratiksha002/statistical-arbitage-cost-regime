"""Cost-engine tests. Expected values are hand-calculated, not produced by the engine.

Reference trade: Rs 1 crore (1e7) of traded value, default broker model
(brokerage = min(Rs 20, 0.03% of value) = Rs 20 at this size).
GST = 18% x (brokerage + exchange + SEBI).
"""
import math
from datetime import date

from src.costs import load_schedule, order_cost, round_trip_cost

S = load_schedule("config/cost_schedule.yaml")
CR = 1e7


def close(a, b, tol=1e-6):
    return math.isclose(a, b, rel_tol=0, abs_tol=tol)


def test_regime_boundaries():
    assert S.regime_for(date(2020, 7, 1)).name.startswith("R1")
    assert S.regime_for(date(2023, 3, 31)).name.startswith("R1")
    assert S.regime_for(date(2023, 4, 1)).name.startswith("R2")
    assert S.regime_for(date(2024, 9, 30)).name.startswith("R2")
    assert S.regime_for(date(2024, 10, 1)).name.startswith("R3_")
    assert S.regime_for(date(2026, 2, 28)).name.startswith("R3_")
    assert S.regime_for(date(2026, 3, 1)).name.startswith("R3b")
    assert S.regime_for(date(2026, 3, 31)).name.startswith("R3b")
    assert S.regime_for(date(2026, 4, 1)).name.startswith("R4")
    assert S.regime_for(date(2030, 1, 1)).name.startswith("R4")


def test_date_before_window_raises():
    try:
        S.regime_for(date(2020, 6, 30))
    except ValueError:
        return
    raise AssertionError("expected ValueError before 2020-07-01")


def test_r4_sell_one_crore():
    c = order_cost(CR, "sell", date(2026, 4, 1), S)
    assert close(c.stt, 5000.0)            # 0.05% of 1e7
    assert close(c.stamp, 0.0)             # stamp is buy side only
    assert close(c.exchange, 183.0)
    assert close(c.sebi, 10.0)
    assert close(c.brokerage, 20.0)
    assert close(c.gst, 0.18 * (20 + 183 + 10))   # 38.34
    assert close(c.total, 5251.34)


def test_r4_buy_one_crore():
    c = order_cost(CR, "buy", date(2026, 4, 1), S)
    assert close(c.stt, 0.0)               # STT is sell side only
    assert close(c.stamp, 200.0)           # 0.002% of 1e7
    assert close(c.total, 451.34)


def test_round_trip_by_regime():
    # (open/close date, expected round-trip total in rupees per 1 crore, one leg)
    cases = {
        "R1": (date(2022, 1, 3), 1742.8236),   # sell 1271.4118 + buy 471.4118
        "R2": (date(2024, 1, 3), 1992.8),      # sell 1521.4 + buy 471.4
        "R3": (date(2025, 6, 2), 2702.68),     # sell 2251.34 + buy 451.34
        "R4": (date(2026, 6, 1), 5702.68),     # sell 5251.34 + buy 451.34
    }
    for _, (d, expected) in cases.items():
        rt = round_trip_cost(CR, "buy", d, d, S)
        assert close(rt.total, expected, 1e-3), (d, rt.total, expected)


def test_round_trip_is_side_symmetric():
    # a short leg (sell first, buy later) costs the same as a long leg on the same dates
    d = date(2026, 6, 1)
    a = round_trip_cost(CR, "buy", d, d, S).total
    b = round_trip_cost(CR, "sell", d, d, S).total
    assert close(a, b)


def test_cost_ladder_is_monotonic():
    d = [date(2022, 1, 3), date(2024, 1, 3), date(2025, 6, 2), date(2026, 6, 1)]
    totals = [round_trip_cost(CR, "buy", x, x, S).total for x in d]
    assert totals == sorted(totals) and len(set(totals)) == 4


def test_straddling_trade_pays_each_regime_on_its_own_date():
    # opened (buy) 2026-03-30 under R3b, closed (sell) 2026-04-02 under R4
    rt = round_trip_cost(CR, "buy", date(2026, 3, 30), date(2026, 4, 2), S)
    assert close(rt.stt, 5000.0)           # the sell leg is in R4
    assert close(rt.stamp, 200.0)
    # and the reverse: sell first under R3b, buy back under R4 -> STT at the old 0.02%
    rt2 = round_trip_cost(CR, "sell", date(2026, 3, 30), date(2026, 4, 2), S)
    assert close(rt2.stt, 2000.0)


def test_small_order_uses_percentage_brokerage_cap():
    # value Rs 50,000: 0.03% = Rs 15 < Rs 20 flat, so brokerage is Rs 15
    v = 50_000.0
    c = order_cost(v, "buy", date(2026, 4, 1), S)
    assert close(c.brokerage, 15.0)
    assert close(c.stamp, 1.0)                       # 0.002% of 50,000
    assert close(c.exchange, 183.0 * v / CR)         # 0.9150
    assert close(c.sebi, 10.0 * v / CR)              # 0.05
    assert close(c.gst, 0.18 * (15 + 0.915 + 0.05))  # 2.8737
    assert close(c.total, 1.0 + 0.915 + 0.05 + 15 + 2.8737, 1e-4)


def test_slippage_is_reported_separately():
    c = order_cost(CR, "buy", date(2026, 4, 1), S, slippage_bps=5)
    assert close(c.slippage, 5000.0)                 # 5 bps of 1e7
    assert close(c.statutory_and_fees, 451.34)
    assert close(c.total, 5451.34)


def test_zero_value_order_costs_nothing():
    assert close(order_cost(0.0, "sell", date(2026, 4, 1), S).total, 0.0)


def test_invalid_inputs_raise():
    for bad in (lambda: order_cost(-1.0, "buy", date(2026, 4, 1), S),
                lambda: order_cost(1.0, "hold", date(2026, 4, 1), S)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
