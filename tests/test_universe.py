from datetime import date

import pandas as pd

from src.universe import load_universe

U = load_universe("data/universe")


def test_fifty_members_on_every_date():
    for d in [date(2020, 7, 1), date(2020, 7, 31), date(2020, 9, 25), date(2021, 3, 31), date(2022, 3, 30),
              date(2022, 9, 30), date(2023, 7, 13), date(2024, 3, 28), date(2024, 9, 30), date(2025, 3, 28),
              date(2025, 9, 30), date(2025, 12, 8), date(2026, 9, 29), date(2026, 9, 30), date(2026, 11, 30)]:
        assert len(U.members_on(d)) == 50, d


def test_point_in_time_spot_checks():
    m = U.members_on(date(2020, 7, 1))
    assert "VEDL" in m and "HDFCLIFE" not in m          # HDFC Life enters 2020-07-31
    assert "SHREECEM" in m and "ADANIENT" not in m
    m = U.members_on(date(2023, 7, 12))
    assert "HDFC" in m and "LTIM" not in m
    m = U.members_on(date(2023, 7, 13))
    assert "HDFC" not in m and "LTIM" in m
    m = U.members_on(date(2024, 10, 1))
    assert "LTIM" not in m and "TRENT" in m and "DIVISLAB" not in m and "BEL" in m
    assert "WIPRO" in U.members_on(date(2026, 9, 29)) and "BSE" not in U.members_on(date(2026, 9, 29))
    assert "BSE" in U.members_on(date(2026, 10, 1)) and "WIPRO" not in U.members_on(date(2026, 10, 1))


def test_every_member_symbol_has_a_group_and_yahoo_ticker():
    syms = set(U.symbols.symbol)
    for d in pd.date_range("2020-07-01", "2026-11-30", freq="30D"):
        assert U.members_on(d.date()) <= syms
    assert U.symbols.yahoo.str.endswith(".NS").all()


def test_pairs_are_same_group_sorted_and_unique():
    pairs = U.candidate_pairs_on(date(2022, 6, 30))
    assert len(pairs) == len(set(pairs)) > 30
    for a, b in pairs:
        assert a < b and U.group_of(a) == U.group_of(b)
        assert not U.group_of(a).startswith("SINGLE_")
    assert ("HDFCBANK", "ICICIBANK") in pairs and ("INFY", "TCS") in pairs


def test_download_set_includes_departed_and_new_symbols():
    s = U.all_symbols_between(date(2020, 7, 1), date(2026, 11, 30))
    assert {"VEDL", "HDFC", "WIPRO", "BSE", "TRENT", "LTIM"} <= s      # survivorship: keep the leavers
