from datetime import date

import numpy as np
import pandas as pd

from src.data.audit import adjustment_audit
from src.data.exclusions import fold_exclusions, usable_symbols
from src.pairs.walkforward import make_folds
from src.universe import load_universe
from src.universe.membership import relevant_symbols

U = load_universe("data/universe")
FOLDS = make_folds(pd.bdate_range("2020-07-01", "2026-11-30"))
EVENTS = pd.read_csv("data/universe/data_events.csv")


def _report(rows):
    return pd.DataFrame(rows, columns=["symbol", "status", "jump_dates"])


def test_relevance_rule_drops_singletons_and_early_leavers():
    rel = relevant_symbols(U, FOLDS)
    assert {"TMPV", "INDUSINDBK", "HDFC", "LTIM", "SHREECEM", "HDFCBANK", "TCS"} <= rel
    for s in ("ZEEL", "VEDL", "INFRATEL", "TRENT", "ADANIENT", "BSE", "UPL", "GAIL", "IOC"):
        assert s not in rel, s


def test_tmpv_excluded_only_in_folds_containing_the_demerger():
    rep = _report([("TMPV", "flagged", "2025-10-14")])
    hits = [f.k for f in FOLDS if "TMPV" not in usable_symbols(rep, EVENTS, f)[0]]
    assert hits == [f.k for f in FOLDS if f.train_start.date() <= date(2025, 10, 14) <= f.test_end.date()]
    assert hits and hits[0] > 0 and len(hits) == 3          # last three folds in this calendar


def test_genuine_reviewed_shock_is_kept_but_unreviewed_jump_is_excluded():
    f = [x for x in FOLDS if x.test_start.year == 2025 and x.test_start.month == 1][0]
    keep = usable_symbols(_report([("INDUSINDBK", "flagged", "2025-03-11")]), EVENTS, f)[0]
    assert "INDUSINDBK" in keep
    bad = _report([("INDUSINDBK", "flagged", "2025-03-11;2025-04-02")])
    s, ex = usable_symbols(bad, EVENTS, f)
    assert "INDUSINDBK" not in s and ex.reason.str.contains("unreviewed jump 2025-04-02").any()


def test_no_data_symbols_are_excluded_and_clean_ones_pass():
    rep = _report([("HDFC", "no_data", ""), ("TCS", "ok", "")])
    s, ex = usable_symbols(rep, EVENTS, FOLDS[0])
    assert s == {"TCS"} and ex.reason.iloc[0].startswith("no data")


def test_adjustment_audit_detects_misdated_adjustment_and_unadjusted_jump():
    idx = pd.bdate_range("2026-01-01", periods=200)
    rng = np.random.default_rng(0)
    true = 100 * np.exp(np.cumsum(0.005 * rng.standard_normal(200)))
    raw = pd.Series(true.copy(), index=idx)
    raw.iloc[120:] *= 2 / 3                                    # real 1:2 bonus on day 120: raw price drops by a third
    day = np.arange(200)
    good = adjustment_audit(raw, raw * np.where(day < 120, 2 / 3, 1.0))    # vendor adjusts history on the right day
    assert good["adjustment_dates"] == [idx[120].date()] == good["raw_jump_dates"]
    assert good["raw_jump_without_adjustment"] == [] and good["adjustment_without_raw_jump"] == []
    bad = adjustment_audit(raw, raw * np.where(day < 60, 2 / 3, 1.0))      # adjustment applied on the wrong day (60)
    assert idx[60].date() in bad["adjustment_without_raw_jump"]
    assert idx[120].date() in bad["raw_jump_without_adjustment"]
