import dataclasses
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.aggregate import (block_bootstrap_ci, paired_block_bootstrap_ci, perf_metrics,
                                    portfolio_returns)
from src.costs import load_schedule
from src.pairs.walkforward import make_folds
from src.pipeline.config import RunConfig, assert_frozen, load_run_config
from src.pipeline.runner import run_walk_forward
from src.pipeline.synthetic import PAIRS, make_clean_report, make_synthetic_panel
from src.universe import load_universe

U = load_universe("data/universe")
SCHED = load_schedule("config/cost_schedule.yaml")
EVENTS = pd.read_csv("data/universe/data_events.csv")
PANEL = make_synthetic_panel()
REPORT = make_clean_report(U)
CFG = dataclasses.replace(load_run_config("config/params.yaml"), require_statsmodels=False, slippage_grid=(0.0, 5.0))
FAST = dataclasses.replace(CFG, variants={"ungated": None}, slippage_grid=(0.0,))
FOLDS = make_folds(PANEL.index, CFG.first_test_start, CFG.test_months, CFG.min_test_days)
_cache = {}


def full():
    if "full" not in _cache:
        _cache["full"] = run_walk_forward(PANEL, U, REPORT, EVENTS, SCHED, CFG, folds=FOLDS[:2])
    return _cache["full"]


def test_config_matches_confirmed_parameters():
    c = load_run_config("config/params.yaml")
    assert (c.selection.hl_min, c.selection.hl_max, c.selection.fdr_q, c.selection.max_pairs) == (2.0, 15.0, 0.10, 10)
    assert c.first_test_start == "2022-07-01" and c.test_months == 6 and c.strat.max_hold == 20 and c.strat.delay == 1
    assert c.variants["ks_psi"]["k"] == 60 and c.variants["coint_adf"]["adf_window"] == 120
    assert set(c.variants) == {"ungated", "ks_psi", "coint_adf"}


def test_nine_folds_cover_the_four_regimes():
    assert len(FOLDS) == 9 and FOLDS[0].test_start == pd.Timestamp("2022-07-01")


def test_runner_selects_exactly_the_planted_pairs_and_no_decoys():
    sel = full()["selection"]
    planted = {tuple(sorted((a, b))) for a, b, _, _ in PAIRS}
    for k in (0, 1):
        got = {(r.a, r.b) for r in sel[(sel.fold == k) & (sel.selected == True)].itertuples()}
        assert got == planted, (k, got)


def test_trades_stay_inside_their_test_window():
    r = full()
    t = r["trades"].merge(r["fold_info"][["fold", "test_start", "test_end"]], on="fold")
    assert len(t) > 0
    assert (pd.to_datetime(t.entry_date) >= pd.to_datetime(t.test_start)).all()
    assert (pd.to_datetime(t.exit_date) <= pd.to_datetime(t.test_end)).all()


def test_replay_changes_costs_only_and_costs_rise_with_tax():
    pr = full()["pair_results"]
    p = pr[(pr.slippage_bps == 0)].pivot_table(index=["fold", "pair", "variant"], columns="scenario",
                                              values=["gross_pnl", "total_costs"])
    for reg in ("R1", "R2", "R3", "R4"):
        assert np.allclose(p["gross_pnl"][reg], p["gross_pnl"]["actual"])           # same trades
    traded = pr[(pr.scenario == "actual") & (pr.n_trades > 0)][["fold", "pair", "variant"]]
    q = p.loc[list(traded.itertuples(index=False, name=None))]
    c = q["total_costs"]
    assert ((c["R1"] < c["R2"]) & (c["R2"] < c["R3"]) & (c["R3"] < c["R4"])).all()


def test_slippage_scenarios_exist_and_only_add_cost():
    pr = full()["pair_results"]
    a = pr[(pr.scenario == "R4")].set_index(["fold", "pair", "variant"])
    b = pr[(pr.scenario == "R4_s5")].set_index(["fold", "pair", "variant"])
    assert len(b) == len(a) > 0
    assert (b.total_costs >= a.total_costs - 1e-6).all() and np.allclose(b.gross_pnl, a.gross_pnl)


def test_gate_state_is_recorded():
    pr = full()["pair_results"]
    g = pr[pr.scenario == "actual"].groupby("variant")["gate_closed_share"].mean()
    assert g["ungated"] == 0 and 0 <= g["ks_psi"] <= 1 and 0 <= g["coint_adf"] <= 1


def test_selection_ignores_data_after_the_training_window():
    f0 = FOLDS[0]
    base = run_walk_forward(PANEL, U, REPORT, EVENTS, SCHED, FAST, folds=[f0])["selection"]
    other = PANEL.copy()
    rng = np.random.default_rng(1)
    mask = other.index > f0.train_end
    other.loc[mask, :] = rng.uniform(50, 500, size=(int(mask.sum()), other.shape[1]))
    alt = run_walk_forward(other, U, REPORT, EVENTS, SCHED, FAST, folds=[f0])["selection"]
    cols = ["fold", "a", "b", "n_obs", "beta", "p_value", "half_life", "selected"]
    pd.testing.assert_frame_equal(base[cols].reset_index(drop=True), alt[cols].reset_index(drop=True))


def test_excluded_symbol_is_never_traded_and_reason_is_recorded():
    rep = REPORT.copy()
    rep.loc[rep.symbol == "ICICIBANK", "status"] = "no_data"
    r = run_walk_forward(PANEL, U, rep, EVENTS, SCHED, FAST, folds=[FOLDS[0]])
    sel = r["selection"]
    assert not ((sel.a == "ICICIBANK") | (sel.b == "ICICIBANK"))[sel.selected == True].any()
    assert r["exclusions"].query("symbol == 'ICICIBANK'").reason.str.startswith("no data").all()
    assert sel[(sel.a == "HDFCBANK") & (sel.b == "ICICIBANK")].reason.iloc[0] == "symbol excluded for data reasons"


def test_statsmodels_requirement_blocks_approximate_pvalues():
    strict = dataclasses.replace(FAST, require_statsmodels=True)
    try:
        import statsmodels  # noqa: F401
        return                                              # real p-values available: nothing to block
    except ImportError:
        pass
    try:
        run_walk_forward(PANEL, U, REPORT, EVENTS, SCHED, strict, folds=[FOLDS[0]])
    except RuntimeError as e:
        assert "statsmodels" in str(e)
        return
    raise AssertionError("expected RuntimeError")


def test_portfolio_returns_reconcile_with_pair_pnl():
    r = full()
    rets = portfolio_returns(r["daily"], r["pair_results"], r["fold_info"], PANEL.index)
    s = rets[("ungated", "actual")]
    fi = r["fold_info"]
    cap = pd.Series(0.0, index=s.index)
    for x in fi.itertuples():
        cap[(s.index >= pd.Timestamp(x.test_start)) & (s.index <= pd.Timestamp(x.test_end))] = x.capital_total
    pr = r["pair_results"]
    expect = pr[(pr.variant == "ungated") & (pr.scenario == "actual")]["net_pnl"].sum()
    assert np.isclose((s * cap).sum(), expect, rtol=1e-9, atol=1e-3)


def test_metrics_and_bootstrap():
    x = np.array([0.01, -0.02, 0.015, -0.005, 0.0, 0.02, -0.03, 0.01])
    m = perf_metrics(x)
    assert np.isclose(m["total_return_pct"], x.sum() * 100)
    assert np.isclose(m["max_drawdown_pct"], -3.0)          # equity 0.01,-0.01,...: peak 0.02 then -0.01
    assert np.isclose(m["cvar95_daily_pct"], -3.0)          # worst 5% of 8 days = the single worst day
    rng = np.random.default_rng(0)
    series = rng.normal(0.001, 0.01, 400)
    lo, hi = block_bootstrap_ci(series, lambda v: v.sum() * 100, block=10, n_boot=300, seed=1)
    assert (lo, hi) == block_bootstrap_ci(series, lambda v: v.sum() * 100, block=10, n_boot=300, seed=1)   # reproducible
    assert lo < series.sum() * 100 < hi
    d, plo, phi = paired_block_bootstrap_ci(series, series, lambda v: v.sum(), 10, 200, 1)
    assert d == 0 and plo == 0 and phi == 0


def test_lock_blocks_unfrozen_real_runs():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "prereg.yaml"
        p.write_text("status: draft\n")
        try:
            assert_frozen(p, check_git_tag=False)
        except PermissionError:
            p.write_text("status: frozen\n")
            assert_frozen(p, check_git_tag=False)
            return
        raise AssertionError("lock did not block a draft pre-registration")
