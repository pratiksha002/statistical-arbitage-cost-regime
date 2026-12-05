"""Tests for causality, accounting, gates and cost replay (synthetic data, fixed seeds)."""
import math
import numpy as np

from src.analysis.breakeven import edge_vs_cost
from src.costs import load_schedule
from src.gates.drift import drift_gate, false_alarm_rates, psi
from src.strategy.backtest import (StratParams, calibrate_static, generate_trades, replay_regimes,
                                   run_variant, spread_and_z)
from src.strategy.simulate import simulate_pair

S = load_schedule("config/cost_schedule.yaml")
P = StratParams()


def _logs(df):
    return np.log(df["A"].to_numpy()), np.log(df["B"].to_numpy())


def test_simulation_is_reproducible():
    a = simulate_pair(n=300, seed=1)
    b = simulate_pair(n=300, seed=1)
    c = simulate_pair(n=300, seed=2)
    assert a.equals(b) and not a.equals(c)


def test_z_score_is_causal():
    df = simulate_pair(n=800, seed=3)
    la, lb = _logs(df)
    al, be = calibrate_static(la, lb, 400)
    _, z_full = spread_and_z(la, lb, al, be, 60)
    _, z_pref = spread_and_z(la[:600], lb[:600], al, be, 60)
    assert np.allclose(z_full[:600], z_pref, equal_nan=True)


def test_calibration_uses_training_window_only():
    df = simulate_pair(n=800, seed=4, break_at=500, break_phi=1.0, break_jump=0.2)
    la, lb = _logs(df)
    a1 = calibrate_static(la, lb, 400)
    a2 = calibrate_static(la[:400], lb[:400], 400)
    assert a1 == a2          # data after the training window cannot change alpha/beta


def test_trades_have_no_lookahead():
    df = simulate_pair(n=1200, seed=5, break_at=800, break_phi=1.0)
    T = 1000
    full = run_variant(df, 400, P, S)["raw_trades"]
    pref = run_variant(df.iloc[:T], 400, P, S)["raw_trades"]
    pref = pref[pref["reason"] != "eod"]
    full = full[full["exit_idx"] <= T - 1]
    cols = ["entry_idx", "exit_idx", "side", "reason"]
    assert len(pref) == len(full) > 0
    assert (pref[cols].to_numpy() == full[cols].to_numpy()).all()


def test_gate_is_causal():
    df = simulate_pair(n=900, seed=6, break_at=700, break_phi=1.0)
    la, lb = _logs(df)
    al, be = calibrate_static(la, lb, 400)
    s, _ = spread_and_z(la, lb, al, be, 60)
    g_full, _ = drift_gate(s, 400, k=60)
    g_pref, _ = drift_gate(s[:650], 400, k=60)
    assert (g_full[:650] == g_pref).all()


def test_entry_never_executes_before_signal():
    df = simulate_pair(n=1000, seed=8)
    r = run_variant(df, 400, StratParams(delay=2), S)
    z = r["z"]
    for tr in r["raw_trades"].itertuples():
        assert abs(z[tr.entry_idx - 2]) > P.z_in      # decided 2 days before execution


def test_accounting_identities():
    df = simulate_pair(n=1200, seed=9, break_at=800, break_phi=1.0)
    r = run_variant(df, 400, P, S)
    t = r["trades"]
    assert math.isclose(t["gross"].sum(), r["gross_daily"].sum(), rel_tol=1e-9, abs_tol=1e-6)
    assert np.allclose(t["net"], t["gross"] - t["cost_open"] - t["cost_close"] - t["slip"])
    assert math.isclose(r["net_pnl"], r["equity"][-1], rel_tol=1e-9, abs_tol=1e-3)


def test_legs_are_dollar_neutral_at_entry():
    df = simulate_pair(n=1000, seed=10)
    r = run_variant(df, 400, P, S)
    t = r["raw_trades"]
    va, vb = t["qa"] * t["pa_in"], t["qb"] * t["pb_in"]
    assert np.allclose(va, P.leg_notional)
    assert np.allclose(vb / va, r["beta"])


def test_costs_rise_across_regimes_on_identical_trades():
    df = simulate_pair(n=1200, seed=11)
    r = run_variant(df, 400, P, S)
    rr = replay_regimes(r, df.index, S)
    costs = [rr[k]["total_costs"] for k in ("R1", "R2", "R3", "R4")]
    assert costs == sorted(costs) and len(set(round(c, 2) for c in costs)) == 4
    gross = {round(rr[k]["gross_pnl"], 2) for k in rr}
    assert len(gross) == 1         # replay changes costs only, never the trades


def test_psi_properties():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=2000)
    assert psi(ref, rng.normal(size=500)) < 0.05
    assert psi(ref, rng.normal(loc=1.5, size=500)) > 0.25


def test_naive_ks_overalarms_on_autocorrelated_spread():
    r0 = false_alarm_rates(0.0, n_sims=12, seed=1)
    r9 = false_alarm_rates(0.9, n_sims=12, seed=1)
    assert r0["ks_naive"] < 0.06                       # near nominal when independent
    assert r9["ks_naive"] > 0.30                       # badly inflated when autocorrelated
    assert r9["ks_window_null"] < 0.15                 # calibrated version stays controlled
    assert r9["ks_window_null"] < r9["ks_naive"] / 3


def test_gate_detects_loss_of_cointegration():
    df = simulate_pair(n=1500, seed=7, break_at=900, break_phi=1.0, break_jump=0.03)
    r = run_variant(df, 500, P, S, dict(method="ks_or_psi", k=60))
    assert r["gate"][900:1000].mean() > 0.5            # gate closes soon after the break
    assert r["gate"][500:900].mean() < 0.6             # and is not stuck on before it


def test_breakeven_model():
    d = edge_vs_cost(sigma_s=0.008, z_in=2.0, z_out=0.25, beta=1.0, slippage_bps=0.0, schedule=S)
    assert np.allclose(d["gross_edge_bps"], 140.0)     # 1.75 * 80 bps
    assert d["cost_bps"].is_monotonic_increasing
    assert 11.0 < d.loc[d.regime == "R4", "cost_bps"].iloc[0] < 12.0   # matches engine ladder
    assert np.isclose(d.loc[0, "breakeven_sigma_s_bps"], d.loc[0, "cost_bps"] / 1.75)
