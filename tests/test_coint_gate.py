import numpy as np

from src.gates.adf import adf_alert
from src.gates.drift import drift_gate, false_alarm_rates, raw_alerts
from src.strategy.backtest import StratParams, calibrate_static, run_variant, spread_and_z
from src.costs import load_schedule
from src.strategy.simulate import simulate_pair


def _spread(df, n_train=500):
    la, lb = np.log(df["A"].to_numpy()), np.log(df["B"].to_numpy())
    al, be = calibrate_static(la, lb, n_train)
    return spread_and_z(la, lb, al, be, 60)[0]


def test_permanent_shift_is_permanent_and_jump_is_transient():
    base = simulate_pair(n=1500, seed=2, break_at=900, break_phi=0.9)
    shift = simulate_pair(n=1500, seed=2, break_at=900, break_phi=0.9, break_shift=0.03)
    jump = simulate_pair(n=1500, seed=2, break_at=900, break_phi=0.9, break_jump=0.03)
    d_shift = np.log(shift["A"].to_numpy() / base["A"].to_numpy())
    d_jump = np.log(jump["A"].to_numpy() / base["A"].to_numpy())
    assert np.allclose(d_shift[:900], 0) and np.allclose(d_shift[900:], 0.03)
    assert d_jump[900] > 0.025 and abs(d_jump[1100:]).max() < 0.002      # decays away


def test_default_simulation_unchanged_by_shift_parameter():
    a = simulate_pair(n=500, seed=4, break_at=300, break_phi=1.0, break_jump=0.02)
    b = simulate_pair(n=500, seed=4, break_at=300, break_phi=1.0, break_jump=0.02, break_shift=0.0)
    assert a.equals(b)


def test_adf_alert_separates_stationary_from_random_walk():
    rng = np.random.default_rng(0)
    stat_alerts, rw_alerts = [], []
    for _ in range(200):
        e = rng.standard_normal(120)
        x = np.zeros(120)
        for t in range(1, 120):
            x[t] = 0.5 * x[t - 1] + e[t]
        stat_alerts.append(adf_alert(x, 0.10))
        rw_alerts.append(adf_alert(np.cumsum(rng.standard_normal(120)), 0.10))
    assert np.mean(stat_alerts) < 0.15          # near the nominal 10% size
    assert np.mean(rw_alerts) > 0.75            # random walks are flagged


def test_adf_gate_flags_lost_cointegration_but_not_a_mean_shift():
    rw = _spread(simulate_pair(n=1500, seed=7, break_at=900, break_phi=1.0))
    sh = _spread(simulate_pair(n=1500, seed=7, break_at=900, break_phi=0.9, break_shift=0.03))
    t = np.arange(1050, 1300, 3)
    a_rw = raw_alerts(rw, 500, 60, "coint_adf", times=t)[t].mean()
    a_sh = raw_alerts(sh, 500, 60, "coint_adf", times=t)[t].mean()
    k_sh = raw_alerts(sh, 500, 60, "ks_or_psi", times=t)[t].mean()
    assert a_rw > 0.6
    assert a_sh < 0.6                            # stationary around a new mean: ADF does not see it
    assert k_sh > 0.9                            # KS/PSI does


def test_adf_gate_is_causal():
    s = _spread(simulate_pair(n=900, seed=6, break_at=700, break_phi=1.0), 400)
    full, _ = drift_gate(s, 400, method="coint_adf")
    pref, _ = drift_gate(s[:650], 400, method="coint_adf")
    assert (full[:650] == pref).all()


def test_adf_gate_runs_in_backtest():
    df = simulate_pair(n=1200, seed=8, break_at=800, break_phi=1.0)
    r = run_variant(df, 500, StratParams(), load_schedule("config/cost_schedule.yaml"),
                    dict(method="coint_adf", adf_window=120, adf_level=0.10))
    assert r["gate"] is not None and r["gate"][800:].mean() > 0.4


def test_adf_gate_false_alarms_rise_with_persistence():
    lo = false_alarm_rates(0.5, n_sims=10, seed=1)["coint_adf"]
    hi = false_alarm_rates(0.95, n_sims=10, seed=1)["coint_adf"]
    assert lo < 0.10 < hi                        # low power on slow spreads => constant alarms
