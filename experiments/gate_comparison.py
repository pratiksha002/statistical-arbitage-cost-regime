"""Synthetic power study for H4 groundwork: KS/PSI gate vs cointegration-test (ADF) gate.

Detection is measured as EXCESS alert rate: share of evaluation days with an alert after the
break minus the share in a matched no-break run built from the same random numbers (common random
numbers). This separates real detection from background false alarms. Phases:
  early = days 0-59 after the break (windows still mixed pre/post break)
  late  = days 120-299 after the break (all gate windows fully post-break)
Also reports false-alarm rates on stationary spreads. Writes results/gate_comparison.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gates.drift import false_alarm_rates, raw_alerts
from src.strategy.backtest import calibrate_static, spread_and_z
from src.strategy.simulate import simulate_pair

N, N_TRAIN, BRK, N_SIMS = 1500, 500, 900, 30
METHODS = ["ks_or_psi", "coint_adf", "ks_naive"]
EARLY, LATE = np.arange(BRK, BRK + 60, 3), np.arange(BRK + 120, BRK + 300, 3)
BREAKS = {
    "Loses mean reversion (random walk)": dict(break_phi=1.0),
    "Permanent mean shift (3%), still mean-reverting": dict(break_phi=0.90, break_shift=0.03),
    "Volatility x3, still mean-reverting": dict(break_phi=0.90, break_sigma_mult=3.0),
    "Random walk plus jump": dict(break_phi=1.0, break_jump=0.03),
}


def spread_of(df):
    la, lb = np.log(df["A"].to_numpy()), np.log(df["B"].to_numpy())
    al, be = calibrate_static(la, lb, N_TRAIN)
    return spread_and_z(la, lb, al, be, 60)[0]


def shares(s, m):
    times = np.concatenate([EARLY, LATE])
    a = raw_alerts(s, N_TRAIN, 60, m, times=times)
    return a[EARLY].mean(), a[LATE].mean()


acc = {b: {m: {"early": [], "late": [], "early_c": [], "late_c": []} for m in METHODS} for b in BREAKS}
for seed in range(N_SIMS):
    ctrl = spread_of(simulate_pair(n=N, seed=seed))
    cs = {m: shares(ctrl, m) for m in METHODS}
    for b, kw in BREAKS.items():
        s = spread_of(simulate_pair(n=N, seed=seed, break_at=BRK, **kw))
        for m in METHODS:
            e, l = shares(s, m)
            acc[b][m]["early"].append(e); acc[b][m]["late"].append(l)
            acc[b][m]["early_c"].append(cs[m][0]); acc[b][m]["late_c"].append(cs[m][1])

out = {"config": dict(n=N, n_train=N_TRAIN, break_at=BRK, n_sims=N_SIMS, phi_before_break=0.90), "breaks": {}}
for b in BREAKS:
    out["breaks"][b] = {}
    for m in METHODS:
        a = acc[b][m]
        out["breaks"][b][m] = dict(
            alert_share_early=float(np.mean(a["early"])), alert_share_late=float(np.mean(a["late"])),
            control_early=float(np.mean(a["early_c"])), control_late=float(np.mean(a["late_c"])),
            excess_early=float(np.mean(np.array(a["early"]) - np.array(a["early_c"]))),
            excess_late=float(np.mean(np.array(a["late"]) - np.array(a["late_c"]))))
out["false_alarms"] = {str(phi): false_alarm_rates(phi, n_sims=30) for phi in (0.5, 0.9, 0.95)}
Path("results").mkdir(exist_ok=True)
Path("results/gate_comparison.json").write_text(json.dumps(out, indent=1))
print(f"{'break type':48s} {'method':10s} early(break/ctrl)  late(break/ctrl)  excess_late")
for b, d in out["breaks"].items():
    for m, v in d.items():
        print(f"{b:48s} {m:10s} {v['alert_share_early']:.2f}/{v['control_early']:.2f}        {v['alert_share_late']:.2f}/{v['control_late']:.2f}         {v['excess_late']:+.2f}")
print({p: {m: round(x, 3) for m, x in v.items() if m in METHODS} for p, v in out["false_alarms"].items()})
