"""Precompute the synthetic study shown in the dashboard (seeded, reproducible).

Writes results/synthetic_study.json:
  * false-alarm rates of each drift gate on STATIONARY AR(1) spreads, by phi
  * 20-seed paired comparison, baseline vs KS/PSI-gated, with and without an injected break
  * the same baseline trades replayed under cost regimes R1..R4
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.costs import load_schedule
from src.gates.drift import false_alarm_rates
from src.strategy.backtest import StratParams, replay_regimes, run_variant
from src.strategy.simulate import simulate_pair

N, N_TRAIN, BREAK_AT, N_SEEDS = 1500, 500, 900, 20
S = load_schedule("config/cost_schedule.yaml")
P = StratParams()
GATE = dict(method="ks_or_psi", k=60)


def scenario(**sim_kw):
    rows, repl = [], {k: [] for k in ("R1", "R2", "R3", "R4")}
    for seed in range(N_SEEDS):
        df = simulate_pair(n=N, seed=seed, **sim_kw)
        b = run_variant(df, N_TRAIN, P, S, None)
        g = run_variant(df, N_TRAIN, P, S, GATE)
        for k, v in replay_regimes(b, df.index, S).items():
            repl[k].append((v["net_pnl"], v["total_costs"], v["gross_pnl"]))
        rows.append(dict(seed=seed, net_base=b["net_pnl"], net_gated=g["net_pnl"],
                         mdd_base=b["max_drawdown_pct_capital"], mdd_gated=g["max_drawdown_pct_capital"],
                         cvar_base=b["cvar95_daily_pct"], cvar_gated=g["cvar95_daily_pct"],
                         trades_base=b["n_trades"], trades_gated=g["n_trades"]))
    keys = ["net_base", "net_gated", "mdd_base", "mdd_gated", "cvar_base", "cvar_gated",
            "trades_base", "trades_gated"]
    summ = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    summ["share_seeds_gated_mdd_better"] = float(np.mean([r["mdd_gated"] > r["mdd_base"] for r in rows]))
    summ["share_seeds_gated_net_better"] = float(np.mean([r["net_gated"] > r["net_base"] for r in rows]))
    rep = {k: dict(net=float(np.mean([x[0] for x in v])), costs=float(np.mean([x[1] for x in v])),
                   gross=float(np.mean([x[2] for x in v]))) for k, v in repl.items()}
    return dict(summary=summ, per_seed=rows, replay_baseline=rep)


out = dict(config=dict(n=N, n_train=N_TRAIN, break_at=BREAK_AT, n_seeds=N_SEEDS, gate=GATE,
                       strat=P.__dict__, phi=0.90, sigma_s=0.008),
           no_break=scenario(),
           with_break=scenario(break_at=BREAK_AT, break_phi=1.0, break_jump=0.03),
           false_alarms={str(phi): false_alarm_rates(phi, n_sims=30) for phi in (0.0, 0.5, 0.9, 0.95)})
Path("results").mkdir(exist_ok=True)
Path("results/synthetic_study.json").write_text(json.dumps(out, indent=1))
print("wrote results/synthetic_study.json")
