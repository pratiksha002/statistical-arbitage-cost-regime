"""Walk-forward runner: ties together exclusions, training-only pair selection, the three strategy
variants (ungated, KS/PSI gate, cointegration gate) and cost replay under the four tax regimes.

For each fold: (1) drop symbols with data problems, (2) form same-industry pairs among Nifty 50 members
on the training end date, (3) select pairs on TRAINING data only, (4) trade each selected pair in the test
block under each variant, (5) re-price the same trades under R1..R4 and a slippage grid.
Pairs get equal notional (leg A = leg_notional each); no netting across pairs.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import pandas as pd

from src.costs import Schedule
from src.data.exclusions import usable_symbols
from src.pairs.selection import select_pairs
from src.pairs.walkforward import make_folds
from src.pipeline.config import RunConfig
from src.strategy.backtest import replay_regimes, run_variant
from src.universe import Universe


def _scenario_name(reg: str, s: float) -> str:
    return reg if s == 0 else f"{reg}_s{s:g}"


def run_walk_forward(panel: pd.DataFrame, universe: Universe, report: pd.DataFrame, events: pd.DataFrame,
                     schedule: Schedule, cfg: RunConfig,
                     coint_fn: Optional[Callable] = None, folds=None, log: Callable[[str], None] = lambda m: None) -> dict:
    folds = folds if folds is not None else make_folds(panel.index, cfg.first_test_start, cfg.test_months, cfg.min_test_days)
    sel_rows, ex_rows, fold_rows, trade_rows, pair_rows, daily_rows = [], [], [], [], [], []
    any_approx = False
    for fold in folds:
        usable, excl = usable_symbols(report, events, fold)
        if len(excl):
            ex_rows.append(excl.assign(fold=fold.k))
        cands_all = universe.candidate_pairs_on(fold.train_end.date())
        cands = [(a, b) for a, b in cands_all if a in usable and b in usable]
        train = panel.loc[(panel.index >= fold.train_start) & (panel.index <= fold.train_end)]
        sel = select_pairs(train, cands, cfg.selection, coint_fn)
        sel.insert(0, "fold", fold.k)
        dropped = [dict(fold=fold.k, a=a, b=b, reason="symbol excluded for data reasons", selected=False)
                   for a, b in cands_all if (a, b) not in set(cands)]
        sel_rows.append(sel)
        if dropped:
            sel_rows.append(pd.DataFrame(dropped))
        if sel["approx"].any():
            any_approx = True
            if cfg.require_statsmodels:
                raise RuntimeError("statsmodels is required for real runs (approximate fallback p-values were used). "
                                   "Install it with: pip install statsmodels")
        n_run, capital_total = 0, 0.0
        for r in sel[sel.selected].itertuples():
            sub = panel.loc[(panel.index >= fold.train_start) & (panel.index <= fold.test_end), [r.a, r.b]].dropna()
            sub.columns = ["A", "B"]
            n_train = int((sub.index <= fold.train_end).sum())
            if len(sub) - n_train < cfg.min_test_days:
                continue
            pair = f"{r.a}|{r.b}"
            n_run += 1
            for vname, gcfg in cfg.variants.items():
                res = run_variant(sub, n_train, cfg.strat, schedule, gcfg)
                if vname == "ungated":
                    capital_total += res["capital"]
                scen = {"actual": res}
                for s in cfg.slippage_grid:
                    for reg, summ in replay_regimes(res, sub.index, schedule, s).items():
                        scen[_scenario_name(reg, s)] = (summ, s)
                gate_closed = float(res["gate"][n_train:].mean()) if res["gate"] is not None else 0.0
                for sc, v in scen.items():
                    summ, s = (v, 0.0) if sc == "actual" else v
                    pair_rows.append(dict(fold=fold.k, pair=pair, variant=vname, scenario=sc, slippage_bps=s,
                                          n_trades=summ["n_trades"], gross_pnl=summ["gross_pnl"], total_costs=summ["total_costs"],
                                          net_pnl=summ["net_pnl"], capital=res["capital"], beta=res["beta"],
                                          half_life=r.half_life, p_value=r.p_value, gate_closed_share=gate_closed,
                                          n_test_days=len(sub) - n_train))
                    if s == 0:
                        dates = sub.index[n_train:]
                        daily_rows.append(pd.DataFrame(dict(fold=fold.k, pair=pair, variant=vname, scenario=sc,
                                                            date=dates, net_pnl=summ["net_daily"])))
                tr = res["trades"]
                if len(tr):
                    t = tr[["entry_idx", "exit_idx", "side", "z_entry", "reason", "hold", "gross"]].copy()
                    t["entry_date"], t["exit_date"] = sub.index[tr["entry_idx"]], sub.index[tr["exit_idx"]]
                    t["costs"] = tr["cost_open"] + tr["cost_close"] + tr["slip"]
                    t["net"] = tr["net"]
                    t.insert(0, "variant", vname); t.insert(0, "pair", pair); t.insert(0, "fold", fold.k)
                    trade_rows.append(t.drop(columns=["entry_idx", "exit_idx"]))
        fold_rows.append(dict(fold=fold.k, train_start=fold.train_start.date(), train_end=fold.train_end.date(),
                              test_start=fold.test_start.date(), test_end=fold.test_end.date(),
                              n_candidates=len(cands_all), n_tested=int(sel["p_value"].notna().sum()),
                              n_selected=int(sel["selected"].sum()), n_pairs_run=n_run, capital_total=capital_total,
                              n_symbols_excluded=int(excl["symbol"].nunique()) if len(excl) else 0))
        log(f"fold {fold.k}: candidates={len(cands_all)} tested={int(sel['p_value'].notna().sum())} selected={int(sel['selected'].sum())} run={n_run}")
    cat = lambda rows: pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return dict(selection=cat(sel_rows), exclusions=cat(ex_rows), fold_info=pd.DataFrame(fold_rows),
                trades=cat(trade_rows), pair_results=pd.DataFrame(pair_rows), daily=cat(daily_rows),
                info=dict(n_folds=len(folds), any_approx_pvalues=any_approx))
