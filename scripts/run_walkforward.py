"""Run the full walk-forward experiment and write results + a manifest.

    python scripts/run_walkforward.py --synthetic        # pipeline check on FAKE data (safe, any time)
    python scripts/run_walkforward.py                    # REAL data; refuses unless prereg is frozen and tagged
    python scripts/run_walkforward.py --allow-unfrozen   # REAL data anyway; logged as UNFROZEN (burns held-out data)

Real data needs: data/raw/panel.csv, results/data_quality.csv (from scripts/download_universe.py) and statsmodels.
"""
import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis.aggregate import gate_comparisons, portfolio_returns, summarize_walk_forward
from src.costs import load_schedule
from src.pipeline.config import assert_frozen, config_hash, file_sha256, git_commit, load_run_config
from src.pipeline.runner import run_walk_forward
from src.pipeline.synthetic import make_clean_report, make_synthetic_panel
from src.universe import load_universe

ap = argparse.ArgumentParser()
ap.add_argument("--synthetic", action="store_true", help="use a fake panel (safe)")
ap.add_argument("--allow-unfrozen", action="store_true", help="run on real data without the prereg lock (logged)")
ap.add_argument("--folds", type=int, default=None, help="only the first N folds (debugging)")
ap.add_argument("--resamples", type=int, default=None, help="override bootstrap resamples")
args = ap.parse_args()

cfg = load_run_config("config/params.yaml")
U = load_universe()
schedule = load_schedule("config/cost_schedule.yaml")
events = pd.read_csv("data/universe/data_events.csv")
mode = "synthetic" if args.synthetic else ("real_UNFROZEN" if args.allow_unfrozen else "real")

if args.synthetic:
    panel, report = make_synthetic_panel(), make_clean_report(U)
    cfg = type(cfg)(**{**cfg.__dict__, "require_statsmodels": False})     # fallback p-values acceptable for a pipeline check
    out = Path("results/wf_synthetic")
    panel_hash = "synthetic"
else:
    if not args.allow_unfrozen:
        assert_frozen("config/prereg.yaml")
    panel = pd.read_csv("data/raw/panel.csv", index_col=0, parse_dates=True)
    report = pd.read_csv("results/data_quality.csv").fillna({"jump_dates": ""})
    out = Path("results/wf")
    panel_hash = file_sha256("data/raw/panel.csv")
out.mkdir(parents=True, exist_ok=True)

from src.pairs.walkforward import make_folds
folds = make_folds(panel.index, cfg.first_test_start, cfg.test_months, cfg.min_test_days)
if args.folds:
    folds = folds[:args.folds]
print(f"mode={mode}  folds={len(folds)}  symbols in panel={panel.shape[1]}")
res = run_walk_forward(panel, U, report, events, schedule, cfg, folds=folds, log=print)

for k in ("selection", "exclusions", "fold_info", "trades", "pair_results"):
    res[k].to_csv(out / f"{k}.csv", index=False)
res["daily"].to_csv(out / "daily_pnl.csv.gz", index=False)
n_boot = args.resamples or cfg.bootstrap_resamples
rets = portfolio_returns(res["daily"], res["pair_results"], res["fold_info"], panel.index)
summ = summarize_walk_forward(rets, res["pair_results"], cfg.bootstrap_block_days, n_boot, cfg.seed)
comp = gate_comparisons(rets, "actual", cfg.bootstrap_block_days, n_boot, cfg.seed)
summ.to_csv(out / "summary.csv", index=False)
comp.to_csv(out / "gate_comparisons.csv", index=False)
manifest = dict(mode=mode, run_time=datetime.now().isoformat(timespec="seconds"), git_commit=git_commit(),
                config_hash=config_hash(cfg), params_sha256=file_sha256("config/params.yaml"),
                cost_schedule_sha256=file_sha256("config/cost_schedule.yaml"),
                data_events_sha256=file_sha256("data/universe/data_events.csv"), panel_sha256=panel_hash,
                prereg_sha256=file_sha256("config/prereg.yaml"), python=platform.python_version(),
                n_folds=len(folds), pairs_run=int(res["fold_info"]["n_pairs_run"].sum()),
                any_approx_pvalues=res["info"]["any_approx_pvalues"])
(out / "manifest.json").write_text(json.dumps(manifest, indent=1))
with open("docs/RUN_LOG.md", "a", encoding="utf-8") as f:
    if f.tell() == 0:
        f.write("# Run log (appended automatically by scripts/run_walkforward.py)\n\n")
    f.write(f"- {manifest['run_time']} mode={mode} commit={manifest['git_commit']} config={manifest['config_hash']} "
            f"folds={len(folds)} pairs_run={manifest['pairs_run']} approx_pvalues={manifest['any_approx_pvalues']}\n")
print("\nWrote", out)
show = summ[summ.scenario.isin(["actual", "R1", "R4"])][["variant", "scenario", "trades", "gross_pnl", "total_costs", "net_pnl", "retained_share"]]
print(show.to_string(index=False))
