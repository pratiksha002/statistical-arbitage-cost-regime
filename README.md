# stat-arb-cost-regimes

**Does stat-arb survive India's tax hikes?** Cost-regime replay and drift-gated
pairs trading on NSE equities.

## Research question
When India raises its transaction taxes, how much of a pairs-trading strategy's
profit disappears, and can a simple KS/PSI drift gate protect it better than a
cointegration-test gate?

## Hypotheses (see `config/prereg.yaml`)
- **H1** Taxes and frictions eat most of the gross profit, more with each of four STT regimes.
- **H2** Frequent, small-gain pairs lose the most.
- **H3** A KS/PSI gate reduces drawdown and tail loss.
- **H4** The simple gate performs about as well as a cointegration-test gate.

## Status
Research design drafted (docs/DESIGN.md); point-in-time universe, validation, walk-forward and pair selection built. Step 1 done: dated cost schedule (`config/cost_schedule.yaml`, sources in `docs/SOURCES.md`) and cost engine (`src/costs/`) with tests. No results yet. Hypotheses and parameters are frozen in
`config/prereg.yaml` (tag `prereg-v1`) before any out-of-sample run.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
make test
```

## Next real step: data download and quality report
```bash
pip install -r requirements.txt
python -m pytest -q
python scripts/download_universe.py     # data quality only, no returns
python scripts/audit_adjustments.py     # raw vs adjusted close audit, dates only
```
Commit `results/data_quality.csv`; review every `flagged`, `no_data` and `download_failed` symbol
before running any pair selection. See docs/DESIGN.md and docs/EXPLORATION_LOG.md.

## Walk-forward experiment
```bash
python scripts/run_walkforward.py --synthetic   # safe pipeline check on fake prices, results/wf_synthetic/
python scripts/run_walkforward.py               # REAL data; refuses until prereg is frozen (docs/FREEZE_CHECKLIST.md)
```

## Prototype dashboard
```bash
pip install -r requirements.txt
python experiments/synthetic_study.py   # one-off, ~2 min; writes results/synthetic_study.json
streamlit run dashboard/app.py          # from the repository root
```
Tabs: overview, cost regimes, break-even lab, synthetic lab (cointegrated pair with an injected
break, ungated vs KS/PSI-gated, cost replay), and a clearly labelled EXPLORATORY real-pair preview
(needs `yfinance`, or upload a CSV with columns `date,A,B`). Synthetic results validate the
mechanism, not market performance.

## Layout
See `docs/BUILD_ORDER.md`. Principles: no look-ahead bias, costs as dated data,
every paper number generated from `results/`, dashboard only reads results.

## License
MIT
