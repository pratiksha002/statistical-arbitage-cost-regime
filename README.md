# stat-arb-cost-regimes

**Does stat-arb survive India's tax hikes?** Cost-regime replay and drift-gated
pairs trading on NSE equities.

## Research question
When India raises its transaction taxes, how much of a pairs-trading strategy's
profit disappears, and can a simple KS/PSI drift gate protect it better than a
cointegration-test gate?

## Hypotheses (see `config/prereg.yaml`)
- **H1** Taxes and frictions eat most of the gross profit, more with each regime.
- **H2** Frequent, small-gain pairs lose the most.
- **H3** A KS/PSI gate reduces drawdown and tail loss.
- **H4** The simple gate performs about as well as a cointegration-test gate.

## Status
Setup stage. No results yet. Hypotheses and parameters are frozen in
`config/prereg.yaml` (tag `prereg-v1`) before any out-of-sample run.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
make test
```

## Layout
See `docs/BUILD_ORDER.md`. Principles: no look-ahead bias, costs as dated data,
every paper number generated from `results/`, dashboard only reads results.

## License
MIT
