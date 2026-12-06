# Build order
1. [DONE] Dated cost engine + tests
2. [CODE DONE, UNTESTED ON LIVE DATA] Point-in-time universe + validation + walk-forward + pair selection (yfinance download and symbol availability still to verify)
3. [PROTOTYPE DONE] Plain backtester + look-ahead tests (pair selection on training data still to do)
4. Cost-regime replay (H1, H2)
5. [DONE ON SYNTHETIC DATA] KS/PSI gate and cointegration-test gate, power study (real-data runs still to do)
6. Execution calibration, F&O robustness check, dashboard, Makefile
7. Paper

8. [DONE ON SYNTHETIC DATA] Walk-forward runner, aggregation, bootstrap CIs, pre-registration lock
9. TODO: audit review, freeze (docs/FREEZE_CHECKLIST.md), real run, failure taxonomy, H2 analysis, dashboard tab, paper
