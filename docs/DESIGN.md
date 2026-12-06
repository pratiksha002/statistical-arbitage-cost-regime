# Research design (data, universe, splits, selection)

Status: DRAFT. Not frozen. Parameters CONFIRMED by the author on 2026-12-02: half-life range [2, 15] days;
Benjamini-Hochberg FDR q = 0.10 with top 10 pairs per fold; first test fold 2022-07-01 (2 years of training).
Parameters still marked PROPOSED are open. Freeze = copy into config/prereg.yaml
and `git tag prereg-v1` BEFORE any test fold is evaluated on real data.

## 1. Question and hypotheses
See README / config/prereg.yaml (H1-H4). Cost regimes R1-R4 are defined by the STT rate on futures
sales (0.0100%, 0.0125%, 0.0200%, 0.0500%); see docs/SOURCES.md.

## 2. Universe: point-in-time Nifty 50, same-industry pairs
* Membership on any date is rebuilt from the Dec-2025 list by applying the dated replacement events
  in data/universe/nifty50_changes.csv (15 events 2020-07 to 2026-09; every date has exactly 50 names).
  Nifty 50 eligibility requires NSE F&O trading, so members are F&O-eligible at that date.
* Why: using today's constituents would leave out the 13 stocks that exited since mid-2020 and
  include 13 that entered after growing, a survivorship/look-ahead bias that would also hide
  the breakdowns (e.g. HDFC merger, Vedanta, Zee) the drift gate is meant to catch.
* Pairs: all pairs within the same FIXED industry group (data/universe/symbols.csv, classified
  before any price data was viewed). Singletons are excluded. About 47-70 candidate pairs per date,
  so multiple-testing control is mandatory (section 5).
* Open risk: price history for delisted/merged tickers (HDFC, INFRATEL, VEDL after its demerger,
  ZEEL) may be missing or unreliable on yfinance. Rule: a symbol that fails validation or lacks
  the full training window is EXCLUDED FROM THAT FOLD and logged in results/exclusions.csv. Never
  patched, never silently dropped. The share excluded is reported in the paper.

* Selection date and relevance: pairs for a fold are formed among same-group members on the fold's
  TRAINING END date (point-in-time). A symbol can only affect results if it appears in such a pair for some
  fold (`relevant_symbols`). Singletons and stocks that left the index before the first fold (Vedanta, Zee,
  Infratel, GAIL, IOC) are irrelevant, so their data problems do not matter.

## 3. Data
* Adjusted daily closes (yfinance `auto_adjust=True`), 2020-07-01 to 2026-11-30 (uniform stamp
  duty starts 2020-07-01). Cash prices stand in for single-stock futures; costs use the futures
  schedule. Robustness: real F&O bhavcopy futures on a subset (to be done).
* Fold exclusion rule (src/data/exclusions.py, events in data/universe/data_events.csv): a symbol is
  excluded from a fold if it has no data, or a flagged jump inside [train_start, test_end] is unreviewed,
  or a reviewed event there is not 'keep'. Verdicts need a source. 'pending' counts as exclude. This looks
  at data-quality events only, never at returns, but it does use dates inside the test window (a data
  error invalidates a fold whatever the window), disclosed as a limitation.
* Vendor adjustment risk: the Trent jump (-0.405 log, exactly a 1:2 bonus factor) is dated 2026-01-01
  but the real ex-date was 2026-06-04, which suggests misdated vendor adjustment. scripts/audit_adjustments.py
  compares raw and adjusted closes for every relevant symbol to find such cases.
* Every series goes through src/data/validate.py. Known discontinuities that adjusted closes may
  not fix: HDFC/HDFC Bank merger (Jul 2023), Tata Motors demerger (Oct 2025), Reliance/Jio Financial
  demerger (Jul 2023), Bharti Infratel/Indus Towers merger (Nov 2020), ticker changes
  (TATAMOTORS->TMPV, Zomato->Eternal, Shriram Transport->Shriram Finance). Flagged jumps are
  reviewed once, documented in the exploration log, and handled by an exclusion rule, not by ad-hoc edits.

## 4. Walk-forward
* Expanding training window from 2020-07-01. Development sandbox = 2020-07-01 to 2022-06-30: code
  may be debugged here but no performance figures are reported or used for tuning.
* Test folds: six-month blocks from 2022-07-01 (9 folds, the last one 2026-07-01 to 2026-11-30).
  Folds fall in R1 (2022-07 to 2023-03), R2, R3 and R4 (2026-04 onward, about 8 months).
* Each fold: select pairs on its training window only; calibrate static hedge ratio and gate
  reference on that window only; trade the test block; positions are closed at fold end.
* Test folds are evaluated ONCE after the pre-registration freeze. Sensitivity analyses run after,
  and are labelled as such.

## 5. Pair selection (src/pairs/selection.py), PROPOSED parameters
1. >= 400 overlapping training days.
2. Engle-Granger p-value (statsmodels.coint, both orderings, take the larger).
3. Benjamini-Hochberg FDR across ALL candidate pairs tested in the fold, q = 0.10 (PROPOSED).
4. beta > 0 and half-life in [2, 15] days (PROPOSED; original spec said [2, 45], but the 20-day
   holding cap makes pairs with a half-life above ~15 days unlikely to revert in time).
5. Keep the 10 smallest p-values per fold (PROPOSED).
No filter uses profitability, spread width or cost-related quantities, so H2 is not pre-conditioned.

## 6. Trading and cost rules
As in the prototype (src/strategy/backtest.py): entry |z|>2, exit |z|<0.25, stop |z|>4, 60-day
z window, 20-day max hold, 1-day execution delay, dollar-neutral legs, costs per order from the
dated engine. Same trades are replayed under R1-R4 to isolate the cost effect.

## 7. Gates (H3, H4)
* none (baseline)
* KS/PSI gate: window-null calibrated KS or calibrated PSI, k=60, alpha=0.01, 5 PSI bins, 5-day release
* cointegration-test gate (BUILT, parameters PROPOSED): Dickey-Fuller test (constant, 1 lag) on the
  last 120 days of the spread with the TRAINING hedge ratio fixed; gate closes while the unit root is
  not rejected at 10%; 5-day release. (Fixed hedge ratio, so a plain DF test, not Engle-Granger.)
* Synthetic power study (experiments/gate_comparison.py, results/gate_comparison.json), groundwork for H4:
  measured as excess alert rate over a matched no-break run. KS/PSI and the cointegration gate detect
  lost mean reversion about equally (+0.60 vs +0.56); only KS/PSI sees a permanent mean shift (+0.76 vs
  +0.00); the cointegration gate false-alarms on 37% of windows at phi=0.9 (KS/PSI about 8%). These are
  properties of the simulation, not evidence about the real market.

## 8. Metrics and inference (PROPOSED)
* Per regime: net P&L, share of gross profit retained, Sharpe, max drawdown, CVaR95, trades.
* Confidence intervals: block bootstrap over folds/days (not i.i.d.), reported with every headline number.
* H1: retained-profit share by regime with CI. H2: regression of per-pair profit loss on trade
  frequency and gross edge per trade. H3/H4: paired differences in max drawdown and CVaR vs ungated
  and vs cointegration gate, with bootstrap CIs. All pairs and folds are reported, including failures.

## 9. Known limitations to state in the paper
Cash prices proxy futures; yfinance data quality; delisted-ticker coverage; hand-built industry
groups and membership table (verify against NSE press releases); BH assumes mild dependence;
retail short-selling and physical-settlement rules for single-stock futures; no intraday data.

## 10. Deviation policy
Any change to a frozen parameter after seeing test results is recorded in docs/EXPLORATION_LOG.md
as a deviation with date, reason and its effect, and reported in the paper.

## 11. Walk-forward runner (src/pipeline/, scripts/run_walkforward.py)
Per fold: drop symbols with data problems; form same-industry pairs among members on the training-end date;
select pairs on training data only; trade each selected pair in the test block under three variants (ungated,
KS/PSI gate, cointegration gate); re-price the SAME trades under R1-R4 and a slippage grid (0, 2, 5, 10, 20 bps).
Assumptions (PROPOSED, change before freezing if you disagree):
* Each selected pair gets equal notional (leg A = Rs 1 crore, leg B = beta x that); no netting across pairs.
* Capital deployed in a fold = sum over its pairs of leg_notional x (1 + beta). Portfolio daily return = total
  pair net P&L that day / that fold's capital; days with no pairs count as 0.
* Confidence intervals: moving-block bootstrap (10-day blocks, 1000 resamples, seed 42). Gate comparisons use
  a paired version (same resampled days for both series). 95% percentile intervals.
* Real-data runs are locked: `assert_frozen` requires prereg status 'frozen' and git tag prereg-v1. Real runs
  also require statsmodels (the numpy fallback p-values are for tests only). Every run writes
  results/<dir>/manifest.json (git commit, hashes of config, costs, events, data) and appends docs/RUN_LOG.md.
* Outputs: selection, exclusions, fold_info, trades, pair_results, daily_pnl, summary, gate_comparisons.
Not yet implemented: failure-mode classification of losing trades, the H2 regression, plots for the paper,
and a dashboard tab for walk-forward results.
