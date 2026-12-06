# Exploration log (what was looked at, and when)

Purpose: so the paper can state exactly which data and results were seen before the
pre-registration freeze. Append entries; never edit old ones.

| Date | What was run / viewed | Data | Affected parameters? |
|---|---|---|---|
| 2026-12-02 | Prototype dashboard, cost engine, backtester and drift gates tested | SYNTHETIC only (seeded) | No real-market data seen. Defaults (z 2/0.25/4, window 60, hold 20, gate k=60) set before any real data |
| 2026-12-02 | Point-in-time Nifty 50 membership and industry groups built | Index change history (no prices) | None |
| 2026-12-02 | Synthetic gate comparison (KS/PSI vs cointegration-test gate), 30 seeds; found and fixed a simulation design flaw (transient shock mislabelled as level shift) | SYNTHETIC only | Gate parameters unchanged; ADF gate window/level are still the proposed 120 / 10% |
| 2026-12-04 | First live download; reviewed data-quality report: statuses and the dates/sizes of one-day moves above 25% for ADANIENT, INDUSINDBK, TMPV, TRENT, VEDL, ZEEL; confirmed causes from news and NSE documents | Real prices, data-quality information only | No strategy or P&L result seen. Note: INDUSINDBK 2025-03-11 and TMPV 2025-10-14 fall inside test folds; both are publicly documented events |
| 2026-12-06 | Built walk-forward runner; ran the full pipeline on the SYNTHETIC panel (fake prices on real symbols) | SYNTHETIC only | None. No real-data fold has been run |

## Rules
1. No real-market price or P&L result is viewed before `git tag prereg-v1`, except development-sandbox
   debugging on 2020-07-01 to 2022-06-30 with no performance figures recorded.
2. The dashboard's exploratory real-pair tab must not be used before the freeze. If used, log
   every pair and date range here and treat that data as burned.
3. After the freeze, each full run is logged with its config hash and git commit.
