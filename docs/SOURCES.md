# Cost schedule: sources and verification status

Segment modelled: NSE single-stock futures. Window: 2020-07-01 onward.
Status key: **PRIMARY** = read in an official NSE/SEBI/Government document.
**SECONDARY** = consistent across broker/news/advisory pages but official document not yet read.
**ASSUMPTION** = modelling choice, not a regulation.

| Item | Value / change | Effective | Status | Source |
|---|---|---|---|---|
| STT, sale of futures | 0.01% -> 0.0125% | 2023-04-01 | PRIMARY | NSE circular NSE/FATAX/56235 (2023-04-01): https://archives.nseindia.com/content/circulars/FATAX56235.pdf |
| STT, sale of futures | 0.0125% -> 0.02% | 2024-10-01 | SECONDARY | Finance Bill 2024 clause as quoted at https://taxguru.in/?p=924984 ; ICRA, Business Standard, Zerodha agree. TODO: fetch NSE circular 2/2024 (listed as a prior circular in the 2026 circular) |
| STT, sale of futures | 0.02% -> 0.05% | 2026-04-01 | PRIMARY | NSE circular NSE/FATAX/73524: https://nsearchives.nseindia.com/content/circulars/FATAX73524.pdf |
| STT before 2023 | 0.01% | to 2023-03-31 | PRIMARY | stated as the prior rate in circular 56235 above |
| NSE exchange charge + IPFT, equity futures | total Rs 183 per crore per side from 2024-10-01 (173 + 10); unchanged in total from 2026-03-01 (182.99 + 0.01) | 2024-10-01, 2026-03-01 | PRIMARY | NSE circular NSE/FA/73061 (2026-02-27): https://nsearchives.nseindia.com/content/circulars/FA73061.pdf |
| NSE exchange charge + IPFT, equity futures | Rs 200 per crore (top slab) Apr 2023 - Sep 2024; Rs 200.01 before Apr 2023 | to 2024-09-30 | SECONDARY | derived from circular 73061 text (Mar 2023 cut of Rs 10 offset by IPFT +9.99) and Zerodha bulletin (0.002% -> 0.0019%): https://zerodha.com/marketintel/bulletin/347967/revision-in-transaction-charges-and-stt-from-1st-april-2023 . Slab-wise by broker volume until Oct 2024, so actual cost for large brokers was lower by up to about Rs 17/crore. TODO: fetch NSE/FA/56129 (2023-03-24) |
| Stamp duty, futures | 0.002% on buy side | 2020-07-01 | SECONDARY | start date PRIMARY (PIB release https://pib.gov.in/PressReleasePage.aspx?PRID=1635399 ); rate via Zerodha, Upstox, Deloitte alert. TODO: confirm rate in NSE page https://www.nseindia.com/static/invest/first-time-investor-sebi-turnover-fees-stt-other-levies |
| SEBI turnover fee | 0.0001% = Rs 10 per crore | since 2019-04-03 | PRIMARY | SEBI notice SEBI/L.A.D.-N.R.O./G.N./2019/03 (22 Mar 2019), reproduced at https://www.cse-india.com/upload/cse_notice/REVISED_SEBI_TURNOVER_FEES.htm ; NSE circular FA40632 |
| GST | 18% on brokerage + exchange charges + SEBI fee | whole window | SECONDARY | broker charge pages (e.g. https://zerodha.com/charges). GST on SEBI fee from 2022-07-18; effect before that under 0.001 bps, ignored |
| Brokerage | min(Rs 20 per order, 0.03% of value) | n/a | ASSUMPTION | generic discount-broker model; sensitivity grid in cost_schedule.yaml |

## Resulting round-trip cost, one futures leg, Rs 1 crore notional (default broker model)

| Regime | STT on futures | One-leg round trip | Two-leg pair round trip | STT share |
|---|---|---|---|---|
| R1 (Jul 2020 - Mar 2023) | 0.0100% | 1.74 bps | 3.49 bps | 57% |
| R2 (Apr 2023 - Sep 2024) | 0.0125% | 1.99 bps | 3.99 bps | 63% |
| R3 (Oct 2024 - Mar 2026) | 0.0200% | 2.70 bps | 5.41 bps | 74% |
| R4 (Apr 2026 onward)     | 0.0500% | 5.70 bps | 11.41 bps | 88% |

Slippage is NOT included (tested separately on a 0-20 bps grid).

## Known modelling gaps (to resolve before backtesting)
1. **Expiry and physical settlement.** Single-stock futures expire monthly. A position held through expiry may trigger physical settlement and delivery-type STT, and rolling costs two extra orders per leg. The backtester must close or roll before expiry; verify current NSE settlement rules.
2. **STT rounding** to whole rupees per order is ignored.
3. **Pre-Oct 2024 exchange charges** depend on the broker's volume slab; Rs 200/crore is the top-slab figure.
