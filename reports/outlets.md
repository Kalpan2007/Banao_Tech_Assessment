# Outlet view: who is behind post-May fraud? (masked)

Labelled claims from 1 May to 30 Jun 2026: 1,431 claims from 360 outlets, 36 confirmed frauds worth Rs 67,123. Outlet names are masked (Outlet A, B ...); the key is kept privately by the data team.

**10 outlets account for every confirmed post-May fraud. The top 10 by fraud rupees explain 100.0% of post-May fraud Rs** while filing 5.3% of post-May claims (there are exactly 10 fraud outlets, so the top 10 is all of them).

## Top 10 outlets by post-May fraud rupees

| Outlet | Claims (May-Jun) | Share under Rs 2,000 | Share at Rs 1,900-1,999 | Confirmed frauds | Fraud Rs | Avg model score (May-Jun) | Claims Jul-Sep | Avg model score Jul-Sep |
|---|---|---|---|---|---|---|---|---|
| Outlet AN | 6 | 83.3% | 16.7% | 1 | 17,866 | 0.1% | 10 | 3.3% |
| Outlet D | 13 | 92.3% | 15.4% | 10 | 13,469 | 13.1% | 13 | 43.5% |
| Outlet H | 12 | 83.3% | 33.3% | 7 | 12,301 | 6.5% | 11 | 26.9% |
| Outlet J | 13 | 76.9% | 23.1% | 5 | 7,991 | 13.5% | 15 | 16.9% |
| Outlet L | 8 | 87.5% | 25.0% | 3 | 4,636 | 14.1% | 10 | 17.3% |
| Outlet K | 9 | 100.0% | 22.2% | 4 | 3,613 | 4.0% | 14 | 32.8% |
| Outlet M | 2 | 100.0% | 0.0% | 2 | 3,052 | 0.4% | 17 | 24.0% |
| Outlet O | 2 | 100.0% | 0.0% | 2 | 2,190 | 1.8% | 17 | 28.7% |
| Outlet T | 6 | 100.0% | 0.0% | 1 | 1,319 | 1.6% | 3 | 1.1% |
| Outlet AC | 5 | 60.0% | 0.0% | 1 | 686 | 1.8% | 2 | 2.1% |
| All other outlets (350) | 1,355 | 75.6% | 7.5% | 0 | 0 | 1.1% | 2,029 | 3.1% |

*Model score for May-Jun = out-of-time backtest score (May was scored by a model that had never seen the new pattern, which is why the May-Jun average is low even for outlets with many frauds). Jul-Sep score = predictions.csv.*

## What it tells us

- **Concentrated:** 10 outlets out of 360 active after May. Among confirmed frauds, this is a small, named list (in the private key), not a problem spread across the network. (Undetected fraud elsewhere cannot be ruled out.)
- **New outlets: a real risk marker, but a blanket rule would mostly hit honest partners.** 8 of the 10 fraud outlets were new (onboarded within a year): 8 of 45 new outlets (17.8%) had a confirmed fraud after May, vs 2 of 315 older outlets (0.6%). So Ritu is right that newness matters after May - but 37 of the 45 new outlets had no fraud, so checking all new partners would mostly hold honest ones. Targeting the outlets with a fraud record and the near-Rs-2,000 pattern is sharper.
- **Same fingerprint:** the fraud outlets file mostly small claims (median share under Rs 2,000: 89.9% vs 80.0% for outlets with no fraud) and many at Rs 1,900-1,999 (median 16.0% vs 0.0%).
- **Still active:** the top-10 outlets filed 112 claims in Jul-Sep 2026, with an average model score of 24.0% vs 4.1% for all test claims.
- **Suggested action for Ritu:** review by name (key held by the data team) the 7 outlets with 2 or more confirmed post-May frauds (Outlet D, Outlet H, Outlet J, Outlet K, Outlet L, Outlet M, Outlet O), and put their claims through an independent check (not the outlet's own inspection), rather than a blanket rule on all new partners. The evidence is weaker for the 3 outlets with a single fraud (Outlet AC, Outlet AN, Outlet T); watch them rather than act.
