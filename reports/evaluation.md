# Evidence report: does the fraud model work?

*Based on a monthly backtest: for April, May and June 2026, the model was trained only on claims from before that month and then scored that month's claims, exactly as it would have run live. 2,136 claims, 45 confirmed frauds.*

## Summary (5 lines)

1. **What it does:** gives every claim a chance of being fraud, and recommends a check only when the expected saving beats the cost of checking (Rs 260 per check plus Rs 380 goodwill if the claim is genuine).
2. **Money:** over Apr-Jun 2026 it would have saved **Rs 13,645** net, after all costs (95% range Rs -5,209 to Rs 48,489 - the range includes losing money), using 20 checks out of 120 available.
3. **How often it is wrong:** 13 of its 20 checks (65.0%) were genuine claims, and it missed 38 of 45 frauds (84.4%): 25 were at outlets with no confirmed fraud yet (including all 14 in May, the first month of the new pattern) and 10 were at known outlets but mostly small claims (9 of them under Rs 2,000), where a check would cost more than it was expected to save.
4. **Compared with today:** doing nothing saves Rs 0; a simple "outlet had a fraud in the last 60 days" rule, using only labels known at the start of each month, would have lost Rs 11,242.
5. **Caution:** this rests on 45 frauds; April's gain rests on just 2 caught claims, and June's calibration was adjusted after looking at June (see weaknesses).

## 1. Month by month

| Month | Claims | Frauds (Rs) | Checks | Frauds caught (Rs) | Genuine held | Net Rs | 95% range | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| Apr 2026 | 705 | 9 (Rs 36,986) | 9 | 2 (Rs 14,296) | 7 | **9,296** | -6,400 to 36,549 | 0.282 |
| May 2026 | 711 | 14 (Rs 21,450) | 5 | 0 (Rs 0) | 5 | **-3,200** | -6,400 to -640 | 0.013 |
| Jun 2026 | 720 | 22 (Rs 45,673) | 6 | 5 (Rs 9,489) | 1 | **7,549** | 1,721 to 15,568 | 0.446 |
| **Total** | 2,136 | 45 (Rs 104,109) | 20 | 7 (Rs 23,785) | 13 | **13,645** | -5,209 to 48,489 | 0.229 |

- **April's gain rests on 2 claims:** two caught frauds worth Rs 14,296 together (Rs 13,097 and Rs 1,199). If the larger one had been genuine, April would have been Rs -4,181 instead.
- **May lost money:** the May model was trained before the 1 May rule change and had never seen the new kind of fraud, so it ranked May's claims worse than random (PR-AUC near zero) and missed all 14 frauds.
- **June** is the most test-like month (its model has seen post-May claims). Its calibration was adjusted after seeing June's results (May left out of calibration), so June's money figure is optimistic.

## 2. Check rule vs "always check the top 40"

| Way of choosing checks | Checks | Frauds caught (Rs) | Genuine held | Precision | Recall (count / Rs) | Net Rs |
|---|---|---|---|---|---|---|
| Check rule (expected rupees > 0) | 20 | 7 (Rs 23,785) | 13 | 35.0% | 15.6% / 22.8% | **13,645** |
| Top 40 per month by fraud chance | 120 | 15 (Rs 34,938) | 105 | 12.5% | 33.3% / 33.6% | **-36,162** |

Using all 40 checks catches 8 more frauds (worth Rs 11,153 together) but holds 92 more genuine customers at Rs 640 each (Rs 380 goodwill + Rs 260 check), so it loses money. The check rule spends checks only where the rupees justify it.

## 3. Error analysis: what does it miss, and what does it wrongly flag?

**Missed frauds (38 of 45, under the check rule)**

- **No fraud record yet (25):** the outlet had no confirmed fraud before the label cutoff, so the model had nothing to go on. 14 of these are May's frauds: all from outlets that were new (onboarded within a year: 14 of 14), all auto-approved (14), 6 of them at Rs 1,900-1,999. Outlets: Outlet D, Outlet H, Outlet J, Outlet K, Outlet L, Outlet T. In June, once their May frauds were on record, 3 of these 6 outlets (Outlet D, Outlet H, Outlet J) had June frauds caught (5 of their 16 June frauds); Outlet K had June frauds but none caught; Outlet L, Outlet T filed no fraud in June.
- **Known outlet, scored high, but the claim was too small to justify a check (10):** fraud chance 5% or more, median amount Rs 1,253. At that size a check costs more than it is expected to save, so the rule skips it by design. 8 of them would be caught by "top 40".
- **Known outlet, low score (3):** outlet had a fraud record but this claim looked ordinary.
- In April, 5 missed frauds were one-offs at outlets with no fraud record (5 different outlets), amounts Rs 661 to Rs 9,323.

**False alarms (13 genuine claims checked under the check rule)**

- 12 were at outlets with a confirmed fraud record (outlets: Outlet AE, Outlet AQ, Outlet B, Outlet C, Outlet E, Outlet F, Outlet G, Outlet L, Outlet R): the model leans on outlet history, so a genuine claim from a known offender gets checked.
- 9 were large claims (Rs 5,000 or more; mostly Robot Vacuum): a big amount makes even a modest fraud chance worth checking.
- By month: Apr 7, May 5, Jun 1. Most false alarms are in April-May, when the model still followed the old pattern.
- Under "top 40" there are 105 false alarms; 65 of them at outlets with a fraud record, 64 under Rs 2,000.

## 4. Segments

| Segment | Claims | Frauds | Rule: checks / caught / false alarms | Rule precision | Rule recall | Top 40: checks / caught / false alarms |
|---|---|---|---|---|---|---|
| Claim under Rs 2,000 | 1,536 | 40 | 8 / 6 / 2 | 75.0% | 15.0% | 77 / 13 / 64 |
| Claim Rs 2,000 or more | 600 | 5 | 12 / 1 / 11 | 8.3% | 20.0% | 43 / 2 / 41 |
| New outlet (< 1 year) | 292 | 34 | 7 / 5 / 2 | 71.4% | 14.7% | 26 / 12 / 14 |
| Old outlet | 1,844 | 11 | 13 / 2 / 11 | 15.4% | 18.2% | 94 / 3 / 91 |
| Partner type: authorised_service_centre | 949 | 27 | 4 / 3 / 1 | 75.0% | 11.1% | 50 / 9 / 41 |
| Partner type: franchise | 760 | 16 | 15 / 4 / 11 | 26.7% | 25.0% | 64 / 6 / 58 |
| Partner type: freelance_technician | 427 | 2 | 1 / 0 / 1 | 0.0% | 0.0% | 6 / 0 / 6 |

**False alarms on clean outlets** (outlets with no fraud at all in Apr-Jun):

| Outlets | Outlets (count) | Claims | Checked by rule | Checked by top 40 |
|---|---|---|---|---|
| New and clean | 38 | 205 | 1 (0.5%) | 6 (2.9%) |
| Old and clean | 309 | 1,775 | 9 (0.5%) | 71 (4.0%) |

The model has no partner-age input, and clean new outlets are not checked more often than clean old ones - Ritu's worry about new partners is not built into it.

## 5. Are the fraud chances honest? (calibration)

If the model says 10%, about 10 in 100 such claims should be fraud.

| Model's fraud chance | Claims | Average predicted | Actually fraud | Frauds | Frauds expected (Σp) |
|---|---|---|---|---|---|
| < 0.5% | 1,339 | 0.2% | 1.6% | 22 | 2.3 |
| 0.5-1% | 329 | 0.7% | 0.3% | 1 | 2.4 |
| 1-2% | 222 | 1.4% | 1.4% | 3 | 3.1 |
| 2-5% | 158 | 2.9% | 1.3% | 2 | 4.5 |
| 5-10% | 40 | 6.8% | 7.5% | 3 | 2.7 |
| 10-20% | 27 | 14.7% | 22.2% | 6 | 4.0 |
| 20%+ | 21 | 44.7% | 38.1% | 8 | 9.4 |
| **All** | 2,136 | 1.33% | 2.11% | 45 | 28.4 |

Across all 2,136 claims the model expected 28.4 frauds and there were 45: it under-predicts overall, mainly because May's frauds were invisible to it. Within the higher buckets the rates are rough (few claims each).

## 6. Accuracy (shown only because it was asked for)

Treating "checked" as "predicted fraud", accuracy is **97.61%**. Calling every claim genuine scores 97.89% on these months and 98.73% on all training data. Accuracy cannot tell a useful model from doing nothing, which is why we judge it in rupees.

## 7. Known weaknesses

- **Few frauds:** 45 in the backtest (22 in June). Every figure is a range, not a promise.
- **New fraud patterns are invisible at first:** it missed every May fraud. It learns about an outlet only after that outlet's frauds are confirmed.
- **Depends on fresh investigation results:** with labels frozen at 1 Jul, August and September will be weaker than July (see expected_score.md).
- **June's money figure is optimistic:** the calibration change (leave May out) was chosen after looking at June. Ranking quality (PR-AUC) is not affected by that change.
- **Small frauds are skipped on purpose:** under Rs ~1,500 a check rarely pays at Rs 260 + Rs 380.
- **Labels can be noisy:** old Zoho records stored undecided cases as genuine.
