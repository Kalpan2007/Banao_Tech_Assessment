# Findings: is it the new partners?

*Kestrel warranty claims, Apr 2025 to Jun 2026. 11,146 decided claims, 141 of them fraud (1.27%).
Every number comes from `src/explore.py`; the full tables, sample sizes and 95% intervals are in
[`explore_tables.md`](explore_tables.md). "New partner" means onboarded less than 12 months before the claim.
**(small sample)** marks a rate built on fewer than 100 claims or fewer than 5 frauds. Treat those as direction only.*

## Short answer

**No, not new partners as a group. The data fit a different story: a few specific outlets used the
1 May 2026 rule change (small claims auto-approved without inspection), and most of those outlets happen to be recently onboarded.**

- **Before 1 May 2026,** new partners had *less* fraud than established ones: 0.07% (1 in 1,390 claims, small sample)
  against 1.25% (104 in 8,325). The gap is clear (p < 0.001) even though the new-partner rate rests on one case.
- **After 1 May 2026, the picture reverses.** New partners: 16.0% (34 in 212). Old partners: 0.16% (2 in 1,219, small sample).
- **But only 8 of the 45 new partners active after May had any fraud. The other 37 had none.**
  Five outlets account for 29 of the 34 frauds (85%).
- **The 10 partners with fraud after May had no detected fraud before May** (0 in 165 claims, small sample),
  when their claims were still inspected. Then they had 36 frauds in 76 claims (small sample).
  This is weak evidence on its own, because about 1.8 frauds would be expected by chance and seeing none is not rare.

Partner age on its own is the wrong lens. Fraud lines up with **what can be claimed without a check**
(small, auto-approved claims) and with **a handful of specific outlets**. Timing and pattern point to the rule
change being used deliberately, but this data cannot prove intent.

That supports Meenal: "the same few outlets again and again" and "most of the new ones are fine".
Ritu is right that the post-May spike sits with newer partners, but flagging every new partner would hold
back 37 clean outlets for each 8 with fraud.

![New vs old partners within each period](new_vs_old_by_period.png)

## Top 5 findings

### 1. Fraud more than doubled after the 1 May 2026 auto-approval rule, and the rise is in small, uninspected claims
- Fraud rate went from **1.08% before 1 May 2026 to 2.52% after** (June alone: 3.06%).
  At the same time, inspection dropped from about 93% of claims to **22%**.
- After May, **claims under Rs 2,000 have 3.21% fraud (35/1,091). Claims of Rs 2,000 or more have 0.29%
  (1/340, small sample).** Before May it was the other way round: large claims had the most fraud (1.93%) and small claims 0.54%.
- Uninspected claims after May: 3.15% (35/1,112). Inspected: 0.31% (1/319, small sample).

![Fraud by month](fraud_by_month.png) ![Policy split](fraud_policy_split.png)

### 2. The pooled "new partners are twice as risky" number is misleading, because the effect flips between periods
- The logistic regression with main effects only (new partner, post-May, small claim, inspected) gives new partners
  an odds ratio of **2.0 (95% CI 1.35–2.93)**. That looks like "new partners are twice as risky".
- The 2.0 is an average of two opposite effects. The within-period rates show it directly:
  - **Before May:** new partners 0.07% (1/1,390, small sample) against old partners 1.25% (104/8,325). New partners are *lower* risk.
  - **After May:** new partners 16.0% (34/212) against old partners 0.16% (2/1,219, small sample). New partners are far *higher* risk.
- We do not quote a size for this flip from a regression. A model with a *new partner × post-May* term gives an unstable
  number, because only 1 of 1,390 pre-May new-partner claims is fraud ("near-separation"), so tiny changes move the
  estimate a lot. The two pairs of rates above are the evidence.
- This is a mix of confounding and *effect modification*. The new-partner effect depends on the period, and it lines up
  with the policy change. After May, new partners really are far riskier as a group, but that is driven by 8 outlets.
- After May, "inspected" and "small claim" are almost the same variable (correlation −0.94), so the model cannot separate
  them. The policy made small claims uninspected.

### 3. Fraud is concentrated in a few outlets, and they are different outlets before and after the rule change
- Only **51 of 366 active partners (13.9%)** have any fraud.
- Partners are ranked by fraud count, with ties broken by partner ID. **Top 5 partners: 38% of fraud claims and 47% of fraud
  rupees. Top 10: 63% / 77%. Top 20: 78% / 84%.** Total fraud is Rs 6,37,558.
- **The top 10 are mixed: 7 old and 3 new** at the time of their frauds.
  - Before May, the leaders were old franchises with large claims (Outlet A, Outlet B, Outlet C, Outlet F, Outlet E).
    The top 6 partners by fraud before May had 60 frauds in 177 claims before May, then **0 in 28 claims after (small sample)**.
  - After May, the leaders are recently onboarded outlets with small claims (Outlet D, Outlet H, Outlet J, Outlet K, Outlet L).
- **No partner has fraud in both periods.** These are two separate groups, not one group that spread.
- Partner type and city signals are mostly these few outlets:
  - Franchises show 2.0% fraud overall. Without the top 10 partners, franchises (0.52%) and authorised
    service centres (0.56%) look the same.
  - Pune drops from 4.25% to 0.93% (4 frauds, small sample) once its two top-10 outlets (Outlet D, Outlet G) are removed.

![Concentration](partner_concentration.png)

### 4. After May, fraud claims cluster just under the Rs 2,000 auto-approval line
- After May, **28% of fraud claims are between Rs 1,900 and 1,999, against 8% of genuine claims**.
  That band's fraud rate is **8.7% (10/115)**.
- **87 claims are for exactly Rs 1,995, and every one is from after May** (none before). 8 of them are fraud (9.2%, small sample).
  The amount itself is common: the 87 claims come from 77 different partners, and the 68 from old partners include no fraud.
  All 8 frauds come from new partners. So "just under Rs 2,000" is a useful signal, but most such claims are genuine.
- Before May, the Rs 1,900–1,999 band had 0 frauds in 150 claims (small sample).

![Amounts near threshold](amount_near_threshold.png)

### 5. Repeat-claim customers are the strongest claim-level signal; product and warranty timing show no clear effect
- Fraud rate by the customer's earlier claims: **0 → 0.78%, 1 → 1.80%, 2 → 5.42%, 3 or more → 21.3%** (10/47, small sample).
  The same rising pattern holds within the period before May (0.59% → 1.63% → 5.07% → 24.4%, the last on 10/41, small sample).
- **Product family is not a clear signal.** All seven families are between 0.94% and 1.67%, and their intervals overlap.
- **No evidence that claims near the end of the warranty are riskier.** Last 30 days: 1.04% (7 frauds, CI 0.50–2.13%);
  more than 90 days left: 1.25%. There are no claims on expired warranties.
- Photo missing is weak: 1.59% against 1.17% with a photo (p ≈ 0.1). The intervals overlap, and the direction is the same in both periods.

![Other signals](other_signals.png)

## Two checks that matter for the model

**Label noise (legacy Zoho vs CRM).** Both systems were compared in the months before May, under the same
inspection rules. Legacy has 1.00% fraud (46/4,606), CRM 1.15% (59/5,109), p = 0.46, so **there is no clear
difference**. CRM had 3.0% undecided cases before May. If Zoho hid the same share as 0, about **139 of the
4,606 legacy "genuine" labels are really unknown**. That is a small amount of noise, so legacy rows stay in, with the `is_legacy` flag.
![Legacy vs CRM](legacy_vs_crm.png)

**The test period looks like the post-May months, not like the full history.** Comparing test (Jul–Sep 2026) with train:

| | Test | Train after May | Train before May |
|---|---|---|---|
| Claims under Rs 2,000 | **77%** | 76% | 61% |
| Inspected | **21%** | 22% | 93% |
| From new partners | **17.7%** | 14.8% | 14.3% |

- Only **1,431 labelled claims (36 frauds)** come from the regime the test period is in. Validation on Apr–Jun 2026
  will therefore have high variance.
- 14 test partners (81 claims) **never appear in train**, so the model has no history for them.
- 112 test claims come from partners that had fraud after May.

![Train vs test](train_vs_test.png)

## What this means for the next steps (not decided yet)
- Partner history features (each partner's past claim count, past fraud rate, past share of small uninspected claims)
  are likely to matter most. They must use only claims **before** each claim's date. There is also a practical catch:
  in real life a fraud outcome is only known after an investigation, so a partner's "past fraud" lags behind.
- Use "new partner" only together with the policy period, never as a blanket penalty.
- Possible claim-level features: small and uninspected, amount just under Rs 2,000, customer prior claims.
- Small samples: post-May old-partner fraud (2 cases), inspected post-May claims (1 case), 3+ prior claims (47 claims),
  and the Rs 1,995 pattern (8 frauds). Treat these as directions, not precise rates.
