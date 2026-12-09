# Features (Step 4)

All features come from one function, `build_features(claims, history, label_cutoff)` in `src/features.py`, used by training, prediction and the API.

- **Train rows:** 11,146 labelled claims (Apr 2025 - Jun 2026), 141 frauds. Built the deployment way: each calendar quarter uses `label_cutoff` = the first day of that quarter, so label features are 0-3 months stale, exactly as for validation (Apr-Jun 2026, cutoff 1 Apr 2026) and test (Jul-Sep 2026, cutoff 1 Jul 2026).
- **Test rows:** 2,252 claims, cutoff 1 Jul 2026. Missing values in test features: **0**.
- **History** = every submitted claim (13,600: train incl. 202 undecided, plus test). Unlabelled claims count as partner activity, never as labels.
- **Not used:** is_fraud, resubmission_count, first_submitted_at, source / is_legacy, claim_id, calendar month, partner_id itself, city. `tests/test_features.py` shows that changing is_fraud, resubmission_count, first_submitted_at, source / is_legacy or claim_id never changes a feature. City and calendar month are not inputs at all. partner_id is used only as the key to look up the partner's own history, never as a feature value.

## 1. Every feature and why it is known at submission time

| # | Feature | Group | What it is | Known at submission? |
|---|---|---|---|---|
| 1 | `claim_amount_inr` | 1 claim | Claim amount (Rs) | yes - typed on the claim form |
| 2 | `amount_to_list_price` | 1 claim | Claim amount ÷ product list price | yes - claim form + product catalogue |
| 3 | `near_threshold` | 1 claim | Amount Rs 1,900-1,999 (just under the auto-approve limit) | yes - from the amount |
| 4 | `after_policy_change` | 1 claim | Submitted on/after 1 May 2026 (policy regime, not a month) | yes - submission date vs a published policy date |
| 5 | `auto_approved` | 1 claim | Under Rs 2,000 AND on/after 1 May 2026 (no inspection needed) | yes - amount + date + policy §5 |
| 6 | `warranty_used` | 1 claim | days_since_purchase ÷ warranty length | yes - claim form + product warranty months |
| 7 | `near_warranty_end` | 1 claim | In the last 10% of the warranty | yes - from warranty_used |
| 8 | `photo_attached` | 1 claim | Photo attached (Y=1) | yes - part of the submission |
| 9 | `partner_inspected` | 1 claim | Partner inspected the unit (Y=1) | yes - part of the submission |
| 10 | `inspector_note_present` | 1 claim | Inspector note filled in | yes (assumed) - partner's inspector note on the claim; text has no outcome words (checked below) |
| 11 | `customer_prior_claims` | 1 claim | Customer's earlier claims (given on the claim) | yes - field on the claim |
| 12 | `family` | 1 claim | Product family | yes - from the SKU |
| 13 | `partner_type` | 1 claim | ASC / franchise / freelance | yes - partner record |
| 14 | `partner_age_days` | 1 claim | Days since partner onboarding, at claim date | yes - partner record + claim date |
| 15 | `new_partner` | 1 claim | Partner onboarded < 365 days before the claim | yes - from partner_age_days |
| 16 | `serial_format` | 1 claim | How the serial was typed: standard / lowercase / hyphen / leading space | yes - raw serial on the claim |
| 17 | `serial_seen_before` | 1 claim | Earlier claims (any partner) with the same cleaned serial | yes - only claims submitted strictly before this one |
| 18 | `kw_water` | 1 claim | Description mentions leak/water | yes - claim description |
| 19 | `kw_display` | 1 claim | Description mentions display/indicator/remote | yes - claim description |
| 20 | `kw_heat_smell` | 1 claim | Description mentions heat/burn/smell | yes - claim description |
| 21 | `kw_motor_noise` | 1 claim | Description mentions motor/jam/noise/blade | yes - claim description |
| 22 | `kw_power` | 1 claim | Description mentions power/charging/MCB/trip | yes - claim description |
| 23 | `p_claims_30d` | 2 partner behaviour | Partner's claims in the previous 30 days | yes - earlier claims only, no labels |
| 24 | `p_claims_90d` | 2 partner behaviour | Partner's claims in the previous 90 days | yes - earlier claims only, no labels |
| 25 | `p_small_share_90d` | 2 partner behaviour | Share of partner's last-90-day claims under Rs 2,000 (smoothed, 5 pseudo-claims at the all-partner share) | yes - earlier claims only, no labels |
| 26 | `p_near_threshold_share_90d` | 2 partner behaviour | Share of partner's last-90-day claims at Rs 1,900-1,999 (smoothed) | yes - earlier claims only, no labels |
| 27 | `p_no_photo_share_90d` | 2 partner behaviour | Share of partner's last-90-day claims without a photo (smoothed) | yes - earlier claims only, no labels |
| 28 | `p_volume_jump` | 2 partner behaviour | (claims last 30 days + 1) ÷ (average per 30 days over days 30-210 before + 1) | yes - earlier claims only, no labels |
| 29 | `p_labelled_claims` | 3 partner label history | Partner's decided claims before the label cutoff | yes - frozen label cutoff |
| 30 | `p_past_frauds` | 3 partner label history | Partner's confirmed frauds before the label cutoff | yes - frozen label cutoff |
| 31 | `p_fraud_rate_smoothed` | 3 partner label history | (frauds + 20 × overall rate) ÷ (decided claims + 20) | yes - frozen label cutoff |
| 32 | `p_recent_frauds` | 3 partner label history | Partner's confirmed frauds in the 90 days before the label cutoff | yes - frozen label cutoff |

## 2. How strong is each feature on its own? ("too good to be true" screen)

Single-feature ROC-AUC (0.5 = useless, 1 = perfect) and PR-AUC (fraud base rate = 0.013 all train, 0.025 May-Jun). Direction: + means higher value = more fraud. Flag ⚠ = ROC-AUC ≥ 0.8 in either window, or a bucket with ≥ 25% fraud and ≥ 30 claims. May-Jun has only 36 frauds, so its numbers are noisy.

| Feature | ROC-AUC all train | PR-AUC all train | ROC-AUC May-Jun | PR-AUC May-Jun | Dir | Flag |
|---|---|---|---|---|---|---|
| `claim_amount_inr` | 0.647 | 0.030 | 0.509 | 0.025 | + |  |
| `amount_to_list_price` | 0.705 | 0.055 | 0.515 | 0.038 | + |  |
| `near_threshold` | 0.524 | 0.014 | 0.601 | 0.042 | + |  |
| `after_policy_change` | 0.564 | 0.016 | 0.500 | 0.025 | + |  |
| `auto_approved` | 0.576 | 0.017 | 0.608 | 0.032 | + |  |
| `warranty_used` | 0.531 | 0.014 | 0.689 | 0.047 | − |  |
| `near_warranty_end` | 0.508 | 0.013 | 0.545 | 0.028 | − |  |
| `photo_attached` | 0.529 | 0.014 | 0.517 | 0.026 | − |  |
| `partner_inspected` | 0.580 | 0.017 | 0.600 | 0.031 | − |  |
| `inspector_note_present` | 0.555 | 0.015 | 0.584 | 0.030 | − |  |
| `customer_prior_claims` | 0.663 | 0.056 | 0.560 | 0.033 | + |  |
| `family` | (categorical - see buckets) | | | | |  |
| `partner_type` | (categorical - see buckets) | | | | |  |
| `partner_age_days` | 0.506 | 0.017 | 0.870 | 0.119 | − | ⚠ |
| `new_partner` | 0.553 | 0.015 | 0.908 | 0.153 | + | ⚠ |
| `serial_format` | (categorical - see buckets) | | | | |  |
| `serial_seen_before` | 0.520 | 0.013 | 0.516 | 0.026 | + |  |
| `kw_water` | 0.519 | 0.013 | 0.509 | 0.026 | + |  |
| `kw_display` | 0.505 | 0.013 | 0.523 | 0.026 | + |  |
| `kw_heat_smell` | 0.511 | 0.013 | 0.518 | 0.026 | + |  |
| `kw_motor_noise` | 0.509 | 0.013 | 0.545 | 0.028 | − |  |
| `kw_power` | 0.525 | 0.013 | 0.531 | 0.027 | − |  |
| `p_claims_30d` | 0.541 | 0.022 | 0.778 | 0.238 | + |  |
| `p_claims_90d` | 0.576 | 0.068 | 0.840 | 0.478 | + | ⚠ |
| `p_small_share_90d` | 0.573 | 0.016 | 0.533 | 0.035 | − |  |
| `p_near_threshold_share_90d` | 0.535 | 0.023 | 0.616 | 0.075 | + |  |
| `p_no_photo_share_90d` | 0.514 | 0.018 | 0.545 | 0.074 | + |  |
| `p_volume_jump` | 0.508 | 0.012 | 0.689 | 0.045 | − |  |
| `p_labelled_claims` | 0.502 | 0.012 | 0.774 | 0.065 | + |  |
| `p_past_frauds` | 0.663 | 0.079 | 0.551 | 0.028 | + |  |
| `p_fraud_rate_smoothed` | 0.665 | 0.091 | 0.686 | 0.042 | + |  |
| `p_recent_frauds` | 0.664 | 0.097 | 0.520 | 0.026 | + | ⚠ |

### Flagged features - are they too good to be true?

Flagged: `partner_age_days`, `new_partner`, `p_claims_90d`, `p_recent_frauds`.

- **`new_partner` / `partner_age_days`** - strong only after May: new partners 34/212 fraud vs old 2/1219 in May-Jun, but over all train new partners are 35/1602 (2.2%) vs old 106/9544 (1.1%). Not leakage (onboarding date is known), but all May-Jun fraud comes from only 10 partners, and the new-partner fraud from 8 of the 45 new partners active then - most new partners are fine (Step 2). Risk: the model learns "new = fraud". Keep it, but only next to the policy-period features, and check the reasons it gives.
- **`p_claims_90d`** - busy partners: in May-Jun, partners with 10+ claims in the previous 90 days had 26/133 fraud. Uses no labels and only earlier claims, so it is not leakage; it is Meenal's "the same few outlets repeat". Fragile because it rests on a handful of outlets.
- **`p_past_frauds` / `p_recent_frauds` / `p_fraud_rate_smoothed`** - partners with 5+ past frauds: 25/118 (21%) fraud; 2+ recent frauds: 38/136 (28%). These use labels, so they are the main leakage risk. There is no look-ahead on submission date: labels stop at the frozen cutoff and before the claim's own day (unit-tested). **Caveat:** the data has no decision date for a label, so a claim submitted just before the cutoff may not really have been decided by then; validation may therefore be slightly optimistic for these features. They are much weaker in May-Jun (see table): the 7 outlets with 3+ frauds before April had 0 frauds in 34 May-Jun claims (small sample), and 36 of the 36 May-Jun frauds came from partners with no earlier confirmed fraud. Label history looks backward; behaviour features react sooner.
- **Not flagged but worth knowing:** `inspector_note_present` overlaps with `partner_inspected`: uninspected claims with a note = 0; inspected claims with a blank note = 1,189 (train). So it adds a little beyond `partner_inspected`, no more; `after_policy_change` is a regime flag, the same for every test claim (all are after 1 May 2026), so it only helps the model learn the old regime separately.
- **`customer_prior_claims`** - 3+ earlier claims: 10/47 (21%) fraud (small sample). We take this field as given on the claim. If Kestrel's system back-fills it later, it could count claims made AFTER this one - worth confirming with Tanmay (Data/IT) before relying on it.

## 3. Text fields: outcome-word check

Searched 8,730 inspector notes and 13,600 descriptions (train + test) for: fraud, fake, reject, denied, decline, suspicious, suspect, investigat, chargeback, blacklist, recover, not genuine, tamper, forged, duplicate, bogus, scam, penalt.
- Hits in inspector notes: **0**. Hits in descriptions: **0**.
- The notes are 7 fixed phrases. We assume (the pack does not say) they are written by the partner's inspector at submission; every uninspected claim has a blank note, which fits that. Words like "confirmed" and "approved" ("Photos match fault, approved") describe the inspector's view of the FAULT, not Kestrel's fraud decision. That phrase's fraud rate is below the overall rate.
- Fraud rate by note (train): no phrase stands out, and the blank note has the highest rate, so the text does not leak the outcome:

| Inspector note | Claims | Frauds | Fraud rate |
|---|---|---|---|
| (blank) | 2,982 | 53 | 1.78% |
| Customer has bill, serial verified | 1,233 | 15 | 1.22% |
| Photos match fault, approved | 1,186 | 10 | 0.84% |
| PCB replaced under warranty | 1,176 | 16 | 1.36% |
| Minor fault, part swapped | 1,171 | 20 | 1.71% |
| Heating element open circuit | 1,157 | 6 | 0.52% |
| Motor winding failure confirmed | 1,132 | 10 | 0.88% |
| Unit inspected, fault confirmed | 1,109 | 11 | 0.99% |

Only `inspector_note_present` (filled in or not) is used as a feature, not the phrase itself.

## 4. Fraud rate by bucket (train) and share of test claims

"small" = fewer than 100 claims or fewer than 5 frauds in the bucket - treat the rate as a rough hint. "Test share" shows how test (Jul-Sep 2026) differs from train.

**`claim_amount_inr`** - Claim amount (Rs)

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| < 1,000 | 3,681 | 22 | 0.60% | 28.1% |  |
| 1,000-1,899 | 3,073 | 35 | 1.14% | 41.1% |  |
| 1,900-1,999 | 265 | 10 | 3.77% | 7.8% |  |
| 2,000-4,999 | 2,488 | 40 | 1.61% | 13.9% |  |
| 5,000-9,999 | 1,222 | 12 | 0.98% | 6.7% |  |
| 10,000+ | 417 | 22 | 5.28% | 2.4% |  |

**`amount_to_list_price`** - Claim amount ÷ product list price

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| < 0.15 | 1,299 | 11 | 0.85% | 20.7% |  |
| 0.15-0.25 | 3,307 | 24 | 0.73% | 25.2% |  |
| 0.25-0.35 | 2,783 | 15 | 0.54% | 20.8% |  |
| 0.35-0.5 | 2,348 | 14 | 0.60% | 18.8% |  |
| 0.5+ | 1,409 | 77 | 5.46% | 14.4% |  |

**`near_threshold`** - Amount Rs 1,900-1,999 (just under the auto-approve limit)

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 10,881 | 131 | 1.20% | 92.2% |  |
| 1 | 265 | 10 | 3.77% | 7.8% |  |

**`after_policy_change`** - Submitted on/after 1 May 2026 (policy regime, not a month)

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 9,715 | 105 | 1.08% | 0.0% |  |
| 1 | 1,431 | 36 | 2.52% | 100.0% |  |

**`auto_approved`** - Under Rs 2,000 AND on/after 1 May 2026 (no inspection needed)

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 10,055 | 106 | 1.05% | 23.0% |  |
| 1 | 1,091 | 35 | 3.21% | 77.0% |  |

**`warranty_used`** - days_since_purchase ÷ warranty length

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| < 0.25 | 2,672 | 42 | 1.57% | 25.3% |  |
| 0.25-0.5 | 2,906 | 38 | 1.31% | 24.9% |  |
| 0.5-0.75 | 2,818 | 26 | 0.92% | 26.3% |  |
| 0.75-0.9 | 1,776 | 25 | 1.41% | 14.7% |  |
| 0.9+ | 974 | 10 | 1.03% | 8.8% |  |

**`near_warranty_end`** - In the last 10% of the warranty

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 10,172 | 131 | 1.29% | 91.2% |  |
| 1 | 974 | 10 | 1.03% | 8.8% |  |

**`photo_attached`** - Photo attached (Y=1)

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 2,448 | 39 | 1.59% | 22.2% |  |
| 1 | 8,698 | 102 | 1.17% | 77.8% |  |

**`partner_inspected`** - Partner inspected the unit (Y=1)

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 1,793 | 45 | 2.51% | 78.7% |  |
| 1 | 9,353 | 96 | 1.03% | 21.3% |  |

**`inspector_note_present`** - Inspector note filled in

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 2,982 | 53 | 1.78% | 81.2% |  |
| 1 | 8,164 | 88 | 1.08% | 18.8% |  |

**`customer_prior_claims`** - Customer's earlier claims (given on the claim)

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 8,192 | 64 | 0.78% | 74.7% |  |
| 1 | 2,501 | 45 | 1.80% | 21.2% |  |
| 2 | 406 | 22 | 5.42% | 3.8% |  |
| 3+ | 47 | 10 | 21.28% | 0.4% | small |

**`family`** - Product family

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| Air Fryer | 1,590 | 20 | 1.26% | 14.6% |  |
| Ceiling Fan | 1,603 | 16 | 1.00% | 12.5% |  |
| Induction Cooktop | 1,589 | 20 | 1.26% | 15.1% |  |
| Mixer Grinder | 1,603 | 20 | 1.25% | 13.1% |  |
| Robot Vacuum | 1,621 | 27 | 1.67% | 14.3% |  |
| Room Heater | 1,592 | 15 | 0.94% | 14.3% |  |
| Water Purifier | 1,548 | 23 | 1.49% | 16.1% |  |

**`partner_type`** - ASC / franchise / freelance

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| authorised_service_centre | 5,127 | 52 | 1.01% | 48.1% |  |
| franchise | 3,829 | 77 | 2.01% | 33.1% |  |
| freelance_technician | 2,190 | 12 | 0.55% | 18.8% |  |

**`partner_age_days`** - Days since partner onboarding, at claim date

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| < 180 | 702 | 27 | 3.85% | 10.8% |  |
| 180-364 | 900 | 8 | 0.89% | 6.9% |  |
| 365-729 | 2,574 | 13 | 0.51% | 13.8% |  |
| 730+ | 6,970 | 93 | 1.33% | 68.5% |  |

**`new_partner`** - Partner onboarded < 365 days before the claim

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 9,544 | 106 | 1.11% | 82.3% |  |
| 1 | 1,602 | 35 | 2.18% | 17.7% |  |

**`serial_format`** - How the serial was typed: standard / lowercase / hyphen / leading space

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| hyphen | 985 | 19 | 1.93% | 8.7% |  |
| leading_space | 1,021 | 3 | 0.29% | 9.3% | small |
| lowercase | 1,343 | 19 | 1.41% | 11.7% |  |
| standard | 7,797 | 100 | 1.28% | 70.3% |  |

**`serial_seen_before`** - Earlier claims (any partner) with the same cleaned serial

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 6,948 | 81 | 1.17% | 33.4% |  |
| 1 | 3,001 | 47 | 1.57% | 34.2% |  |
| 2 | 927 | 9 | 0.97% | 21.0% |  |
| 3+ | 270 | 4 | 1.48% | 11.4% | small |

**`kw_water`** - Description mentions leak/water

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 10,227 | 124 | 1.21% | 92.2% |  |
| 1 | 919 | 17 | 1.85% | 7.8% |  |

**`kw_display`** - Description mentions display/indicator/remote

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 8,324 | 104 | 1.25% | 75.4% |  |
| 1 | 2,822 | 37 | 1.31% | 24.6% |  |

**`kw_heat_smell`** - Description mentions heat/burn/smell

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 9,322 | 115 | 1.23% | 82.6% |  |
| 1 | 1,824 | 26 | 1.43% | 17.4% |  |

**`kw_motor_noise`** - Description mentions motor/jam/noise/blade

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 8,336 | 108 | 1.30% | 74.4% |  |
| 1 | 2,810 | 33 | 1.17% | 25.6% |  |

**`kw_power`** - Description mentions power/charging/MCB/trip

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 8,375 | 113 | 1.35% | 75.4% |  |
| 1 | 2,771 | 28 | 1.01% | 24.6% |  |

**`p_claims_30d`** - Partner's claims in the previous 30 days

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 1,419 | 18 | 1.27% | 13.5% |  |
| 1-2 | 5,525 | 63 | 1.14% | 52.5% |  |
| 3-4 | 3,281 | 34 | 1.04% | 27.5% |  |
| 5+ | 921 | 26 | 2.82% | 6.5% |  |

**`p_claims_90d`** - Partner's claims in the previous 90 days

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0-3 | 2,229 | 19 | 0.85% | 17.8% |  |
| 4-6 | 4,016 | 46 | 1.15% | 43.7% |  |
| 7-9 | 3,429 | 41 | 1.20% | 27.4% |  |
| 10+ | 1,472 | 35 | 2.38% | 11.2% |  |

**`p_small_share_90d`** - Share of partner's last-90-day claims under Rs 2,000 (smoothed, 5 pseudo-claims at the all-partner share)

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| < 0.40 | 276 | 3 | 1.09% | 0.0% | small |
| 0.40-0.55 | 2,715 | 44 | 1.62% | 2.0% |  |
| 0.55-0.70 | 5,691 | 73 | 1.28% | 22.1% |  |
| 0.70+ | 2,464 | 21 | 0.85% | 75.9% |  |

**`p_near_threshold_share_90d`** - Share of partner's last-90-day claims at Rs 1,900-1,999 (smoothed)

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| < 0.01 | 7,139 | 88 | 1.23% | 0.0% |  |
| 0.01-0.03 | 2,674 | 22 | 0.82% | 14.5% |  |
| 0.03-0.10 | 873 | 23 | 2.63% | 55.8% |  |
| 0.10+ | 460 | 8 | 1.74% | 29.8% |  |

**`p_no_photo_share_90d`** - Share of partner's last-90-day claims without a photo (smoothed)

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| < 0.10 | 861 | 14 | 1.63% | 7.2% |  |
| 0.10-0.20 | 4,157 | 50 | 1.20% | 36.1% |  |
| 0.20-0.30 | 3,939 | 43 | 1.09% | 36.5% |  |
| 0.30+ | 2,189 | 34 | 1.55% | 20.1% |  |

**`p_volume_jump`** - (claims last 30 days + 1) ÷ (average per 30 days over days 30-210 before + 1)

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| < 0.75 | 2,648 | 29 | 1.10% | 33.8% |  |
| 0.75-1.25 | 3,434 | 46 | 1.34% | 33.2% |  |
| 1.25-2 | 2,403 | 42 | 1.75% | 22.1% |  |
| 2+ | 2,661 | 24 | 0.90% | 10.8% |  |

**`p_labelled_claims`** - Partner's decided claims before the label cutoff

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 2,453 | 26 | 1.06% | 3.6% |  |
| 1-9 | 2,281 | 22 | 0.96% | 7.3% |  |
| 10-19 | 3,158 | 52 | 1.65% | 4.5% |  |
| 20+ | 3,254 | 41 | 1.26% | 84.6% |  |

**`p_past_frauds`** - Partner's confirmed frauds before the label cutoff

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 10,496 | 89 | 0.85% | 84.9% |  |
| 1 | 429 | 4 | 0.93% | 8.4% | small |
| 2-4 | 103 | 23 | 22.33% | 3.4% |  |
| 5+ | 118 | 25 | 21.19% | 3.4% |  |

**`p_fraud_rate_smoothed`** - (frauds + 20 × overall rate) ÷ (decided claims + 20)

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| < 0.5% | 4,329 | 34 | 0.79% | 49.5% |  |
| 0.5-1% | 5,938 | 51 | 0.86% | 28.1% |  |
| 1-2% | 229 | 4 | 1.75% | 7.9% | small |
| 2-5% | 450 | 4 | 0.89% | 8.6% | small |
| 5%+ | 200 | 48 | 24.00% | 6.0% |  |

**`p_recent_frauds`** - Partner's confirmed frauds in the 90 days before the label cutoff

| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |
|---|---|---|---|---|---|
| 0 | 10,748 | 91 | 0.85% | 92.4% |  |
| 1 | 262 | 12 | 4.58% | 3.3% |  |
| 2+ | 136 | 38 | 27.94% | 4.3% |  |

## 5. Train vs test drift to watch

| Feature | Train mean | Test mean |
|---|---|---|
| `auto_approved` | 0.098 | 0.770 |
| `partner_inspected` | 0.839 | 0.213 |
| `near_threshold` | 0.024 | 0.078 |
| `p_small_share_90d` | 0.614 | 0.762 |
| `serial_seen_before` | 0.513 | 1.146 |
| `p_labelled_claims` | 12.917 | 29.226 |
| `p_past_frauds` | 0.144 | 0.449 |

- `auto_approved`, `partner_inspected`, `near_threshold`: test is entirely after the May change, so it looks like May-Jun, not like most of train. This is why validation focuses on May-Jun.
- `serial_seen_before` and `p_labelled_claims` grow with time simply because history gets longer. A model could read them as a clock. Step 5 should check they do not dominate.

