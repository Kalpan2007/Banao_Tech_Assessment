# Model (Step 5)

## Setup

- **Fold A:** train on 9,010 claims before 01 Apr 2026 (96 frauds); validate on 2,136 claims 01 Apr - 30 Jun 2026 (45 frauds, Rs 104,109). Label cutoff for validation rows: 01 Apr 2026.
- **Fold B:** train on 10,426 claims before 01 Jun 2026 (119 frauds); validate on 720 claims 01 Jun - 30 Jun 2026 (22 frauds, Rs 45,673). Label cutoff for validation rows: 01 Jun 2026.
- Fold B is the most test-like: it is the only fold whose training data includes claims after the 1 May 2026 policy change. Its validation month has only 22 frauds, so every Fold B number is very noisy.
- Features: `build_features()` (32 columns). Training rows use quarterly label cutoffs. History is cut at 1 Jul 2026, so test claims are never read.
- Logistic regression: log1p on counts/amounts, standardised, one-hot categories, L2 C=0.1, balanced class weights. LightGBM: 200 trees, 4 leaves, depth 2, min 150 claims per leaf, row/column subsampling, L2=5, balanced class weights; 5 seeds, probabilities averaged.
- Calibration: Platt (sigmoid), fitted on the model's scores for the last 3 months of its training window (the most recent claims); judged out-of-time on validation (section 7).
- **Check rule:** check a claim only if p × amount − (1−p) × 380 − 260 > 0, at most 40 per month, highest expected rupees first. "Net Rs if top 40 by p" shows what happens if you instead always use all 40 checks on the highest probabilities.
- 95% ranges: bootstrap of claims within each month (1000×). Model comparisons use a *paired* bootstrap (both models scored on the same resampled claims); "within the noise" = the 95% range of the difference includes 0.

## 1. Results

### Fold A (2,136 claims, 45 frauds)

| Model / rule | Checks | Fraud caught (Rs) | Genuine held | **Net Rs** | Net Rs 95% range | Precision of checks | Recall (count / Rs) | PR-AUC | ROC-AUC | Accuracy (all-genuine: this fold; train 98.73%) | Net Rs if top 40 by p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Check nothing (today) | 0 | 0 (Rs 0) | 0 | **0** | 0 to 0 | - | 0.0% / 0.0% | 0.021 | 0.500 | 97.89% (97.89%) | - |
| Rule (e): partner fraud in previous 60 days (labels known next day) | 93 | 28 (Rs 42,841) | 65 | **-6,039** | -21,808 to 11,882 | 30.1% | 62.2% / 41.2% | 0.336 | 0.799 | 96.16% (97.89%) | - |
| Rule (e), labels frozen at the cutoff (as on test) | 14 | 3 (Rs 5,099) | 11 | **-2,721** | -9,121 to 3,994 | 21.4% | 6.7% / 4.9% | 0.034 | 0.531 | 97.52% (97.89%) | - |
| Logistic regression | 35 | 3 (Rs 17,060) | 32 | **-4,200** | -23,382 to 26,926 | 8.6% | 6.7% / 16.4% | 0.060 | 0.249 | 96.54% (97.89%) | -48,897 |
| LightGBM (5-seed mean) | 24 | 3 (Rs 17,060) | 21 | **2,840** | -15,701 to 35,484 | 12.5% | 6.7% / 16.4% | 0.070 | 0.322 | 97.05% (97.89%) | -58,600 |

### Fold B (720 claims, 22 frauds)

| Model / rule | Checks | Fraud caught (Rs) | Genuine held | **Net Rs** | Net Rs 95% range | Precision of checks | Recall (count / Rs) | PR-AUC | ROC-AUC | Accuracy (all-genuine: this fold; train 98.73%) | Net Rs if top 40 by p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Check nothing (today) | 0 | 0 (Rs 0) | 0 | **0** | 0 to 0 | - | 0.0% / 0.0% | 0.031 | 0.500 | 96.94% (96.94%) | - |
| Rule (e): partner fraud in previous 60 days (labels known next day) | 39 | 17 (Rs 23,525) | 22 | **5,025** | -5,668 to 17,015 | 43.6% | 77.3% / 51.5% | 0.516 | 0.876 | 96.25% (96.94%) | - |
| Rule (e), labels frozen at the cutoff (as on test) | 36 | 16 (Rs 21,879) | 20 | **4,919** | -4,602 to 17,001 | 44.4% | 72.7% / 47.9% | 0.536 | 0.855 | 96.39% (96.94%) | - |
| Logistic regression | 4 | 3 (Rs 5,499) | 1 | **4,079** | -640 to 10,365 | 75.0% | 13.6% / 12.0% | 0.341 | 0.837 | 97.22% (96.94%) | -6,428 |
| LightGBM (5-seed mean) | 15 | 6 (Rs 9,615) | 9 | **2,295** | -4,914 to 11,036 | 40.0% | 27.3% / 21.1% | 0.449 | 0.908 | 96.53% (96.94%) | -4,824 |

Rule (e) has no probability, so it checks every flagged claim (up to 40). The first version assumes labels are known the next day (optimistic, Step 3); the frozen version uses only labels from before the fold's label cutoff, which is the fair comparison with the model.

### Why Fold A looks so bad: the pattern flipped on 1 May 2026

Fold A's models were trained only on claims before April, i.e. before the policy change. Ranking quality (ROC-AUC, 0.5 = random) inside Fold A's validation window:

| Model | April 2026 (before the change) | May-Jun 2026 (after the change) |
|---|---|---|
| Logistic regression | 0.732 (9 frauds) | 0.134 (36 frauds) |
| LightGBM (5-seed mean) | 0.705 (9 frauds) | 0.227 (36 frauds) |

Trained on the old regime, the models still rank April well but rank May-Jun **worse than random**: the outlets that used to commit fraud stopped, and new outlets with no history started (Step 4). A model must see post-May claims to learn the new pattern. Only Fold B and the final model do.

## 2. LightGBM: spread over 5 seeds

| Fold | Seed | Net Rs | PR-AUC | ROC-AUC | Checks |
|---|---|---|---|---|---|
| A | 0 | 4,760 | 0.069 | 0.340 | 21 |
| A | 1 | 3,480 | 0.061 | 0.325 | 23 |
| A | 2 | 2,840 | 0.072 | 0.332 | 24 |
| A | 3 | 1,560 | 0.068 | 0.306 | 26 |
| A | 4 | 6,040 | 0.070 | 0.315 | 19 |
| A | **range** | **1,560 to 6,040** | | | |
| B | 0 | 1,655 | 0.446 | 0.912 | 16 |
| B | 1 | 1,655 | 0.472 | 0.911 | 16 |
| B | 2 | 2,295 | 0.384 | 0.896 | 15 |
| B | 3 | 1,474 | 0.402 | 0.912 | 14 |
| B | 4 | 1,015 | 0.474 | 0.901 | 17 |
| B | **range** | **1,015 to 2,295** | | | |

## 3. Logistic regression vs LightGBM (paired)

**Deciding fold: B.** Fold A's models never saw a post-May claim and rank May-Jun worse than random (section 1), so Fold A cannot tell us which model is better for the post-May world that the test claims (Jul-Sep 2026) live in. It is reported as a stress test. Rule: take the simpler model (logistic regression) unless LightGBM is better beyond the noise on Fold B in net Rs or PR-AUC, and not worse beyond the noise in the other.

| Fold | Net Rs LightGBM − LR (95% range) | PR-AUC LightGBM − LR (95% range) |
|---|---|---|
| A | 7,040 (1,264 to 13,440) | +0.010 (-0.001 to +0.040) |
| B | -1,784 (-6,720 to 3,473) | +0.108 (-0.027 to +0.241) |

On Fold B: LightGBM better beyond the noise: no; worse beyond the noise: no. **Chosen family: Logistic regression.**

## 4. Ablations (Logistic regression)

Each row changes one thing versus "all features" of the chosen model. Fold A (45 frauds) as requested; remember its models rank post-May claims upside down, so Fold A rows show robustness, not which choice is better after May. Fold B decides. Difference = variant − reference, paired.

| Variant | Fold A net Rs | A: PR-AUC | A: diff vs reference (95% range) | Fold B net Rs | B: PR-AUC | B: diff vs reference (95% range) |
|---|---|---|---|---|---|---|
| all features (reference) | -4,200 | 0.060 | - | 4,079 | 0.341 | - |
| without new_partner | -5,480 | 0.061 | -1,280 (-3,200 to 0) | 4,079 | 0.343 | 0 (0 to 0) |
| without partner age (new_partner + partner_age_days) | -4,840 | 0.064 | -640 (-3,840 to 1,920) | 3,439 | 0.368 | -640 (-1,920 to 0) |
| without partner label history | 6,540 | 0.039 | 10,740 (-5,307 to 35,513) | -640 | 0.054 | -4,719 (-10,721 to 0) |
| without partner behaviour | -1,640 | 0.050 | 2,560 (-1,280 to 6,400) | 5,806 | 0.466 | 1,727 (0 to 4,546) |
| without clock features (serial_seen_before, p_labelled_claims) | -4,200 | 0.053 | 0 (-3,840 to 3,840) | 3,439 | 0.333 | -640 (-1,920 to 0) |
| 30-day label delay | -3,560 | 0.060 | 640 (-1,920 to 3,840) | -1,920 | 0.041 | -5,999 (-12,453 to -1,280) |
| legacy Zoho rows weighted 0.5 | -4,200 | 0.053 | 0 (-2,560 to 2,560) | 4,534 | 0.399 | 455 (-2,560 to 5,020) |

## 5. Fairness check: are clean new outlets being checked?

Outlets with **no fraud** in the validation window. "Checked" = picked by the check rule. "Without partner age" drops both `new_partner` and `partner_age_days` (dropping only the flag would leave the same information in the age).

| Fold | Model | New clean outlets: claims checked | Old clean outlets: claims checked | Frauds caught at new outlets | Net Rs |
|---|---|---|---|---|---|
| A | all features (reference) | 0/205 (0.0%; 38 outlets) | 20/1775 (1.1%; 309 outlets) | 0/34 | -4,200 |
| A | without new_partner | 0/205 (0.0%; 38 outlets) | 22/1775 (1.2%; 309 outlets) | 0/34 | -5,480 |
| A | without partner age (new_partner + partner_age_days) | 1/205 (0.5%; 38 outlets) | 21/1775 (1.2%; 309 outlets) | 0/34 | -4,840 |
| B | all features (reference) | 0/77 (0.0%; 33 outlets) | 1/608 (0.2%; 275 outlets) | 3/20 | 4,079 |
| B | without new_partner | 0/77 (0.0%; 33 outlets) | 1/608 (0.2%; 275 outlets) | 3/20 | 4,079 |
| B | without partner age (new_partner + partner_age_days) | 0/77 (0.0%; 33 outlets) | 2/608 (0.3%; 275 outlets) | 3/20 | 3,439 |

Caveat: in Fold B the model checks only a handful of claims a month, so "0 clean new-outlet claims checked" says little about fairness by itself. The stronger argument is section 6: removing partner age costs almost nothing, so the model cannot be leaning on "new = suspicious".

## 6. Simplification, one step at a time (Fold B)

Reference = the best full model on Fold B (Logistic regression, net Rs 4,079). Each step removes features from the setup so far; it is kept only if the result is still within the noise of the reference (paired 95% range of the difference includes 0) or better. Steps are cumulative, so the final setup is checked as a whole, not feature by feature.

| Step | Net Rs | PR-AUC | Difference vs reference (95% range) | Kept? |
|---|---|---|---|---|
| drop partner age: new_partner + partner_age_days (fairness) | 3,439 | 0.368 | -640 (-1,920 to 0) | yes |
| drop clock features: serial_seen_before + p_labelled_claims | 3,439 | 0.361 | -640 (-1,920 to 0) | yes |

Honest reading: each kept step costs Rs 640 on Fold B (one more genuine claim held) and passes only at the edge of the noise test (the upper end of its range is exactly 0, i.e. it is never better). With 22 frauds this test has little power - by the same test, even dropping all partner label history (section 4) would count as "within the noise". So the drops are justified by fairness (partner age) and drift risk (clock features) at a small measured cost, not by being free.

Legacy down-weighting: not used (only if clearly better on Fold B; section 4).

### Final configuration on both folds

Dropped: `new_partner`, `partner_age_days`, `serial_seen_before`, `p_labelled_claims`. Legacy weighting: no (all rows weight 1).

| Model / rule | Checks | Fraud caught (Rs) | Genuine held | **Net Rs** | Net Rs 95% range | Precision of checks | Recall (count / Rs) | PR-AUC | ROC-AUC | Accuracy (all-genuine: this fold; train 98.73%) | Net Rs if top 40 by p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fold A: final | 32 | 3 (Rs 17,060) | 29 | **-2,280** | -21,461 to 29,234 | 9.4% | 6.7% / 16.4% | 0.057 | 0.405 | 96.68% (97.89%) | -48,897 |
| Fold B: final | 5 | 3 (Rs 5,499) | 2 | **3,439** | -1,280 to 9,755 | 60.0% | 13.6% / 12.0% | 0.361 | 0.850 | 97.08% (96.94%) | -6,428 |

- Fold A: final − best full model (LightGBM (5-seed mean)) = -5,120 (95% range -10,896 to 640); vs check-nothing: -2,280 (range -21,461 to 29,234).
- Fold B: final − best full model (Logistic regression) = -640 (95% range -1,920 to 0); vs check-nothing: 3,439 (range -1,280 to 9,755).

## 7. Calibration (final configuration, validation rows)

The check rule multiplies p by the claim amount, so p must mean what it says: of claims given p = 10%, about 10 in 100 should be fraud.

**Fold A** (Platt fitted on the model's scores for 2026-01-01 to 2026-04-01; table below is on unseen validation rows)

| Calibrated p bucket | Claims | Mean predicted p | Actual fraud rate | Frauds (actual) | Frauds expected (Σp) |
|---|---|---|---|---|---|
| < 0.5% | 1,779 | 0.12% | 2.19% | 39 | 2.1 |
| 0.5-1% | 157 | 0.71% | 0.64% | 1 | 1.1 |
| 1-2% | 78 | 1.37% | 2.56% | 2 | 1.1 |
| 2-5% | 60 | 3.07% | 0.00% | 0 | 1.8 |
| 5-10% | 19 | 6.92% | 0.00% | 0 | 1.3 |
| 10-20% | 10 | 14.13% | 0.00% | 0 | 1.4 |
| 20%+ | 33 | 52.46% | 9.09% | 3 | 17.3 |
| **All** | 2,136 | 1.22% | 2.11% | 45 | 26.1 |

Before calibration the same model's average p was 25.5% (balanced class weights inflate it on purpose). Brier score: uncalibrated 0.1247, calibrated 0.0242, always-say-the-average 0.0206.

**Fold B** (Platt fitted on the model's scores for 2026-03-01 to 2026-06-01; table below is on unseen validation rows)

| Calibrated p bucket | Claims | Mean predicted p | Actual fraud rate | Frauds (actual) | Frauds expected (Σp) |
|---|---|---|---|---|---|
| < 0.5% | 174 | 0.15% | 0.57% | 1 | 0.3 |
| 0.5-1% | 77 | 0.75% | 0.00% | 0 | 0.6 |
| 1-2% | 176 | 1.47% | 0.57% | 1 | 2.6 |
| 2-5% | 201 | 3.12% | 2.99% | 6 | 6.3 |
| 5-10% | 48 | 6.76% | 8.33% | 4 | 3.2 |
| 10-20% | 29 | 13.93% | 10.34% | 3 | 4.0 |
| 20%+ | 15 | 29.51% | 46.67% | 7 | 4.4 |
| **All** | 720 | 2.97% | 3.06% | 22 | 21.4 |

Before calibration the same model's average p was 49.1% (balanced class weights inflate it on purpose). Brier score: uncalibrated 0.3154, calibrated 0.0247, always-say-the-average 0.0296.

### Calibration method: what I tried first and why I changed it

First design ("out-of-time with refit"): fit a helper model on the training window minus its last 3 months, fit Platt on the helper's scores for those 3 months, refit on the whole window and reuse the curve. Final configuration, same features, both methods, scored on validation:

| Fold | Method | Platt slope | Σp vs actual frauds | Highest p | Log loss | Checks | Net Rs |
|---|---|---|---|---|---|---|---|
| A | out-of-time with refit | 0.86 | 16.3 vs 45 | 77.3% | 0.1458 | 21 | 1,616 |
| A | recent months (used) | 1.30 | 26.1 vs 45 | 98.5% | 0.1781 | 32 | -2,280 |
| B | out-of-time with refit | 0.34 | 17.5 vs 22 | 14.3% | 0.1160 | 0 | 0 |
| B | recent months (used) | 0.75 | 21.4 vs 22 | 55.8% | 0.1049 | 5 | 3,439 |

Why the first design failed: in Fold B the 3 calibration months are Mar-May, and the helper was trained before March, so it had never seen a post-May claim. It ranked May claims badly, so Platt learned a nearly flat curve, the highest probability stayed tiny, and the check rule almost never fired. The model actually used for scoring HAS seen May, so calibrating its own recent scores fits better on Fold B (lower log loss on unseen validation rows, and p now reaches the levels where a check pays). On Fold A it is worse: that model ranks post-May claims upside down, and a sharper curve makes its wrong answers more confident. Fold B is the test-like fold, so the recent-months method is used. Risk: the curve is fitted on rows the model was trained on, which can make p slightly over-confident; the tables above are the out-of-time check.

## 8. Final choice and why

- **Model:** Logistic regression, calibrated with Platt scaling, version 1.0.0, saved to `models/model.pkl` with its feature list. Trained on all 11,146 labelled claims (141 frauds, Apr 2025 - Jun 2026); Platt fitted on 2026-04-01 to 2026-07-01. For test claims use label cutoff 1 Jul 2026.
- **Features (28):** all of `build_features()` except `new_partner`, `partner_age_days`, `serial_seen_before`, `p_labelled_claims`.
- **Most influential inputs in the saved model:**

| Feature | Typical effect on log-odds (std across claims) | Direction |
|---|---|---|
| `auto_approved` | 0.84 | higher → more fraud |
| `amount_to_list_price` | 0.68 | higher → more fraud |
| `family` | 0.56 | highest: Robot Vacuum, lowest: Room Heater |
| `customer_prior_claims` | 0.45 | higher → more fraud |
| `partner_type` | 0.43 | highest: franchise, lowest: freelance_technician |
| `p_recent_frauds` | 0.34 | higher → more fraud |
| `serial_format` | 0.32 | highest: hyphen, lowest: leading_space |
| `claim_amount_inr` | 0.31 | higher → less fraud |
| `after_policy_change` | 0.29 | higher → less fraud |
| `inspector_note_present` | 0.29 | higher → more fraud |
| `partner_inspected` | 0.20 | higher → less fraud |
| `p_claims_30d` | 0.17 | higher → less fraud |


### Honest summary

- **Versus doing nothing (Fold B):** net Rs 3,439, 95% range -1,280 to 9,755 from 5 checks in one month. Small, and the range touches zero.
- **Versus the simple rule (e) with frozen labels (Fold B):** model − rule = -1,480 (95% range -11,577 to 7,112). Within the noise: the model does NOT clearly beat a one-line rule on this month. What the model adds: a probability per claim, so it checks only when the rupees justify it (in Fold B 3 of its 5 checks were fraud vs 16 of the rule's 36 - one month, very few checks, so treat this as a hint), reasons per claim, and a signal that does not expire - a 60-day rule on labels frozen at 1 Jul flags nobody by September, because no newer labels arrive.
- **Calibration holds on Fold B only** (Σp 21.4 vs 22 frauds; Brier better than always saying the average). On Fold A it fails (Brier worse than the average; the 20%+ bucket predicts about 50% but about 9% are fraud), because that model never saw post-May claims. The Platt curve is also fitted on the model's own training rows. Treat p as a good guide, not an exact rate.
- **Expect test to be weaker than Fold B.** Test labels are frozen at 1 Jul for all of Jul-Sep, so they are 0-3 months old; in Fold B's June they were at most 1 month old. The 30-day-delay ablation shows how sensitive the model is to label age (below), so August and September will likely score below the Fold B figures.
- **It depends on fresh fraud labels:** with a 30-day label delay, Fold B net Rs falls from 4,079 to -1,920 and PR-AUC from 0.341 to 0.041 (all-features model, section 4; base rate 0.031). Kestrel should feed investigation outcomes back monthly and refresh the model's labels.
- **Open question:** dropping the partner-behaviour group scored better on Fold B (5,806 vs 4,079, range of the difference 0 to 4,546). I kept the group: it was not a planned simplification, the gain is one month of 22 frauds, and behaviour is the only signal that can react to a brand-new outlet before any label exists. Revisit when more post-May labels arrive.

## 9. What I threw away

- Accuracy as a target: every model here scores about the same accuracy as checking nothing.
- Ranking by probability alone (always 40 checks): compare the last column of the results tables.
- Isotonic calibration: with ~30 frauds per calibration window it would make a jagged step function.
- Out-of-time calibration with refit (my first design, section 7): its helper model never saw a post-May claim, so the curve went flat and almost nothing was ever worth checking.
- A random train/validation split: forbidden (time order matters; the policy changed in May 2026).
- LightGBM: not better beyond the noise on Fold B (section 3), and harder to explain.
- Features: `new_partner`, `partner_age_days`, `serial_seen_before`, `p_labelled_claims` (section 6).
- Down-weighting legacy Zoho rows: no clear gain (section 4).
- My first selection rule, which weighed Fold A and Fold B equally: it picked LightGBM and a feature set on the strength of Fold A, where every model is worse than random after May. Replaced by "Fold B decides" after seeing that. This was a choice made on validation results, so Fold B numbers are somewhat optimistic; the test set was never used.
