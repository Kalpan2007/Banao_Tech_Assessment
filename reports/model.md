# Model (Step 5 + 5b)

**Read this first:** sections 1-7 are the Step 5 analysis (kept as a record; they use Step 5's in-sample calibration). Section 8 is Step 5b: out-of-time calibration, post-May weighting, monthly backtest, cost sensitivity. Section 8.6 is Step 5c (May left out of calibration, post-hoc). Sections 9-10 describe the final saved model (5c, version 1.2.0).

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

## 8. Step 5b: what changed and why

Sections 1-7 are the Step 5 analysis, kept as a record (they use the Step 5 in-sample calibration). Step 5b made five changes. The rules for choosing were written in DECISIONS.md and committed to git **before** any 5b run.

1. **Calibration is now out-of-time.** For each of the last 3 months of a training window, a model trained only on earlier claims scores that month; Platt is fitted on those scores only. Why: Step 5's in-sample Platt was fitted on rows the model had already learned, which can make p over-confident, and p drives the check rule.
2. **`inspector_note_present` dropped** (27 features). It largely overlaps with `partner_inspected` (a note implies an inspection; 1,189 of 9,353 inspected claims have none) and its coefficient pointed the confusing way (note present → more fraud), which would make an odd reason.
3. **Post-May weighting tested** (3× and 5×), under a pre-written rule.
4. **Monthly backtest** for Apr, May and Jun 2026, retraining before each month.
5. **Cost sensitivity**: Rs 260 vs Rs 0 per check, plus fraud Rs caught per check (Farhan).

### 8.1 Out-of-time calibration vs Step 5's in-sample calibration

Same model (27 features, unweighted), two ways to fit Platt, scored on unseen validation rows.

| Fold | Calibration | Platt slope | Σp vs actual frauds | Highest p | Log loss | Brier | Checks | Net Rs |
|---|---|---|---|---|---|---|---|---|
| A | out-of-time, monthly (5b) | 1.04 | 19.5 vs 45 | 91.9% | 0.1577 | 0.0218 | 24 | -304 |
| A | in-sample (Step 5) | 1.28 | 25.8 vs 45 | 98.4% | 0.1762 | 0.0241 | 31 | -1,640 |
| B | out-of-time, monthly (5b) | 0.32 | 16.7 vs 22 | 12.5% | 0.1169 | 0.0280 | 0 | 0 |
| B | in-sample (Step 5) | 0.75 | 21.5 vs 22 | 55.5% | 0.1042 | 0.0246 | 5 | 3,439 |

Out-of-time calibration was a pre-registered choice for a clean method (no score used for calibration comes from a model that saw the claim), not because it scores better. On Fold B it scores **worse** than Step 5's in-sample curve (higher log loss and Brier, no checks at all), because its calibration months include May, scored by a model trained before May that ranks May upside down (the helpers for March and April never saw post-May claims either, but those months are pre-May too). On Fold A it is better. See the problem note in section 9.

### 8.2 Post-May weighting (rule written before running)

Rule: adopt a weight only if Fold B PR-AUC does not drop vs 1× AND, in both the Fold B model and the all-data model, `p_claims_30d` + `p_claims_90d` coefficients > 0 and `p_near_threshold_share_90d` coefficient > 0. If both 3× and 5× pass, take the higher Fold B PR-AUC (tie → 3×).

| Post-May weight | Fold B PR-AUC | Fold B ROC-AUC | Fold B net Rs (95% range) | Checks / caught | Fold A PR-AUC | Behaviour direction OK (Fold B model / all-data model) |
|---|---|---|---|---|---|---|
| 1× | 0.381 | 0.852 | 0 (0 to 0) | 0 / 0 | 0.057 | no / no |
| 3× | 0.428 | 0.836 | 0 (0 to 0) | 0 / 0 | 0.057 | no / yes |
| 5× | 0.446 | 0.826 | 0 (0 to 0) | 0 / 0 | 0.057 | yes / yes |

Fold A's PR-AUC is the same for every weight because Fold A's training data has no post-May rows, so the weight changes nothing there (the same is true of the Fold B Platt curve, fitted on Mar-May scores from models trained before each month).

**Behaviour coefficients** (scaled inputs; + = more fraud). Post-May data says more claims and more near-threshold claims → more fraud (Step 4: May-Jun ROC-AUC 0.78 / 0.84 / 0.62 for claims 30d / 90d / near-threshold share).

| Coefficient | 1× Fold B | 1× all data | 3× Fold B | 3× all data | 5× Fold B | 5× all data |
|---|---|---|---|---|---|---|
| `p_claims_30d` | -0.447 | -0.162 | -0.462 | -0.104 | -0.481 | -0.115 |
| `p_claims_90d` | +0.218 | +0.139 | +0.445 | +0.282 | +0.612 | +0.377 |
| `p_near_threshold_share_90d` | -0.044 | +0.146 | -0.006 | +0.206 | +0.023 | +0.230 |
| `p_small_share_90d` | -0.183 | -0.106 | -0.202 | -0.048 | -0.212 | -0.012 |
| `p_no_photo_share_90d` | +0.105 | +0.029 | +0.207 | +0.057 | +0.275 | +0.071 |
| `p_volume_jump` | +0.207 | +0.082 | +0.259 | +0.162 | +0.302 | +0.240 |
| *claims 30d + 90d* | -0.229 | -0.024 | -0.017 | +0.179 | +0.131 | +0.262 |

- 3×: PR-AUC 0.428 vs 0.381 (ok); direction Fold B wrong, all data ok → **fails**.
- 5×: PR-AUC 0.446 vs 0.381 (ok); direction Fold B ok, all data ok → **passes**.
- 1× reference: direction Fold B wrong, all data wrong.

**Result of the rule: post-May weight = 5×.**

### 8.3 Monthly backtest (chosen setup)

For each month: train on every labelled claim before the month starts (label cutoff = month start), calibrate out-of-time on the 3 months before it, score the month. This is how the model would have run live, retrained monthly. June is the same as Fold B.

| Month | Claims | Frauds (Rs) | Training has post-May claims? | PR-AUC | ROC-AUC | Checks | Frauds caught (Rs) | Net Rs (95% range) | Rule (e), frozen labels: net Rs (checks) |
|---|---|---|---|---|---|---|---|---|---|
| Apr 2026 | 705 | 9 (Rs 36,986) | no | 0.282 | 0.719 | 9 | 2 (Rs 14,296) | 9,296 (-6,400 to 36,549) | 479 (9) |
| May 2026 | 711 | 14 (Rs 21,450) | no | 0.013 | 0.227 | 5 | 0 (Rs 0) | -3,200 (-6,400 to -640) | -16,640 (26) |
| Jun 2026 | 720 | 22 (Rs 45,673) | yes | 0.446 | 0.826 | 0 | 0 (Rs 0) | 0 (0 to 0) | 4,919 (36) |
| **Apr-Jun total** | | | | | | 14 | 2 | **6,096** | -11,242 |

Each month's range is a bootstrap within that month. A model trained before May has never seen the new pattern, which is why April and May are where it can go wrong; June is the only month whose model has seen post-May claims.

### 8.4 Cost sensitivity: Rs 260 vs Rs 0 per check

Rs 260 = policy §4 cost of a service contact. Rs 0 = "the desk is fixed staff". At Rs 0 the check rule itself changes (check if p × amount − (1−p) × 380 > 0), so more claims qualify; the table shows both the same checks re-priced and the re-optimised rule. Fraud Rs caught per check is Farhan's metric.

| Period | Checks (Rs 260 rule) | Net Rs at Rs 260 | Same checks at Rs 0 | Checks (Rs 0 rule) | Net Rs at Rs 0 (re-optimised) | Fraud Rs caught per check (Rs 260 rule) |
|---|---|---|---|---|---|---|
| Apr 2026 | 9 | 9,296 | 11,636 | 13 | 13,260 | 1,588 |
| May 2026 | 5 | -3,200 | -1,900 | 13 | -4,940 | 0 |
| Jun 2026 | 0 | 0 | 0 | 0 | 0 | 0 |
| Fold A (Apr-Jun, one model trained before Apr) | 24 | -304 | 5,936 | 34 | 5,280 | 596 |
| **Backtest Apr-Jun total** | 14 | **6,096** | 9,736 | 26 | 8,320 | 1,021 |

**The memo leads with Rs 260 per check** (decided in DECISIONS.md before these numbers were run): it is the cost in Kestrel's own ops policy (§4), and it is the conservative choice for the same checks - re-pricing them at Rs 260 can only lower net Rs. (With the rule re-optimised for Rs 0, a single month can go either way: May is worse at Rs 0 because the cheaper rule makes more wrong checks.) Even if the desk's salaries are fixed, every check uses one of only 40 monthly slots, a call to the customer and a delayed payout. Rs 0 is shown as a sensitivity, and fraud Rs caught per check answers Farhan's question directly.

### 8.5 Calibration of the chosen setup (unseen rows)

**Monthly backtest, Apr-Jun pooled** (each month scored by its own model)

| Calibrated p bucket | Claims | Mean predicted p | Actual fraud rate | Frauds (actual) | Frauds expected (Σp) |
|---|---|---|---|---|---|
| < 0.5% | 1,174 | 0.20% | 1.70% | 20 | 2.3 |
| 0.5-1% | 284 | 0.71% | 0.00% | 0 | 2.0 |
| 1-2% | 364 | 1.48% | 1.37% | 5 | 5.4 |
| 2-5% | 267 | 2.76% | 2.25% | 6 | 7.4 |
| 5-10% | 25 | 6.73% | 36.00% | 9 | 1.7 |
| 10-20% | 10 | 13.75% | 30.00% | 3 | 1.4 |
| 20%+ | 12 | 45.53% | 16.67% | 2 | 5.5 |
| **All** | 2,136 | 1.20% | 2.11% | 45 | 25.6 |

Before calibration the same model's average p was 28.7% (balanced class weights inflate it on purpose). Brier score: uncalibrated 0.1431, calibrated 0.0200, always-say-the-average 0.0206.

**June only (= Fold B)**

| Calibrated p bucket | Claims | Mean predicted p | Actual fraud rate | Frauds (actual) | Frauds expected (Σp) |
|---|---|---|---|---|---|
| < 0.5% | 118 | 0.34% | 0.85% | 1 | 0.4 |
| 0.5-1% | 82 | 0.72% | 0.00% | 0 | 0.6 |
| 1-2% | 279 | 1.52% | 1.43% | 4 | 4.2 |
| 2-5% | 221 | 2.74% | 2.71% | 6 | 6.1 |
| 5-10% | 17 | 6.62% | 52.94% | 9 | 1.1 |
| 10-20% | 3 | 11.94% | 66.67% | 2 | 0.4 |
| **All** | 720 | 1.77% | 3.06% | 22 | 12.8 |

Before calibration the same model's average p was 34.7% (balanced class weights inflate it on purpose). Brier score: uncalibrated 0.1917, calibrated 0.0279, always-say-the-average 0.0296.

### 8.6 Step 5c: May 2026 left out of the calibration months (a post-hoc change)

**Honest label: this change was made after seeing the 5b results**, so it is not pre-registered. Reason: May 2026 is the month the pattern broke. Its calibration scores come from a model trained before May, which ranks May upside down (ROC-AUC 0.227), and that one month flattened the whole curve. Every remaining calibration month is still scored by a model trained only on earlier claims. Everything else (features, 5× post-May weight, model) is unchanged, so ranking (PR-AUC, ROC-AUC) is identical to 5b; only the probabilities and therefore the check decisions change.

| Model | Calibration months used | Platt slope before (5b) | Platt slope after (5c) |
|---|---|---|---|
| Backtest Apr 2026 | Jan, Feb, Mar | 1.04 | 1.04 |
| Backtest May 2026 | Feb, Mar, Apr | 0.90 | 0.90 |
| Backtest Jun 2026 | Mar, Apr | 0.32 | 0.80 |
| **Saved model (all data)** | Apr, Jun | 0.21 | **0.51** |

Only models whose calibration window contains May change (June's backtest model and the saved model).

**Monthly backtest with the 5c calibration**

| Month | Claims | Frauds (Rs) | PR-AUC | Checks | Frauds caught (Rs) | Genuine held | Net Rs (95% range) | 5b net Rs (checks) | Rule (e), frozen labels: net Rs (checks) |
|---|---|---|---|---|---|---|---|---|---|
| Apr 2026 | 705 | 9 (Rs 36,986) | 0.282 | 9 | 2 (Rs 14,296) | 7 | 9,296 (-6,400 to 36,549) | 9,296 (9) | 479 (9) |
| May 2026 | 711 | 14 (Rs 21,450) | 0.013 | 5 | 0 (Rs 0) | 5 | -3,200 (-6,400 to -640) | -3,200 (5) | -16,640 (26) |
| Jun 2026 | 720 | 22 (Rs 45,673) | 0.446 | 6 | 5 (Rs 9,489) | 1 | 7,549 (1,721 to 15,568) | 0 (0) | 4,919 (36) |
| **Apr-Jun total** | | | | 20 | 7 | 13 | **13,645** | 6,096 | -11,242 |

**Calibration with 5c, Apr-Jun pooled (unseen rows)**

| Calibrated p bucket | Claims | Mean predicted p | Actual fraud rate | Frauds (actual) | Frauds expected (Σp) |
|---|---|---|---|---|---|
| < 0.5% | 1,339 | 0.18% | 1.64% | 22 | 2.3 |
| 0.5-1% | 329 | 0.72% | 0.30% | 1 | 2.4 |
| 1-2% | 222 | 1.42% | 1.35% | 3 | 3.1 |
| 2-5% | 158 | 2.87% | 1.27% | 2 | 4.5 |
| 5-10% | 40 | 6.76% | 7.50% | 3 | 2.7 |
| 10-20% | 27 | 14.70% | 22.22% | 6 | 4.0 |
| 20%+ | 21 | 44.67% | 38.10% | 8 | 9.4 |
| **All** | 2,136 | 1.33% | 2.11% | 45 | 28.4 |

Before calibration the same model's average p was 28.7% (balanced class weights inflate it on purpose). Brier score: uncalibrated 0.1431, calibrated 0.0184, always-say-the-average 0.0206.

## 9. Final choice and why

- **Model:** logistic regression, out-of-time Platt calibration on Apr and Jun 2026 (May left out, Step 5c), post-May weight 5×, version 1.2.0, saved to `models/model.pkl` with its feature list. Trained on all 11,146 labelled claims (141 frauds, Apr 2025 - Jun 2026). For test claims use label cutoff 1 Jul 2026.
- **Features (27):** all of `build_features()` except `new_partner`, `partner_age_days` (fairness), `serial_seen_before`, `p_labelled_claims` (clock risk) and `inspector_note_present` (largely overlaps with `partner_inspected`).
- **Most influential inputs in the saved model:**

| Feature | Typical effect on log-odds (std across claims) | Direction |
|---|---|---|
| `p_past_frauds` | 0.91 | higher → less fraud |
| `auto_approved` | 0.87 | higher → more fraud |
| `family` | 0.84 | highest: Robot Vacuum, lowest: Room Heater |
| `amount_to_list_price` | 0.71 | higher → more fraud |
| `p_fraud_rate_smoothed` | 0.69 | higher → more fraud |
| `p_recent_frauds` | 0.54 | higher → more fraud |
| `after_policy_change` | 0.47 | higher → less fraud |
| `partner_type` | 0.46 | highest: authorised_service_centre, lowest: freelance_technician |
| `customer_prior_claims` | 0.45 | higher → more fraud |
| `p_claims_90d` | 0.38 | higher → more fraud |
| `claim_amount_inr` | 0.35 | higher → less fraud |
| `serial_format` | 0.34 | highest: lowercase, lowest: leading_space |

### Honest summary

- **Monthly backtest Apr-Jun (5c):** net Rs 13,645 in total vs Rs 0 for doing nothing and -11,242 for rule (e) with frozen labels. By month: Apr 9,296 (9 checks, 2 caught), May -3,200 (5 checks, 0 caught), Jun 7,549 (6 checks, 5 caught).
- **June (= Fold B), model vs rule (e) with frozen labels:** 7,549 vs 4,919; difference 2,630 (paired 95% range -5,603 to 9,374) - within the noise.
- **Calibration:** out-of-time, May left out (post-hoc). Saved model slope 0.51 (5b: 0.21); on Apr-Jun 2026 claims its p reaches 25.0% and 12 of 2,136 claims would pass the check rule (in-sample illustration only). Pooled backtest Σp 28.4 vs 45 actual frauds.
- **Expect test to be weaker than June.** Test labels are frozen at 1 Jul for all of Jul-Sep (0-3 months old), and Step 5's 30-day-delay ablation showed the model is very sensitive to label age. Kestrel should feed investigation outcomes back monthly.
- **Behaviour direction only partly fixed by weighting:** with 5×, claims 30d + 90d together and the near-threshold share point the right way (the pre-written rule), but `p_claims_30d` on its own is still negative - it overlaps heavily with `p_claims_90d`.
- **Label-history signs:** the label-history features are strongly correlated and can take opposite signs (see the table above); read them as one group. Plain-English reasons (Step 9) should explain them together, not one by one.
- **Everything rests on few frauds** (22 in June, 45 in Apr-Jun). Treat every rupee figure as a range.

## 10. What I threw away

- Accuracy as a target: every model here scores about the same accuracy as checking nothing.
- Ranking by probability alone (always 40 checks): compare the last column of the results tables.
- Isotonic calibration: with ~30 frauds per calibration window it would make a jagged step function.
- Step 5's first calibration (out-of-time with one helper and refit): curve went flat (section 7).
- Step 5's in-sample calibration: replaced in 5b by out-of-time monthly calibration for method cleanliness, although it scored better on Fold B (section 8.1).
- 5b's calibration including May: too flat (slope 0.21); May left out in 5c (section 8.6, post-hoc).
- A random train/validation split: forbidden (time order matters; the policy changed in May 2026).
- LightGBM: not better beyond the noise on Fold B (section 3), and harder to explain.
- Features: `new_partner`, `partner_age_days`, `serial_seen_before`, `p_labelled_claims` (section 6), `inspector_note_present` (5b).
- Down-weighting legacy Zoho rows: no clear gain (section 4).
- Post-May weights not chosen: 1×, 3× (section 8.2).
- My first Step 5 selection rule, which weighed Fold A and Fold B equally (see DECISIONS.md). Fold B was used for design choices, so its numbers are somewhat optimistic; the test set was never used.
