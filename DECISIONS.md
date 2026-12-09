# DECISIONS.md

A running log of what was tried, changed, thrown away, and why.

---

## 2026-12-09 — Step 0: project setup

- **Python 3.11 venv** (`py -3.11 -m venv .venv`). Machine also has 3.14, but 3.11 is the safest target for
  pinned wheels (lightgbm, scikit-learn) and matches the "Python 3.11+" rule.
- **Pinned versions** in `requirements.txt`: pandas 2.2.3, numpy 2.1.3, scikit-learn 1.5.2, lightgbm 4.5.0,
  joblib 1.4.2, matplotlib 3.9.2, fastapi 0.115.5, uvicorn 0.32.1, pytest 8.3.3, httpx 0.27.2.
  `httpx` is added because FastAPI's `TestClient` needs it (not a new tool, part of the test stack).
- **`.gitignore`**: `data/` (policy §10 — never publish data), `.venv/`, `node_modules/`, caches.
  `frontend/dist` is deliberately NOT ignored: it gets committed so the app runs with Python alone.
- **`frontend/`** is an empty placeholder (`.gitkeep`) — React/Vite comes in Step 9.
- Cleaned data is saved as CSV, not parquet: parquet would need `pyarrow`, which is not in the fixed stack.

## 2026-12-09 — Step 1: `src/clean.py`

**Data file names.** The pack's files carry a random prefix (`56cf...-train.csv`). Rather than renaming client
files, `clean.py` finds each file by its ending (`*train.csv`). Works with or without the prefix.

**Re-submitted claim_ids (681 in train, 0 in test).**
- Checked first: the two copies differ ONLY in `submitted_at` (re-sent 0–5 days later); the label never disagrees.
- Decision: keep the **latest** copy (the one Kestrel actually decides on), add `resubmission_count`
  (extra sends; 0 = sent once) and `first_submitted_at`.
- Watch-out for later: a re-submission count is only known *after* the second send. When building features,
  check this doesn't leak (it's fine at the time of the latest copy, which is what we keep).

**Blank `is_fraud` (215 raw rows → 202 after de-dup).** Dropped — undecided cases can't teach the model.
All blanks are CRM rows. Considered: treating them as 0 (rejected — that is exactly the legacy Zoho bug).

**Legacy Zoho rows.** Zoho couldn't store blanks, so some legacy 0s are really "undecided". We can't tell which,
so rows are **kept** and flagged `is_legacy = 1`. Legacy fraud rate 1.00% vs CRM 1.45% — consistent with some
hidden undecided-as-0, but also with the post-May rise being all CRM. Considered dropping legacy rows
(rejected — loses ~40% of the history and most of the "normal times" baseline). Revisit in evaluation.

**Serials.** Three typed forms (`KH123…`, ` KH123…`, `KH-123…`) plus lowercase. Added `serial_clean`
(strip, upper-case, remove `-`/spaces). Raw `product_serial` kept for traceability.

**Timestamps (policy §9).** The UTC problem is about legacy *resolution events*, which are not in this export.
Submission-hour histograms are flat for both sources, so no shift is visible in `submitted_at`; left as IST.
7 legacy rows are dated 1–5 Oct 2025 — all are re-submissions whose first copy was in the Zoho era. Left as-is.

**Joins.** Left joins with `validate="many_to_one"` + asserts on row count and no missing matches.
All 380 partners and 21 SKUs matched; no rows gained or lost.

**Verifier (Step 0/1):** 10/10 PASS. Follow-ups applied: `.gitkeep` in empty `app/ reports/ tests/`.

**Result.** Clean train 11,146 rows (141 fraud, 1.27%); clean test 2,252 rows.
Fraud before 1 May 2026: 1.08%; from 1 May 2026: 2.52%. "All genuine" accuracy baseline: 98.73%.
Saved to `data/clean/train_clean.csv` and `data/clean/test_clean.csv` (gitignored).

## 2026-12-09 — Housekeeping before Step 2

- **Dependencies fully locked.** `requirements.txt` now holds the full `pip freeze` (38 packages): the 10 direct
  stack packages first, then the indirect ones (pydantic, scipy, starlette, …). Why: the verifier noticed only
  direct packages were pinned, so a future install could pull different sub-dependencies. Checked in a fresh venv.
- **Baseline updated in CLAUDE.md** from ~98.8% to the measured **98.73%** ("everything is genuine" on clean train).
- **`resubmission_count` is analysis-only, NOT a model feature.** Test (Jul–Sep 2026) has zero repeated claim_ids,
  so the feature would be 0 for every test claim — the model could learn a pattern it can never use at
  prediction time. It is also only known *after* a re-send, so at first submission it is always 0 (leakage risk).
  It stays in the clean files for data-quality analysis only.

## 2026-12-09 — Step 2: `src/explore.py` + `reports/findings.md`

**Built.** `explore.py` reads `data/clean/`, writes every table (with n, 95% Wilson interval, "small sample" flag
when < 100 claims or < 5 frauds) to `reports/explore_tables.md`, and 8 charts to `reports/`. `findings.md` is the
plain-English write-up; every number in it is traceable to `explore_tables.md`.

**Definitions chosen.**
- New partner = `submitted_at - onboarded_date < 365 days` (onboarded within 12 months before the claim).
  Checked: no claim is dated before its partner's onboarding.
- Small claim = amount < Rs 2,000 (policy §5). Post-May = `submitted_at >= 2026-05-01`.
- Label-noise check compares legacy vs CRM only BEFORE May (same inspection regime), so the policy change
  can't be mistaken for a system difference.

**What I changed along the way.**
- First look suggested "post-May fraud = new partners" (16% vs 0.16%). Before writing that, added a same-partner
  before/after table: the 10 post-May fraud partners were 0/165 before May. So the trigger is the policy, used by
  a few outlets; age is a proxy. Also added "excluding top-10 partners" tables for partner type and city, because
  both raw signals turned out to be a few outlets (franchise 2.0% → 0.52% without them).
- Logistic regression: ran the requested main-effects model AND a version with `new_partner × post_may`. The
  main-effects model alone says "new = 2× risk", which is misleading (the effect flips sign by period).
  Standard errors from the inverse Hessian (no statsmodels — not in the stack).
- Added an amount-band analysis (not in the brief) because Rs 1,900–1,999 / exactly Rs 1,995 claims appeared
  only after May.

**Thrown away.** A single fraud-rate-by-city chart (18 bars, mostly small samples, and driven by 2–3 outlets) —
kept as a table only.

**Implications noted for later steps (not decided yet).** Partner history features (time-safe); fraud labels lag
in reality (investigation takes time) — think about this before using "partner's past fraud rate". Only 36
post-May frauds exist, so Apr–Jun validation will be noisy. 14 test partners (81 claims) are unseen in train.

**Verifier round 1 (Step 2): 4 PASS, 2 FAIL. Fixed:**
- Logistic regression B had not converged (lbfgs, default tol). Switched to `solver="newton-cg", tol=1e-10`.
  Interaction OR moved ~1,600 → ~2,000; conclusions unchanged.
- Small-sample rates (1–4 frauds or < 100 claims) are now tagged "(small sample)" inside findings.md, not only in tables.
- Reworded causal or circular claims: "took advantage" → "the data fit…, cannot prove intent"; "clean before May" →
  "no detected fraud (0/165, weak evidence)"; "only confounding" → "confounding + effect modification".
  The old-partner comparison group is now chosen by PRE-May fraud only (top 6), so "0 after May" is no longer true by construction.
- Concentration ranking tie-break changed from rupees (which inflated rupee share) to partner_id: top-20 rupee share 88% → 84%.
- Monthly fraud chart y-axis now starts at 0; Rs 1,995 note added (77 partners, old-partner ones all genuine).
- Verifier round 2: items 1, 2, 3, 5, 6 PASS; item 4 had 2 untagged small-sample figures (36/76, 0/150) — tagged. All items now resolved.

## 2026-12-09 — Partner-ID masking, a data incident, and history rewrite

**Why mask.** The brief requires a public repo, but policy §10 says Kestrel's operational data must not be
published. Aggregates are fine; real partner IDs are not. Decision: the repo stays public, every published file
uses stable labels ("Outlet A" = most fraud in clean train, ties by partner_id), and the ID → label mapping lives
only in `data/partner_labels.csv` (gitignored). `src/masking.py` builds it once and re-uses it; `explore.py` passes
every table and line through `mask_text()`, which fails loudly on an unmapped ID instead of publishing it.
Also removed the exact onboarding date from the published top-20 table: city + type + date would re-identify an outlet.

**Data incident (my mistake).** The first masking script walked the whole project folder and only skipped `.git`.
It therefore rewrote files under `data/`: the raw `train.csv`, `test_unlabelled.csv`, `partners.csv`, both clean
files, and the mapping file itself, replacing real IDs with labels. The replacement was one-to-one, so no
analysis numbers changed, but the client's raw files were altered and the mapping back to real IDs was lost.
No other copy existed on the machine. Nothing damaged was ever committed (data/ is gitignored).
- Recovery: the original pack was restored by the user and checked against known MD5 hashes (all 4 matched;
  two files had misspelled names and were renamed to the README names, content untouched). Real IDs present,
  no "Outlet" text in any raw file. `clean.py` and `explore.py` re-run: identical numbers; rebuilt mapping matches
  all 24 ID → label pairs recorded before the incident.
- Safeguards added:
  1. `data/raw_backup/` holds a copy of the pack; both copies are read-only (a test write is blocked).
  2. `clean.py` checks the MD5 of every raw file before reading it and stops if any changed (tested with a
     tampered copy outside data/).
  3. The masking script now edits only files named explicitly on the command line, refuses directories and any
     path under `data/`, opens the mapping read-only, and aborts on unmapped IDs.
- Lesson: any script that writes files gets an explicit file list, never a folder walk.

**History rewrite.** Commits 1–2 had already pushed 20 real partner IDs (in CLAUDE.md, findings.md,
explore_tables.md) plus exact onboarding dates. History was rewritten with `git filter-branch --tree-filter`
running the safe masking script on exactly those three files, then searched the full `git log -p` for the partner-ID prefix before
force-pushing. Note: GitHub may keep the old commits reachable by direct SHA link for a while after a force-push.

**findings.md, finding 2.** Removed the interaction odds ratio (~2,000; the earlier "OR 0.06" came from the same
model). Model B has near-separation (1 fraud in 1,390 pre-May new-partner claims), so its estimates are unstable.
The finding now rests on the within-period rates (0.07% vs 1.25% before May; 16.0% vs 0.16% after).
`explore_tables.md` still shows model B, with an explicit "unstable, not quoted" warning.

## 2026-12-09 — Step 3: `src/metrics.py`, `src/baselines.py`, `reports/baselines.md`

**metrics.py (shared by every later step).** `evaluate(df, score_col)` → per month: rank by score, check the top 40;
net Rs = fraud Rs caught − 380 × genuine held − 260 × checks; plus precision@40, recall (count and Rs), PR-AUC,
ROC-AUC, accuracy next to the all-genuine accuracy, and a bootstrap 95% range for net Rs (claims resampled within
each month, top 40 re-picked, 1,000 times, fixed seed). Choices:
- **Score ≤ 0 = not flagged = never checked.** A rule that flags 12 claims uses 12 checks, and "all genuine" checks
  nothing (net Rs 0, the "do nothing" reference). Charging 40 checks for a rule that flags fewer would just add a
  fixed cost. So the formula uses `260 × checks` (≤ 40/month), not a hard-coded 40.
- **Ties → earliest submitted first, then claim_id.** Rules give many tied scores. Arrival order is how a desk
  works a queue, and it is deterministic. Considered: random tie-break (rejected, results would change run to run).
- Unit-tested on hand-worked examples (`tests/test_metrics.py`), including a case where per-month top-k and
  overall top-k pick different claims.

**baselines.py.** Validation = labelled Apr–Jun 2026 (time-based), also reported for May–Jun alone.
Rule (e) counts a partner's frauds from an **earlier calendar date** within 60 days (`tests/test_baselines.py`
proves same-day and later labels are never used). It assumes labels are known instantly, which is optimistic,
so I added (e30), a sensitivity with a 30-day investigation lag. Not in the brief, but it shows how much (e) depends on that assumption.
Undecided (blank-label) claims are not in the clean data, so they are not in the queue (noted in the report).

**Result (surprise).** Every rule loses money; doing nothing (Rs 0) is the bar. The strongest rule is (e):
−Rs 3,318 on May–Jun (95% range −17,706 to +13,878), PR-AUC 0.388. Reason: post-May frauds are small (median
Rs 1,416), so a check only pays if P(fraud) > 640 / (amount + 380), which is 34% for a Rs 1,500 claim.
**Implication for the model:** rank by expected rupees (P × amount − cost), and allow fewer than 40 checks when the
expected value is negative. Capacity is a maximum, not a target.

**Verifier round 1 (Step 3): 5 PASS, 2 FAIL. Fixed:**
- The monthly table had no April rows (it was built from the last window in the loop). Now built from the Apr–Jun window.
- Wording: "checking claims can only lower accuracy" → "lowers accuracy unless more than half of the checks are fraud";
  "(e30) clearly loses money" → stated per window with its range (May–Jun entirely below zero; Apr–Jun crosses
  zero), and the 30-day lag is labelled an assumption.
- Robustness: `pick_top_k` now works by row position (it was wrong with a duplicate index), with a regression test.
  The report notes that the bootstrap holds scores fixed, which understates uncertainty for (e). The bootstrap tie-break is documented.
- **Note for the model step:** probabilities are always > 0, so a raw probability score would always use all 40 checks.
  The model's ranking score must be signed expected rupees (P × amount − (1−P) × 380 − 260), so ≤ 0 means "don't check".
- Verifier round 2 (Step 3): 7/7 PASS.

---

## 2026-12-09 17:35 - Two new rules in CLAUDE.md (before Step 4)

**1. The model outputs a probability; the check decision is separate.** predictions.csv `score` = P(fraud), 0-1.
The desk checks a claim only if `p × amount − (1−p) × 380 − 260 > 0` (expected rupees saved), at most 40 a month,
highest expected rupees first. Why: Step 3 showed a check only pays when P(fraud) > 640 / (amount + 380), so a
Rs 900 claim needs ~50% certainty while a Rs 15,000 claim needs ~4%. Ranking by probability alone would spend checks
on small claims that cannot pay back. Keeping the probability as the submitted score keeps it calibrated and
comparable; the rupee rule is applied on top (and is what metrics.evaluate() scores, since ≤ 0 = not checked).

**2. Frozen label cutoff.** Label-based features use only labels of claims submitted before the evaluation period
starts: validation Apr-Jun 2026 → 1 Apr 2026; test Jul-Sep 2026 → 1 Jul 2026. Why: when Kestrel scores a September
claim, the newest labels it has are from 30 Jun 2026 (that is our data). If validation let an Apr-Jun claim use
labels from May, validation would look better than real use. Behaviour features that need no label may use every
claim submitted before the claim.

## 2026-12-09 17:35 - Step 4: features

**Built.** `src/features.py` with one `build_features(claims, history, label_cutoff)` → 32 columns in 3 groups
(22 claim, 6 partner behaviour, 4 partner label history). `build_features_by_quarter()` just calls it once per
calendar quarter with cutoff = quarter start. `src/feature_report.py` writes `reports/features.md`.
`tests/test_features.py` (9 tests).

**Decisions.**
- **History = every submitted claim, not just labelled ones.** clean.py now also saves `data/clean/history_claims.csv`
  (11,348 deduped train incl. 202 undecided + 2,252 test = 13,600). Undecided and test claims really were submitted,
  so they count as partner activity; their blank label is never used as a label. train_clean / test_clean are
  byte-identical to before (MD5 checked).
- **Features read only from `history`, never from the batch.** So a claim gets identical features in a batch of
  2,252 or alone through the API (tested on synthetic data and on 40 real test claims).
- **"Before" means strictly earlier.** Behaviour: history rows with an earlier timestamp (same-minute claims don't
  count). Labels: claim submitted before BOTH label_cutoff and the claim's own calendar day.
- **Training rows use quarterly cutoffs** (`build_features_by_quarter`), so their label features are 0-3 months stale,
  the same as validation and test. Tried: one cutoff for all training rows. Rejected because label features would
  then be fresher in training than in real use.
- **Smoothing.** Partner fraud rate = (frauds + 20 × overall rate) ÷ (decided + 20). Partner shares use 5
  pseudo-claims at the all-partner share of the same 90 days. A partner with 1 claim and 1 fraud gets ~5%, not 100%.
- **Bug the tests caught:** the first version took both smoothing priors (overall fraud rate, all-partner shares)
  from every row before label_cutoff. For a claim earlier than the cutoff, that let later claims and labels into
  the prior. Unused by the quarterly build (cutoff ≤ claim day), but build_features must be safe on its own.
  Fixed: priors now come from rows before the claim (and before the label horizon for labels).
- **Text.** Only `inspector_note_present` and 5 fault keyword flags are used. 0 outcome words in notes or
  descriptions. The 7 note phrases have similar fraud rates (blank note highest), so no outcome leak.
- **Left out:** partner_id itself (the model would memorise outlets; label history captures it with smoothing), city
  (Step 2: explained by a few outlets), and the banned columns. `after_policy_change` is kept as a policy-regime
  flag, not a calendar feature; it is 1 for every test claim.

**Findings in features.md.**
- Flagged as strong: `new_partner` / `partner_age_days` (May-Jun ROC 0.91 / 0.87), `p_claims_90d` (May-Jun ROC
  0.84), `p_recent_frauds` (2+ recent frauds → 28% fraud).
- None is leakage, but each rests on a few outlets. May-Jun fraud comes from 10 partners; the new-partner fraud from
  8 of the 45 new partners active then.
- Label history is strong over all train but weak in May-Jun: the old fraud outlets stopped, new ones started.
  Behaviour features react faster.
- Drift: `serial_seen_before` and `p_labelled_claims` grow with time (longer history), so Step 5 must check the
  model is not using them as a clock.
- Open question: is `customer_prior_claims` filled at submission or back-filled? 3+ → 21% fraud (small sample).

**Open for Step 9 (API):** build_features needs claim history. On a clean machine data/ is absent, so the API will
need a small partner/serial history snapshot shipped with the model. Decide then (policy §10: no raw rows in the repo).

**Verifier round 1 (Step 4): 8 PASS, 1 FAIL (wording only).** Its own real-data leak check: 120/120 identical; batch vs
single: 0 mismatches on 300 test rows; 30+ report numbers recomputed; the report regenerates byte-identical. Fixed:
- "tests prove changing these never changes a feature" claimed too much (partner_id is the history key; city and
  month are not tested because they are not inputs). Reworded to say exactly what is tested.
- "label features are safe" → "no look-ahead on submission date", plus a **caveat**: the data has no label decision
  date, so a claim submitted just before the cutoff may not have been decided by then. Validation may be slightly
  optimistic for the label-history features. Step 5 can test a lag (e.g. cutoff − 30 days) as a sensitivity check.
- "old fraud outlets mostly stopped" now gives its numbers (outlets with 3+ frauds before April vs their May-Jun claims).
- The report now says the inspector note is assumed to be written at submission, and explains that "approved" /
  "confirmed" describe the fault, not the fraud decision.
- Verifier round 2 (Step 4): 9/9 PASS.

---

## 2026-12-09 20:35 - Step 5: model

**Built.** `src/train.py` (about 1 minute): two time-based folds, LR vs LightGBM, ablations, fairness check,
calibration, final retrain. It writes `reports/model.md` and `models/model.pkl`.
`features.build_features_by_quarter` gained `label_lag_days` (default 0) for the 30-day label-delay ablation.

**Setup.**
- Fold A trains before 1 Apr 2026 and validates on Apr-Jun (2,136 claims, 45 frauds, cutoff 1 Apr).
- Fold B trains before 1 Jun and validates on June (720 claims, 22 frauds, cutoff 1 Jun).
- Training rows use quarterly label cutoffs.
- History is cut at 1 Jul 2026, so test claims are never read.
- Check rule = expected rupees > 0 (CLAUDE.md rule 8).

**Biggest finding: the pattern flipped on 1 May 2026.** A model trained only before April ranks April well
(ROC-AUC 0.73 LR) but ranks May-Jun claims *worse than random* (0.13). The old fraud outlets stopped and new ones
started (Step 4). So Fold A is a stress test, and **Fold B decides**, because it is the only fold whose training data
includes post-May claims.

**Tried, then changed (all decided on validation; test never used):**
1. **Calibration.**
   - First design: fit Platt out-of-time on a helper model trained on the window minus its last 3 months, then refit.
     It failed in Fold B: the helper had never seen a post-May claim, so the curve was almost flat (LR slope 0.34,
     highest p 14%) and the check rule never fired (0 checks).
   - Now: Platt is fitted on the final model's own scores for the last 3 months of its window. On Fold B validation
     this has lower log loss (0.105 vs 0.116) and total p 21.4 vs 22 actual frauds.
   - Risk: in-sample fit can be over-confident. On Fold A it is worse, because that model ranks upside down.
     Both methods are shown side by side in model.md section 7.
2. **Selection rule.**
   - The first rule weighed both folds equally. It picked LightGBM because of Fold A, where every model is worse
     than random after May, and it applied feature drops judged one by one.
   - Replaced by: Fold B decides. Keep LR unless LightGBM is better beyond the noise in net Rs or PR-AUC (paired
     bootstrap). Feature drops are tested cumulatively against the best full model.
   - Because this choice was made after seeing validation results, Fold B is somewhat optimistic. Logged openly.
3. **Fairer baseline added:** rule (e) with labels frozen at the cutoff (what a rule could use on test).

**Choice.**
- Logistic regression (C=0.1, balanced weights, log1p + scaling, one-hot) with Platt calibration.
- 28 features: dropped `new_partner` + `partner_age_days` (fairness; cost Rs 640 on Fold B, within the noise) and
  `serial_seen_before` + `p_labelled_claims` (clock risk; within the noise).
- LightGBM was not better beyond the noise on Fold B: net -1,784 (range -6,720 to 3,473); PR-AUC +0.108
  (range -0.027 to +0.241).
- Legacy down-weighting: no clear gain, so not used.
- Final on Fold B: net Rs 3,439 (range -1,280 to 9,755), 5 checks, 3 frauds caught, PR-AUC 0.361.
  This is within the noise of rule (e) with frozen labels (4,919).

**Honest limits.**
- The model does not clearly beat a one-line rule on one noisy month.
- Its value is a probability per claim (few checks; 3 of 5 were fraud in one month, a hint only), reasons per claim, and a signal that does not expire
  (a frozen-label 60-day rule flags nobody by September).
- 30-day label delay: Fold B PR-AUC 0.341 → 0.041 (all-features model; base rate 0.031). Kestrel must
  feed outcomes back monthly. Test labels are frozen for up to 3 months (vs at most 1 in Fold B), so
  expect Aug-Sep test performance below the Fold B figures.
- Open question: dropping partner behaviour scored better on Fold B (range of the gain 0 to 4,546). Kept it: not a
  planned step, one month of data, and it is the only label-free signal for brand-new outlets.

**Saved.** `models/model.pkl`: a plain dict with the pipeline, Platt (a, b), feature list, version 1.0.0, library
versions, validation numbers and test label cutoff 1 Jul 2026. 8.9 KB, no data rows, no partner IDs. It is
**committed**, because the app must start on a clean machine (CLAUDE.md rule 5).

**Verifier round 1 (Step 5): 9/9 PASS, with wording flags. Fixed:**
- PR-AUC typo in this log (0.361 → 0.341 for the all-features model).
- model.md now says the two feature drops each cost Rs 640 and pass only at the edge of a low-power noise test.
  They are justified by fairness and drift, not "free".
- Added caveats:
  - Calibration holds on Fold B only (it fails on Fold A).
  - Test labels are up to 3 months stale, so expect weaker results than Fold B.
  - The fairness result rests on a handful of checks.
- Softened "higher precision" (3 of 5 checks in one month).
- The accuracy column now names the 98.73% train baseline.
- Note: model.pkl stores `trained_on` = today's date, so it is byte-identical only when retrained on the same day.
  The predictions are identical.
- Verifier round 2 (Step 5): all PASS; numbers unchanged; one DECISIONS line softened.

---

## 2026-12-09 20:53 - Step 5b: rules written BEFORE running anything

Nothing for 5b has been run yet. These rules decide the outcome. They are committed to git before any 5b code
runs, so the commit time proves they came first.

**Rule for post-May weighting (as given):** adopt post-May weighting only if Fold B PR-AUC does not drop and the
partner-behaviour coefficients point the way the post-May data shows (more claims / more near-threshold → more fraud).

**How I will apply it exactly (fixed now):**
- Candidates: rows submitted on/after 1 May 2026 weighted 3× or 5×. The reference is unweighted (1×). All three use
  the same 27 features, the same model (logistic regression, C=0.1, balanced class weights) and the new out-of-time
  calibration.
- "PR-AUC does not drop": Fold B PR-AUC of the weighted model ≥ that of the 1× model (point estimate, 3 decimals).
- "Coefficients point the right way", on the scaled inputs:
  - p_claims_30d coef + p_claims_90d coef > 0. They are strongly correlated, so they are judged together.
  - p_near_threshold_share_90d coef > 0.
  - Both checks must hold in the Fold B model AND in the model refitted on all labelled data (the one that is saved).
- If both 3× and 5× pass: take the one with the higher Fold B PR-AUC; on a tie, the smaller weight (3×).
- If neither passes: keep 1× (unweighted).

**Fixed choices for 5b (not re-decided after seeing results):**
- Model family stays logistic regression.
- Features = the Step 5 final 28 minus inspector_note_present = 27. It duplicates partner_inspected and would
  give a confusing reason.
- Calibration = out-of-time, month by month. For each of the last 3 months M of a training window, fit the model
  only on claims before M and score M. Platt is fitted on those out-of-time scores only. Then the model is refitted on
  the whole window and that Platt curve is applied.
- Monthly backtest for Apr, May, Jun 2026: train on everything before the month start, label cutoff = month start,
  score that month.
- **Memo cost assumption (decided now, before seeing the numbers): lead with Rs 260 per check.**
  - It is the cost written in the ops policy (§4), so the memo uses the client's own rule.
  - It is the conservative choice: it never makes the model look better than Rs 0 would.
  - Farhan (Finance) asked for "fraud stopped per claim checked, in rupees", so fraud Rs caught per check is shown
    next to it.
  - Rs 0 per check ("the desk is fixed staff") is shown as a sensitivity only. Even if the salaries are already
    paid, each check still uses one of the 40 monthly slots.

## 2026-12-09 21:10 - Step 5b: results (after the rules above)

**Code.**
- `train.py`: `fit_model(..., calibration="oot_monthly")`, post-May weighting, monthly backtest, cost table.
  Step 5 sections 1-7 are kept as a record. 5b is report section 8; the final model is in section 9.
- `metrics.evaluate(check_cost=...)` and `fraud_rs_caught_per_check`, with a new hand-worked test (20 tests pass).
- Model version 1.1.0.

**Weighting (rule applied mechanically).**
- 1×: Fold B PR-AUC 0.381; direction wrong in both models.
- 3×: PR-AUC 0.428; direction wrong in the Fold B model (claims sum -0.017) → fails.
- 5×: PR-AUC 0.446; claims sum +0.131 (Fold B) / +0.262 (all data); near-threshold +0.023 / +0.230 → passes.
- **Adopted 5×.**
- Caveat: p_claims_30d alone is still negative. It overlaps with p_claims_90d, which the rule judges together.

**Out-of-time calibration: cleaner, but too flat right after the regime change.**
- The saved model's Platt slope is 0.21, so calibrated p tops out around 7%. Only 5 of the 2,136 Apr-Jun claims
  would pass the check rule.
- June backtest: 0 checks, although 9 of 17 claims rated 5-10% were fraud.
- Cause: May's calibration scores come from a model trained before May, which ranks May upside down (ROC-AUC 0.227).
- Ranking is unaffected. This is a known cost of the pre-registered choice. Not changed here.
- **Options for Kalpan to decide (none applied):**
  - (a) Keep it as it is. The curve sharpens by itself once months scored by post-May-trained models exist.
  - (b) Calibrate only on out-of-time months whose model saw post-May claims. Today that is June alone
    (22 frauds), and it cannot be validated out-of-time until July labels exist.
  - (c) Leave the regime-break month (May) out of the calibration set.

**Monthly backtest (5×, out-of-time).**

| Month | Net Rs | PR-AUC | Checks | Frauds caught |
|---|---|---|---|---|
| Apr | +9,296 | 0.282 | 9 | 2 (big-ticket) |
| May | -3,200 | 0.013 | 5 | 0 |
| Jun | 0 | 0.446 | 0 | 0 |
| **Total** | **+6,096** | | | |

- Rule (e) with frozen labels, same months: -11,242 total.
- May fails because its model never saw the new pattern.

**Cost sensitivity.**
- Backtest total: +6,096 at Rs 260 per check; +8,320 with the rule re-optimised for Rs 0.
- Fraud Rs caught per check: 1,021.
- The memo leads with Rs 260 (decided before the run; see above).

**Other.** `p_past_frauds` gets a negative sign while the rate and recent-fraud features are positive (collinear).
Step 9 reasons should explain the label-history group as one.

**Verifier round 1 (Step 5b): 7 PASS, 1 FAIL (wording). Fixed in model.md:**
- **(a) My pre-registered sentence was wrong as written.** "Rs 260 can only make the model look worse than Rs 0" is
  true only for the same checks. With the rule re-optimised for Rs 0, May is worse (-4,940 vs -3,200).
  The memo still leads with Rs 260; the reasoning is now stated precisely.
- **(b)** "Fixes itself" was replaced: the saved curve is frozen, so test scoring stays flat until the model is
  retrained and recalibrated with July+ labels. Leaving May out would give a slope of about 0.5 (the verifier
  measured 0.51).
- **(c)** "Duplicates" is now "largely overlaps": 1,189 of 9,353 inspected claims have no note.
- **(d)** Section 8.1 now says out-of-time calibration was chosen for method cleanliness and scores worse on Fold B.
- Also explained why Fold A PR-AUC is the same for every weight (no post-May rows in Fold A training).
- Verifier round 2 (Step 5b): all PASS; numbers unchanged. One more sentence in 8.1 made precise (text only; model.pkl md5 unchanged).

---

## 2026-12-09 22:23 - Step 5c: May 2026 left out of the calibration months (POST-HOC)

**Honest label: this was decided AFTER seeing the 5b results. It was not pre-registered.** Kalpan chose option (c)
from the 5b options list.

**Why.** May 2026 is the regime break. Its calibration scores come from a model trained before May, which ranks May
upside down (ROC-AUC 0.227). That single month flattened the curve.

**What stays the same.**
- Every remaining calibration month is still scored by a model trained only on earlier claims (out-of-time).
- Features, the 5× post-May weight and the model are unchanged, so ranking (PR-AUC, ROC-AUC) is identical to 5b.

**Before / after.**
- Saved model Platt slope: 0.21 → 0.51 (calibration months: Apr, May, Jun → Apr, Jun).
- June backtest model slope: 0.32 → 0.80 (calibration months: Mar, Apr, May → Mar, Apr).
- April and May backtest models are unchanged (May was not in their calibration window).

**Backtest with 5c.**

| Month | Checks | Frauds caught | Net Rs | 95% range |
|---|---|---|---|---|
| Apr | 9 | 2 | +9,296 | (unchanged) |
| May | 5 | 0 | -3,200 | (unchanged) |
| Jun | 6 | 5 | +7,549 | +1,721 to +15,568 (5b: 0 checks) |
| **Total** | 20 | 7 | **+13,645** | (5b +6,096) |

- Rule (e) with frozen labels: -11,242 total.
- June vs rule (e) frozen: +2,630, within the noise (-5,603 to +9,374).

**Caveat that must travel with these numbers.** The change was chosen after looking at June, so June's +7,549 is
optimistic: June is no longer a clean out-of-sample test of the calibration. The ranking result (PR-AUC 0.446) is
unaffected. Model version 1.2.0.

## 2026-12-09 22:30 - Steps 6-7: predictions and evidence reports

**Built.**
- `src/predict.py` → `predictions.csv`: 2,252 rows, calibrated p, in sample_submission's order.
  - Format checks run in the script, and `tests/test_predictions.py` repeats them; 21 tests pass.
  - Labels: build_features uses cutoff 1 Jul 2026, and as a second lock every history label on/after 1 Jul is blanked.
  - Behaviour features may use earlier test claims, which is what Kestrel would know on the day.
- `src/evaluate.py` → reports/evaluation.md, outlets.md, policy_whatif.md, expected_score.md.
  - It reads the out-of-time backtest scores that train.py writes to data/clean/backtest_predictions.csv (gitignored).

**Choices.**
- **Evidence = the monthly backtest** (Apr, May, Jun 2026, each scored by a model trained before that month).
  It is the closest thing to live use. Fold A is not used here because its one model goes stale over 3 months.
- **PR-AUC is computed on the probability.** metrics.evaluate computes it on whatever score it ranks by, here
  expected rupees, which gave different numbers (0.200 vs 0.282 in April). Caught and fixed before the verifier ran.
- **Outlet view uses labelled May-Jun claims,** plus Jul-Sep claim counts and average predicted p per outlet, so Ritu
  sees who is still active. All IDs are masked.
- **Policy page is framed as exposure only.** Before May the inspection was signed off by the partner itself, so we
  cannot claim inspection would have caught these frauds.
- **Expected score.**
  - Stand-in for test: June's claims scored at label ages of 0, 30 and 60 days, pooled.
  - Result: PR-AUC 0.22 (95% range 0.09-0.38), ROC-AUC 0.75 (0.63-0.85).
  - By label age: PR-AUC 0.45 (fresh, like July) → 0.14 (+30 days) → 0.11 (+60 days).

**Key numbers.**
- Backtest net: +Rs 13,645 (range -5,209 to +48,489), from 20 checks with 7 frauds caught.
- 13 of 20 checks were genuine; 38 of 45 frauds were missed.
- Top 40 per month instead: -Rs 36,162.
- 10 outlets explain 100% of post-May fraud Rs. Of the 45 new outlets active after May, 8 had a confirmed fraudulent claim.
- 73.4% of post-May fraud Rs was in auto-approved claims. Rs 1,900-1,999 fraud rate: 8.7% after May vs 0% before.
- predictions.csv: Σp = 92.4 expected frauds (4.1%). The May-Jun fraud rate would suggest about 57.

**Verifier round 1 (Steps 5c-7): 6 PASS, 2 FAIL (wording only). Every number recalculated and nothing leaked. Fixed:**
- **evaluation.md:** "Most May outlets caught in June" was overstated. Now computed: 3 of 6 outlets had June frauds
  caught (5 of their 16), one had June frauds all missed, and two filed no June fraud.
  "10 small claims" now says how many were under Rs 2,000.
- **outlets.md left out the evidence FOR Ritu's view.** 8 of 10 fraud outlets were new: 18% of new outlets vs under
  1% of older ones. It now says both halves: newness is a real risk marker after May, but most new outlets had no
  fraud, so a blanket rule would mostly hold honest partners.
  - The advice now separates repeat-fraud outlets from single-fraud ones (weaker evidence).
  - "Not spread across the network" is now limited to confirmed frauds.
- **expected_score.md:** the expected-fraud sentence pointed the wrong way. Σp 92.4 is ABOVE the ~57 the recent
  rate implies, so the post-hoc curve may be over-confident on test. Also added: the staleness replay ages labels
  across the May onset, so it may exaggerate the Aug-Sep drop.
- **policy_whatif.md:** added the evidence that 95 of 105 pre-May frauds were marked partner-inspected.
- Verifier round 2 (Steps 5c-7): all PASS; numbers unchanged.

---

## 2026-12-09 23:01 - Steps 8-9: API and screen

**Built.**
- `app/main.py` (FastAPI): POST /score, GET /meta, GET /health, and GET / serving the committed `frontend/dist`.
- `frontend/`: React 18 + Vite 5 + Tailwind 3, plain JavaScript, exact versions pinned.
- `tests/test_api.py`: 12 tests; 33 tests pass in total.

**Decisions.**
- **Same features as the model.** The API builds a one-row claim frame and calls `build_features()`. For 20 test
  claims its probability equals predictions.csv to 6 decimals (tested).
- **History at startup.**
  - `clean.history_from_raw(data_dir)` builds partner history straight from the raw pack in memory, so no
    data/clean is needed. clean.py was refactored to share `build_history()`; the rebuilt clean files are
    byte-identical.
  - **No pack:** the app still starts. Partner-history inputs are set to an "average outlet" (in the model's own
    scaled space, so they contribute nothing), and every response warns that full scoring needs the pack.
  - **Unknown partner:** treated as a new outlet with zero history (which is what the features mean), with a
    warning. Outlet-history reasons are hidden, because "filed 0 claims" would only reflect missing data.
- **Committed vs never committed.**
  - Committed: `app/catalogue.csv` (the 21 products: SKU, family, list price, warranty), as Kalpan allowed.
  - Never committed: partner and claim data.
  - Demo claims use fake partners (DEMO-01/02/03).
- **Reasons come from the model, with no LLM.**
  - Each input's contribution is coefficient × (scaled value − its training average). Inputs are grouped into 12
    plain reasons (outlet fraud record, outlet claim volume, outlet claim mix, auto-approval, amount vs list price,
    inspection/photo, customer history, warranty timing, product, partner type, serial format, description).
  - Shown: up to 3 groups that push risk up and at most 1 that pushes it down, each above 0.10 in log-odds.
  - A reason is dropped when its sentence would contradict the model. For example, "lower fraud rate" is not shown
    for a product whose rate is within 10% of the average.
  - Overlapping inputs, such as the label-history features with opposite signs, are explained together, so they
    never produce two contradictory sentences.
  - The aggregates needed for the wording are stored in model.pkl under `explain`: average inputs, typical outlet
    activity, fraud rates by product and partner type. Not retrained: predictions.csv and model.md are
    byte-identical.
- **Risk band:** low < 5% ≤ medium < 20% ≤ high. **Decision:** the expected-rupee rule, shown with the full
  calculation. A low-band claim can still be "check" when it is large; the screen explains this.
- **Finding from the demos.** Without an outlet's history the model is rarely confident: its strongest signals are
  outlet-level. A small near-threshold claim from an unknown outlet reaches about 6%. So the "Red flags" demo is a
  large claim (Rs 16,900, 96% of list price, 5 earlier claims, no photo or inspection): p is 5.5%, but the check
  pays (+Rs 316).
- **Friendly 422s** for missing fields, negative numbers, a bad Y/N value, bad dates, an unknown SKU, and blank
  form values.

**Verifier round 1 (Steps 8-9): 8/8 PASS.** It checked a fresh clone with no Node and no data, and API =
predictions.csv for all 2,252 test claims (exact). Fixed from its suggestions anyway:
- **Reachable contradiction:** an inspected claim under Rs 2,000 was told "approved without inspection". The
  auto-approval reason now checks `partner_inspected`. Regression test added.
- **Demo hints promised reasons the model does not give:** removed "no photo, no inspection" from the hints. In
  the model, "not inspected" and "no photo" roughly cancel out.
- **Outlet-mix reason:** shown only for a clearly unusual mix (at least 2× typical and at least 3 points above it).
  Small shares now show one decimal (1.4%, not 1%).
- **Wording:** "all N of them in the 90 days up to 30 Jun 2026"; negative rupees shown as "−Rs 602".
- **422 messages:** malformed JSON no longer shows a character position as the field name; an empty body gets a
  clear message. The screen shows the field list once, with form labels.
- 35 tests pass. frontend/dist was rebuilt.
- Verifier round 2 (Steps 8-9): all PASS. Fixed its one new nit: a single fraud reads "1 confirmed fraud on record, in the 90 days up to 30 Jun 2026" (no "all of them").

---

## 2026-12-10 02:11 - Demo outlets, README, repo check

**Synthetic demo outlets (`app/demo/`).**
- DEMO-01/02/03 get a made-up claim history from a seeded script (`make_demo_history.py`), clearly labelled
  synthetic. On a clean machine the examples now show realistic outlet reasons:

  | Demo | Probability | Band | Decision |
  |---|---|---|---|
  | DEMO-01 | ~94% | high | CHECK ("68% of recent claims just under Rs 2,000", "8 confirmed frauds") |
  | DEMO-02 | ~1% | low | PAY |
  | DEMO-03 | ~8% | medium | PAY |

- **Synthetic background (200 outlets, dense in the last 90 days).** Without it, DEMO-01's flood dominated the
  "all outlets" comparison, and clean DEMO-02 was told it had an unusual near-limit share (6.4% vs 1.4%).
  It is used only when the pack is absent.
- **Bug caught by the test:** first I added the demo claims to the real history. That shifted the network-wide
  averages, so real claims no longer matched predictions.csv (0.02555 vs 0.02511). Fixed: real claims are always
  scored against real history alone; demo claims against real + demo (or synthetic, without the pack).
- Every demo response carries a warning that the outlet is made up.

**README** is written for a reviewer on a clean machine: quick start, optional pack, reproduce table with measured
times, a curl example whose response was captured from a no-pack server, architecture, evidence links, decisions,
limitations, data policy. memo.md placeholder added.

**Repo check.**
- No TODO/FIXME, unused imports or uncalled functions (AST scan).
- The full pipeline re-run gives byte-identical reports and predictions.csv. model.pkl differs only in
  `trained_on`, so it was restored to the committed copy.
- 36 tests pass.
- README verifier (lean, fresh clone, README only): 6/6 PASS; curl response identical to README; 0 partner IDs in files or history.
