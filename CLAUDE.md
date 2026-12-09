# CLAUDE.md — Kestrel Warranty Fraud Assessment

Read this file fully before doing anything. It is the shared context for every session.

## Who I am and how to work with me
- I'm Kalpan, a full-stack developer (TypeScript/Next.js usually), doing this 48-hour internship assessment in Python.
- I want to LEARN while building. After every step, explain in simple English (a few short points):
  what you built, why, how the pieces connect, and what I should be able to explain in an interview.
- Keep code simple, readable and commented. Prefer boring and clear over clever.
- Work one step at a time. Do NOT jump ahead to later steps unless I ask.
- If something is unclear, reason it out yourself, decide, write the decision in DECISIONS.md, and tell me.

## The client and the problem
- Client: Kestrel Home Appliances (Pune). Sells air fryers, mixer-grinders, water purifiers, robot vacuums,
  induction cooktops, ceiling fans, room heaters. Claims come in through ~380 service partners
  (authorised service centres, franchises, freelance technicians).
- Problem: fraudulent warranty claims (mostly filed by service partners). Kestrel wants to flag likely fraud
  BEFORE paying a claim.
- Ritu Deshpande (Head of D2C Ops) asked for "accuracy above 97%" and thinks newer partners are the problem.
- Fraud rate is only ~1.27% (clean train), so "everything is genuine" already gets 98.73% accuracy (measured in Step 1). Accuracy is the wrong KPI.
  We report accuracy only next to that baseline, and lead with rupees.

## Facts from the pack (data/ folder)
- train.csv (~12,029 rows, Apr 2025–Jun 2026, has is_fraud), test_unlabelled.csv (2,252 rows, Jul–Sep 2026),
  partners.csv, products.csv, sample_submission.csv (claim_id, score), README.txt, email-thread.txt, ops-policy.pdf.
- Email (Tanmay, Data/IT): same claim_id can appear twice (partners re-submit bounced claims);
  blank is_fraud = still under investigation; legacy Zoho could not store blanks so old undecided cases became 0;
  serials are typed by partners and are messy.
- Email (Farhan, Finance): investigation desk can check 40 claims/month max. Wants "fraud stopped per claim
  checked, in rupees".
- Email (Meenal, Service Desk): since the May change small claims exploded; the same few outlets repeat;
  most new partners are fine.
- Policy §4 costs: genuine claim held = Rs 380 goodwill; fraud paid = full claim amount; each service contact/check = Rs 260.
- Policy §5: until 30 Apr 2026 every claim needed partner inspection. From 1 May 2026, claims under Rs 2,000
  are auto-approved without inspection. Max 40 investigations/month.
- Policy §9: source = legacy_zoho before 1 Oct 2025, crm after. Legacy resolution events were stored in UTC (not converted).
- Policy §10: data must NOT be published or uploaded to public repositories.
- First look: fraud ~1% before May 2026, ~2–3% in May–Jun 2026; inspection rate dropped from ~93% to ~22%.
  New partners show higher fraud overall but this may be confounded with the May change. A few partners
  (e.g. Outlet A, Outlet B, Outlet C, Outlet D) have many fraud cases.

## Hard rules (never break these)
1. data/ is gitignored. Never commit raw data. Only code, README, memo, reports, predictions.csv.
2. No leakage: only use information known when the claim is submitted. Partner history features must use
   only claims BEFORE that claim's date. Check text fields for outcome words.
3. Time-based validation only (train before Apr 2026, validate Apr–Jun 2026). Never random split.
4. One build_features() function in src/features.py, used by training, prediction AND the API.
5. No paid API in the product. Reasons come from the model, not an LLM. App must start on a clean machine.
6. Main metric: net rupees at 40 checks/month = fraud amount caught − 380 × genuine held − 260 × checks.
   Also report precision@40, recall, PR-AUC, and accuracy next to the 98.73% baseline.
7. predictions.csv goes in the repo root: one row per test claim_id, column "score", 2,252 rows.
8. The model outputs a fraud PROBABILITY p (0–1). That probability is what goes in predictions.csv ("score").
   The check/no-check decision is separate: check only if p × amount − (1−p) × 380 − 260 > 0
   (expected rupees saved by checking), then take at most 40 per month, highest expected rupees first.
9. Frozen label cutoff: label-based features (partner fraud history) use only labels from claims submitted
   before the evaluation period starts. Validation Apr–Jun 2026 → label_cutoff = 1 Apr 2026.
   Test Jul–Sep 2026 → label_cutoff = 1 Jul 2026 (the newest labels we have are from 30 Jun 2026).
   Behaviour features that need no label (claim counts, shares) may use every claim submitted before the claim.

## Tech stack (fixed — do not add anything else without asking me)
- Language: Python 3.11+, run in a venv (python -m venv .venv)
- Data: pandas, numpy
- Model: scikit-learn (logistic regression, metrics, pipeline) + lightgbm (gradient boosting)
- Charts: matplotlib (saved as PNG in reports/)
- API: FastAPI + uvicorn, single server
- Screen: React (Vite, JavaScript or TypeScript) + Tailwind CSS in frontend/. One screen only: claim form,
  "Load example" button, result card with score, check/no-check decision and plain-English reasons.
  Clean-machine rule: build it with `npm run build` and serve frontend/dist from FastAPI at GET /, and COMMIT
  frontend/dist, so the app runs with Python alone. Node is only needed to change the frontend.
  In dev, Vite proxies /score to FastAPI. Handle API errors politely in the UI.
- Model file: joblib (model.pkl)
- Tests: pytest + FastAPI TestClient
- Optional: Dockerfile only at the end, if time allows. Must also run without Docker.
- Why: Python for the model and API, React + Tailwind for a clean UI, still one start command
  (the built frontend is served by FastAPI), nothing paid, easy to run on a clean machine.
- All versions pinned in requirements.txt.

## Target repo structure
```
README.md  predictions.csv  memo.md  DECISIONS.md  CLAUDE.md  requirements.txt  .gitignore
data/        (gitignored)
src/         clean.py  explore.py  baselines.py  features.py  train.py  evaluate.py  predict.py
app/         main.py  (FastAPI: POST /score, serves frontend/dist at /)
frontend/    React + Vite + Tailwind source; dist/ is committed
reports/     evaluation.md + charts
tests/       test_api.py
```

## Deliverables (for reference)
1. predictions.csv + expected score and why  2. FastAPI POST /score + one React screen
3. Evidence report (works + how often it fails)  4. One-page memo to Ritu  5. 3-min screen recording
6. Submission form (note: one form question mentions "Vireo / 650 tickets a week" — copy-paste error from
   another brief; answer for Kestrel, 750 claims/month).

## Workflow for every step
1. Plan briefly (3–5 bullets), then build.
2. Log in DECISIONS.md: time, what you tried, what you changed, what you threw away, and why.
3. Verify: launch a SEPARATE verifier sub-agent that has not seen your reasoning. Give it only the step's
   goal and checklist. It runs the code, checks outputs and the hard rules, and reports PASS/FAIL per item.
   Fix every FAIL, then re-verify.
4. Report to me: what was built, verifier results, key numbers, and the "explain it to me" section.