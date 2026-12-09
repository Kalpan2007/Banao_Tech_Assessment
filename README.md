# Kestrel warranty-fraud check

A model and a one-screen app that score each warranty claim from Kestrel Home Appliances' service partners for fraud risk **before it is paid**, and recommend a check only when the expected rupees justify it.
It was built for Ritu Deshpande (Head of D2C Ops) as a 48-hour assessment. Python (pandas, scikit-learn) does the modelling, FastAPI serves the API, and the screen is React + Tailwind.
No paid API and no LLM are used. The plain-English reasons come from the model itself.

**Headline result.** In a monthly backtest (Apr-Jun 2026, each month scored by a model trained only on earlier claims), the check rule would have saved **Rs 13,645 net** after all costs. The 95% range is -Rs 5,209 to +Rs 48,489. It used 20 of the 120 checks the desk could make and caught 7 of 45 frauds.
- Checking the top 40 claims every month would have **lost** Rs 36,162.
- "Accuracy above 97%" is the wrong target: calling every claim genuine already scores 98.73%.
- Post-May fraud comes from **10 outlets**, plus the Rs 2,000 auto-approval rule, not from new partners as a group.
- Details: [reports/evaluation.md](reports/evaluation.md).

---

## Quick start (clean machine, about 2 minutes)

You need **Python 3.11+**. No API key, no Node, no data files.

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app
```

Open **http://127.0.0.1:8000**. Press one of the three **Load example** buttons, then **Score claim**:

| Example | What you should see |
|---|---|
| Repeat-fraud outlet (DEMO-01) | ~94%, high risk, **CHECK**, with outlet reasons (near-limit claim flood, confirmed frauds) |
| Clean outlet (DEMO-02) | ~1%, low risk, **PAY** |
| Borderline (DEMO-03) | ~8%, medium risk, **PAY** (a Rs 1,995 check would cost more than it is expected to save) |

The demo outlets are **made up**. Their claim history is synthetic (see [app/demo/](app/demo/README.md)), so the examples work without Kestrel's data. Any other partner ID is scored on its claim details only, and the response warns about this.

### Optional: full scoring with the data pack

Put the 8 pack files in `data/`: `train.csv`, `test_unlabelled.csv`, `partners.csv`, `products.csv`, `sample_submission.csv`, `README.txt`, `email-thread.txt`, `ops-policy.pdf`. Then restart `uvicorn app.main:app`. At startup the app builds every real outlet's claim history from the pack, and `GET /health` shows `"history_loaded": true`. The pack is checked against its original MD5 hashes and is never committed.

---

## Reproduce everything (needs the data pack in `data/`)

Run from the repo root with the venv active. The times are from a normal laptop.

| Step | Command | Time | Writes |
|---|---|---|---|
| 1 Clean | `python src/clean.py` | ~2 s | `data/clean/` (gitignored) |
| 2 Explore | `python src/explore.py` | ~7 s | `reports/explore_tables.md`, charts |
| 3 Baselines | `python src/baselines.py` | ~10 s | `reports/baselines.md` |
| 4 Features | `python src/feature_report.py` | ~4 s | `reports/features.md` |
| 5 Train | `python src/train.py` | ~1 min | `models/model.pkl`, `reports/model.md` |
| 6 Predict | `python src/predict.py` | ~4 s | `predictions.csv` (2,252 rows: `claim_id,score`) |
| 7 Evaluate | `python src/evaluate.py` | ~20 s | `reports/evaluation.md`, `outlets.md`, `policy_whatif.md`, `expected_score.md` |
| Tests | `python -m pytest -q` | ~20 s | 36 tests (data-dependent ones skip without the pack) |

Everything is seeded and deterministic. Re-running gives byte-identical reports and `predictions.csv`. `model.pkl` differs only in its `trained_on` date.

---

## API example

```bash
curl -s -X POST http://127.0.0.1:8000/score -H "Content-Type: application/json" -d '{"partner_id": "DEMO-01", "submitted_at": "2026-08-14T11:20", "sku": "KH-AF-01", "product_serial": "KH-482913570", "days_since_purchase": 120, "claim_amount_inr": 1990, "photo_attached": "N", "partner_inspected": "N", "claim_description": "display not working", "inspector_note": null, "customer_prior_claims": 1}'
```

(On Windows PowerShell, use `curl.exe` and put the JSON in a file: `-d "@claim.json"`.)

Response on a clean machine (no data pack):

```json
{
  "claim_id": null,
  "fraud_probability": 0.940002,
  "risk_band": "high",
  "decision": "check",
  "rupee_calculation": {
    "expected_fraud_stopped_rs": 1870.6,
    "expected_goodwill_cost_rs": 22.8,
    "check_cost_rs": 260,
    "expected_net_rs": 1587.8,
    "explanation": "94.0% chance of fraud x Rs 1,990 = Rs 1,871 expected fraud stopped, minus 6.0% x Rs 380 = Rs 23 goodwill if genuine, minus Rs 260 for the check = Rs 1,588. Positive, so checking is worth it.",
    "capacity_note": "The desk can check at most 40 claims a month; when more qualify, check the highest expected rupees first."
  },
  "reasons": [
    {"text": "68% of this outlet's recent claims were just under Rs 2,000 (typical outlet: 1.4%).", "direction": "up", "strength": 5.401},
    {"text": "This outlet has 8 confirmed frauds on record, all of them in the 90 days up to 30 Jun 2026.", "direction": "up", "strength": 4.266},
    {"text": "At Rs 1,990, the claim is just under the Rs 2,000 limit, so it is approved without inspection.", "direction": "up", "strength": 1.44}
  ],
  "reason_in_favour": null,
  "model_version": "1.2.0",
  "fraud_results_known_up_to": "30 Jun 2026",
  "scoring_mode": "demo outlet (synthetic history)",
  "warnings": ["DEMO-01 is a made-up demo outlet: its claim history is synthetic (app/demo/), not Kestrel data."]
}
```

Other endpoints:
- `GET /meta`: product list, model version, risk bands, check rule.
- `GET /health`: status and whether the pack is loaded.
- `GET /docs`: interactive API docs.

Bad input gets a friendly 422, for example `"Please check the claim: claim_amount_inr must be more than 0."`

---

## Architecture

```
app/          main.py (FastAPI: POST /score, /meta, /health, serves the screen at /)
              catalogue.csv (product list), demo/ (SYNTHETIC demo outlets)
frontend/     React + Vite + Tailwind source; dist/ is the committed build (no Node needed to run)
src/          clean.py, explore.py, baselines.py, features.py (the ONE build_features), train.py,
              predict.py, evaluate.py, metrics.py (net-rupee scoring), masking.py (Outlet A, B ... labels)
models/       model.pkl (logistic regression + calibration, feature list, version)
reports/      evidence: findings, baselines, features, model, evaluation, outlets, policy what-if, expected score
tests/        pytest (metrics, leakage, features, predictions format, API)
data/         the client's pack - gitignored, never committed
```

How one request flows:
1. The screen sends the claim form as JSON to `POST /score`.
2. FastAPI checks every field. Bad input returns a 422 that says which field to fix.
3. It adds the product's details (catalogue) and the outlet's details and claim history (data pack or demo history).
4. `build_features()`, the same function used in training, turns the claim plus history into model inputs, using fraud labels only up to 30 Jun 2026.
5. The model returns a calibrated probability. The rule `p × amount − (1−p) × 380 − 260 > 0` decides check or pay.
6. Grouped model contributions become up to 3 plain-English reasons (plus at most one in the claim's favour). The screen shows the result.

---

## Where the evidence is

- [reports/evaluation.md](reports/evaluation.md): does it work, and how often is it wrong (monthly backtest, error analysis, segments, calibration)
- [reports/model.md](reports/model.md): model choice, validation folds, ablations, fairness check, calibration history (Steps 5, 5b, 5c)
- [reports/outlets.md](reports/outlets.md): which (masked) outlets are behind post-May fraud
- [reports/policy_whatif.md](reports/policy_whatif.md): fraud rupees exposed under the Rs 2,000 auto-approval
- [reports/expected_score.md](reports/expected_score.md): what `predictions.csv` should score, and why Aug-Sep will be weaker
- [reports/findings.md](reports/findings.md), [reports/baselines.md](reports/baselines.md), [reports/features.md](reports/features.md): exploration, simple rules, feature audit
- [DECISIONS.md](DECISIONS.md): every decision, with time, what was tried, what was thrown away, and every verifier round
- [memo.md](memo.md): the one-page memo to Ritu

## Key decisions

- **Judged in rupees, not accuracy:** net Rs = fraud caught − Rs 380 goodwill per genuine claim held − Rs 260 per check (policy §4), at 40 checks a month at most. The 40 is a cap, not a target.
- **The score is a probability.** The check decision is separate and uses expected rupees, so a small claim needs a much higher probability before it is worth checking.
- **Time-based validation only.** Labels used as inputs are frozen at the start of the period being scored, as they would be in real use.
- **Simplest model within the noise:** LightGBM was not better beyond the noise, so the simpler logistic regression was kept. Partner age was dropped (fairness), as were two inputs that grow with time.
- **Choices made after seeing results are labelled as such:** the selection rule change in Step 5, and leaving May out of calibration in 5c. See DECISIONS.md.

## Known limitations

- **Few frauds:** 45 in the backtest (22 in June). Every figure is a range.
- **A new fraud pattern is invisible at first.** The model missed every May 2026 fraud, because it only learns about an outlet once that outlet's frauds are confirmed.
- **Labels are frozen at 1 Jul 2026,** so August and September will score lower than July. Kestrel should feed investigation results back monthly.
- **The calibration choice (leave May out) was made after looking at June,** so June's money figure is optimistic.
- **Small frauds are skipped on purpose:** a check rarely pays on a claim under about Rs 1,500.

## Data policy

The ops policy (§10) says Kestrel's data must not be published, and this repo is public. So:
- **Not in this repo:** the raw pack, cleaned data and the partner list. `data/` is gitignored.
- **Partner IDs** in every report are masked as "Outlet A, B …". The key stays in `data/` and the full git history has been scrubbed of real partner IDs.
- **What is committed:** code, reports with aggregates only, the product catalogue, the trained model (coefficients only, no rows), `predictions.csv` (the required deliverable: claim ID and score), and the synthetic demo data in `app/demo/`.
