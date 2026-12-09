"""
API tests (FastAPI TestClient).

- valid claim -> 200 with every field; bad input -> friendly 422
- unknown partner -> 200 with a warning
- the app starts and scores with no data pack (empty folder)
- for 20 test claims the API probability equals predictions.csv (only when the data pack is present)
- GET / serves the committed frontend build
"""

import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.main import create_app  # noqa: E402

DATA_PRESENT = (ROOT / "data" / "train.csv").exists()
needs_data = pytest.mark.skipif(not DATA_PRESENT, reason="data pack not present (it is never committed)")

VALID = dict(claim_id="DEMO-CLAIM-2", submitted_at="2026-08-14T11:25", partner_id="DEMO-02", sku="KH-MG-02",
             product_serial="KH583920174", days_since_purchase=210, claim_amount_inr=2850, photo_attached="Y",
             partner_inspected="Y", claim_description="motor not running",
             inspector_note="Motor winding failure confirmed", customer_prior_claims=0)
FIELDS = ["claim_id", "fraud_probability", "risk_band", "decision", "rupee_calculation", "reasons",
          "reason_in_favour", "model_version", "fraud_results_known_up_to", "scoring_mode", "warnings"]


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())


@pytest.fixture(scope="module")
def bare_client(tmp_path_factory):
    return TestClient(create_app(tmp_path_factory.mktemp("no_data_pack")))


def test_valid_claim_returns_all_fields(client):
    r = client.post("/score", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert all(k in body for k in FIELDS)
    assert 0 <= body["fraud_probability"] <= 1
    assert body["risk_band"] in {"low", "medium", "high"} and body["decision"] in {"check", "pay"}
    calc = body["rupee_calculation"]
    p, amt = body["fraud_probability"], VALID["claim_amount_inr"]
    assert calc["expected_net_rs"] == pytest.approx(p * amt - (1 - p) * 380 - 260, abs=0.02)
    assert (body["decision"] == "check") == (calc["expected_net_rs"] > 0)
    assert len(body["reasons"]) <= 3 and all(x["direction"] == "up" for x in body["reasons"])
    assert body["reason_in_favour"] is None or body["reason_in_favour"]["direction"] == "down"
    assert body["fraud_results_known_up_to"] == "30 Jun 2026"


def test_missing_field_is_a_clear_422(client):
    r = client.post("/score", json={k: v for k, v in VALID.items() if k != "claim_amount_inr"})
    assert r.status_code == 422
    body = r.json()
    assert "claim_amount_inr is required" in body["detail"]
    assert body["errors"] == [{"field": "claim_amount_inr", "message": "is required"}]


@pytest.mark.parametrize("change, field, words", [
    ({"claim_amount_inr": -50}, "claim_amount_inr", "more than 0"),
    ({"days_since_purchase": -1}, "days_since_purchase", "cannot be negative"),
    ({"photo_attached": "maybe"}, "photo_attached", "Y or N"),
    ({"submitted_at": "yesterday"}, "submitted_at", "date and time"),
    ({"sku": "KH-XX-99"}, "sku", "not a Kestrel product code"),
])
def test_bad_input_is_a_friendly_422(client, change, field, words):
    r = client.post("/score", json={**VALID, **change})
    assert r.status_code == 422
    body = r.json()
    assert body["errors"][0]["field"] == field and words in body["errors"][0]["message"]
    assert body["detail"].startswith("Please check the claim:")


def test_unknown_partner_gets_a_warning(client):
    r = client.post("/score", json={**VALID, "partner_id": "NOT-A-PARTNER"})
    assert r.status_code == 200
    text = " ".join(r.json()["warnings"])
    assert ("not in the partner list" in text) if DATA_PRESENT else ("data pack" in text)


def test_app_starts_and_scores_without_the_data_pack(bare_client):
    assert bare_client.get("/health").json() == {"status": "ok", "model_version": "1.2.0", "history_loaded": False}
    r = bare_client.post("/score", json={**VALID, "partner_id": "SOME-OUTLET"})
    assert r.status_code == 200
    body = r.json()
    assert body["scoring_mode"] == "claim details only"
    assert any("data pack" in w for w in body["warnings"])
    assert not any("outlet" in x["text"].lower() for x in body["reasons"])   # no outlet-history reasons


@needs_data
def test_api_matches_predictions_csv_for_20_test_claims(client):
    test = pd.read_csv(ROOT / "data" / "clean" / "test_clean.csv").sample(20, random_state=0)
    pred = pd.read_csv(ROOT / "predictions.csv").set_index("claim_id")["score"]
    cols = ["claim_id", "submitted_at", "partner_id", "sku", "product_serial", "days_since_purchase",
            "claim_amount_inr", "photo_attached", "partner_inspected", "claim_description", "inspector_note",
            "customer_prior_claims"]
    for _, row in test.iterrows():
        body = {k: (None if pd.isna(row[k]) else row[k]) for k in cols}
        body["submitted_at"] = str(body["submitted_at"]).replace(" ", "T")
        body["days_since_purchase"], body["customer_prior_claims"] = int(row["days_since_purchase"]), int(row["customer_prior_claims"])
        r = client.post("/score", json=body)
        assert r.status_code == 200
        assert r.json()["fraud_probability"] == pytest.approx(pred[row["claim_id"]], abs=1e-6)  # file has 6 decimals


def test_meta_and_frontend(client):
    meta = client.get("/meta").json()
    assert meta["model_version"] == "1.2.0" and len(meta["skus"]) == 21
    page = client.get("/")
    assert page.status_code == 200 and '<div id="root">' in page.text
    asset = page.text.split('src="')[1].split('"')[0]
    assert client.get(asset).status_code == 200


def test_blank_form_values_get_friendly_messages(client):
    # What the screen sends when number/date boxes are left empty.
    r = client.post("/score", json={**VALID, "claim_amount_inr": None, "submitted_at": None, "partner_id": ""})
    assert r.status_code == 422
    msgs = {e["field"]: e["message"] for e in r.json()["errors"]}
    assert msgs == {"submitted_at": "is required (a date and time)", "partner_id": "cannot be empty",
                    "claim_amount_inr": "is required (a number)"}


def test_auto_approval_reason_respects_inspection(client):
    # An inspected claim under Rs 2,000 must never be told it was "approved without inspection".
    r = client.post("/score", json={**VALID, "claim_amount_inr": 1995, "partner_inspected": "Y"}).json()
    texts = [x["text"] for x in r["reasons"]] + ([r["reason_in_favour"]["text"]] if r["reason_in_favour"] else [])
    assert not any("without inspection" in t for t in texts)


def test_malformed_json_and_empty_body_messages(client):
    r = client.post("/score", content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and r.json()["errors"][0] == {"field": "", "message": "the request body is not valid JSON"}
    r = client.post("/score")
    assert r.status_code == 422 and "claim details are missing" in r.json()["detail"]


def test_demo_outlets_show_outlet_reasons_without_the_data_pack(bare_client):
    # The three demo outlets have SYNTHETIC history (app/demo/), so the examples work on a clean machine.
    fraud = {**VALID, "partner_id": "DEMO-01", "sku": "KH-AF-01", "claim_amount_inr": 1990, "photo_attached": "N",
             "partner_inspected": "N", "inspector_note": None, "customer_prior_claims": 1}
    r1, r2 = bare_client.post("/score", json=fraud).json(), bare_client.post("/score", json=VALID).json()
    assert r1["scoring_mode"] == r2["scoring_mode"] == "demo outlet (synthetic history)"
    assert r1["decision"] == "check" and r1["risk_band"] == "high"
    assert any("outlet" in x["text"] for x in r1["reasons"])
    assert r2["decision"] == "pay" and r2["risk_band"] == "low"
    assert any("synthetic" in w for w in r1["warnings"])
