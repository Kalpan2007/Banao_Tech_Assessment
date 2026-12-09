"""
Kestrel claim-scoring API (Step 8). One FastAPI server; it also serves the built React screen at GET /.

  POST /score   one raw claim (JSON) -> fraud probability, risk band, check/pay decision with the rupee
                calculation, up to 3 plain-English reasons (+ at most one in the claim's favour), warnings
  GET  /meta    SKU list, model version, risk bands, check rule
  GET  /health  is the model loaded, is partner history loaded
  GET  /        the screen (frontend/dist, committed, so no Node is needed to run the app)

Same features as training: every claim goes through features.build_features() and the saved model
(models/model.pkl), so the API gives exactly the probabilities in predictions.csv.

Partner history: built at startup from the raw pack in data/ (gitignored, never committed). If the pack is not
there the app still starts and scores with claim details only (partner-history inputs set to an average outlet),
and every response carries a warning. No paid API is used anywhere; reasons come from the model itself.

Run:  uvicorn app.main:app      (from the repo root)
"""

import sys
from datetime import datetime
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import clean  # noqa: E402
from features import (BEHAVIOUR_FEATURES, HISTORY_INPUT_COLUMNS, LABEL_FEATURES, KEYWORDS,  # noqa: E402
                      build_features)
from metrics import CHECK_COST_RS, GOODWILL_RS  # noqa: E402

MODEL_PATH = ROOT / "models" / "model.pkl"
CATALOGUE_PATH = ROOT / "app" / "catalogue.csv"     # product catalogue only (SKU, family, list price, warranty)
DEMO_DIR = ROOT / "app" / "demo"                    # SYNTHETIC demo outlets (DEMO-01/02/03) - made up, not Kestrel data
DIST = ROOT / "frontend" / "dist"
LOW_BAND, HIGH_BAND = 0.05, 0.20                   # risk bands: low < 5% <= medium < 20% <= high
REASON_MIN = 0.10                                  # effects smaller than this (log-odds) are not worth a reason
AUTO_LIMIT = 2000

# Model inputs grouped into one plain reason each, so overlapping inputs never give two confusing reasons.
GROUPS = {
    "fraud_history": ["p_past_frauds", "p_fraud_rate_smoothed", "p_recent_frauds"],
    "volume": ["p_claims_30d", "p_claims_90d", "p_volume_jump"],
    "mix": ["p_small_share_90d", "p_near_threshold_share_90d", "p_no_photo_share_90d"],
    "auto": ["auto_approved", "after_policy_change", "near_threshold"],
    "amount": ["claim_amount_inr", "amount_to_list_price"],
    "inspection": ["partner_inspected", "photo_attached"],
    "customer": ["customer_prior_claims"],
    "warranty": ["warranty_used", "near_warranty_end"],
    "product": ["family"],
    "partner_type": ["partner_type"],
    "serial": ["serial_format"],
    "description": list(KEYWORDS),
}
PARTNER_GROUPS = {"fraud_history", "volume", "mix"}     # need partner history to be meaningful
HISTORY_FEATURES = BEHAVIOUR_FEATURES + LABEL_FEATURES


# ---- request ------------------------------------------------------------------------------------------------------
class Claim(BaseModel):
    claim_id: str | None = None
    submitted_at: datetime
    partner_id: str = Field(min_length=1)
    sku: str = Field(min_length=1)
    product_serial: str = Field(min_length=1)
    days_since_purchase: int = Field(ge=0)
    claim_amount_inr: float = Field(gt=0)
    photo_attached: Literal["Y", "N"]
    partner_inspected: Literal["Y", "N"]
    claim_description: str
    inspector_note: str | None = None
    customer_prior_claims: int = Field(ge=0)

    @field_validator("photo_attached", "partner_inspected", mode="before")
    @classmethod
    def yes_no(cls, v):
        if isinstance(v, bool):
            return "Y" if v else "N"
        if isinstance(v, str) and v.strip().upper() in {"Y", "YES", "N", "NO"}:
            return v.strip().upper()[0]
        return v

    @field_validator("submitted_at")
    @classmethod
    def naive(cls, v: datetime) -> datetime:
        return v.replace(tzinfo=None)   # the data's timestamps are local times without a zone


FRIENDLY = {
    "missing": "is required",
    "greater_than": "must be more than 0",
    "greater_than_equal": "cannot be negative",
    "literal_error": "must be Y or N",
    "int_parsing": "must be a whole number",
    "int_from_float": "must be a whole number",
    "float_parsing": "must be a number",
    "datetime_from_date_parsing": "must be a date and time, e.g. 2026-07-15T10:30",
    "datetime_parsing": "must be a date and time, e.g. 2026-07-15T10:30",
    "string_too_short": "cannot be empty",
    "string_type": "must be text",
    "json_invalid": "the request body is not valid JSON",
    "int_type": "is required (a whole number)",
    "float_type": "is required (a number)",
    "datetime_type": "is required (a date and time)",
    "model_attributes_type": "the request body must be a JSON object with the claim fields",
}


def money(x: float) -> str:
    return f"Rs {x:,.0f}" if x >= 0 else f"\u2212Rs {abs(x):,.0f}"


def share_text(x: float) -> str:
    return f"{x:.1%}" if x < 0.10 else f"{x:.0%}"


def problem(errors: list[dict]) -> JSONResponse:
    text = "; ".join(f"{e['field']} {e['message']}" if e["field"] else e["message"] for e in errors)
    return JSONResponse(status_code=422, content={"detail": f"Please check the claim: {text}.", "errors": errors})


# ---- app ------------------------------------------------------------------------------------------------------------
def create_app(data_dir: Path | None = None) -> FastAPI:
    """Build the app. data_dir = folder with the raw pack (default: data/). Tests pass an empty folder."""
    data_dir = Path(data_dir) if data_dir is not None else clean.DATA_DIR
    bundle = joblib.load(MODEL_PATH)
    pipe = bundle["members"][0]["pipeline"]
    platt = bundle["members"][0]["platt"]
    features = bundle["features"]
    explain = bundle["explain"]
    out_names = [n.split("__", 1)[1] for n in pipe["prep"].get_feature_names_out()]
    col_feature = [next((f for f in features if n == f or n.startswith(f + "_")), n) for n in out_names]
    ref_mean = np.array(explain["transformed_mean"])
    coef = pipe["model"].coef_[0]
    label_cutoff = pd.Timestamp(bundle["label_cutoff_for_scoring"])
    known_up_to = (label_cutoff - pd.Timedelta(days=1)).strftime("%d %b %Y")
    catalogue = pd.read_csv(CATALOGUE_PATH).set_index("sku")

    # Synthetic demo outlets (committed, made up) so the screen's examples show outlet reasons on any machine.
    demo_history = pd.read_csv(DEMO_DIR / "demo_history.csv", parse_dates=["submitted_at"])
    demo_partners = pd.read_csv(DEMO_DIR / "demo_partners.csv", dtype=str).set_index("partner_id")
    demo_ids = {"DEMO-01", "DEMO-02", "DEMO-03"}

    # Real partner history from the raw pack, if present (never committed).
    real_loaded, pack_note, history_end = False, None, None
    try:
        history, partners = clean.history_from_raw(data_dir)
        history["submitted_at"] = pd.to_datetime(history["submitted_at"])
        history_end = history["submitted_at"].max()
        partners = partners.set_index("partner_id")
        real_loaded = True
    except FileNotFoundError:
        pack_note = (f"Partner history is not loaded (no data pack in {data_dir.name}/): this claim was scored "
                     "with its own details only, treating the outlet as average. Put the data pack in data/ "
                     "for full scoring.")
    except RuntimeError as err:   # pack present but changed: refuse to use it
        pack_note = f"Partner history was not loaded because the data pack failed its integrity check ({err})."
    # Real claims are always scored against the real history alone (so the API equals predictions.csv exactly);
    # demo claims against the real network + the three demo outlets, or, with no pack, the synthetic background.
    if real_loaded:
        mine = demo_history[demo_history["partner_id"].isin(demo_ids)]
        history_demo = pd.concat([history, mine[HISTORY_INPUT_COLUMNS + ["claim_id"]]], ignore_index=True)
        partners = pd.concat([partners, demo_partners.loc[sorted(demo_ids)]])
    else:
        history = history_demo = demo_history     # non-demo claims then have their history inputs neutralised
        partners = demo_partners
    demo_note = ("{pid} is a made-up demo outlet: its claim history is synthetic (app/demo/), not Kestrel data.")

    app = FastAPI(title="Kestrel claim scoring", version=bundle["version"],
                  description="Scores one warranty claim for fraud risk. No paid API; reasons come from the model.")

    @app.exception_handler(RequestValidationError)
    async def friendly_422(request: Request, exc: RequestValidationError):
        errors = []
        for e in exc.errors():
            field = ".".join(x for x in e["loc"] if isinstance(x, str) and x != "body")
            message = FRIENDLY.get(e["type"], e["msg"])
            if not field and e["type"] == "missing":
                message = "the claim details are missing (send them as a JSON object)"
            errors.append({"field": field, "message": message})
        return problem(errors)

    # ---- scoring ----
    def claim_frame(claim: Claim) -> tuple[pd.DataFrame, list[str], bool]:
        warnings, known = [], False
        prod = catalogue.loc[claim.sku]
        row = claim.model_dump()
        row.update(family=prod["family"], list_price_inr=float(prod["list_price_inr"]),
                   warranty_months=int(prod["warranty_months"]),
                   onboarded_date=pd.Timestamp(claim.submitted_at).normalize(), partner_type="unknown")
        is_demo = claim.partner_id in demo_ids
        if is_demo or (real_loaded and claim.partner_id in partners.index):
            known = True
            row.update(onboarded_date=pd.Timestamp(partners.at[claim.partner_id, "onboarded_date"]),
                       partner_type=partners.at[claim.partner_id, "partner_type"])
            if is_demo:
                warnings.append(demo_note.format(pid=claim.partner_id))
        elif real_loaded:
            warnings.append(f"Partner {claim.partner_id} is not in the partner list: treated as a new partner "
                            "with no history.")
        if claim.days_since_purchase > int(prod["warranty_months"]) * 30.4375:
            warnings.append("The purchase date is outside the product's warranty period.")
        ts = pd.Timestamp(claim.submitted_at)
        if history_end is not None and ts > history_end + pd.Timedelta(days=1):
            warnings.append(f"The claim date is after the latest claim in our history ({history_end:%d %b %Y}): the "
                            "outlet's recent activity may be undercounted.")
        if ts < pd.Timestamp("2025-04-01"):
            warnings.append("The claim date is before our data starts (Apr 2025).")
        return pd.DataFrame([row]), warnings, known

    def score_claim(claim: Claim) -> dict:
        frame, warnings, known = claim_frame(claim)
        demo = claim.partner_id in demo_ids
        X = build_features(frame, history_demo if demo else history, label_cutoff)
        z = pipe["prep"].transform(X[features])
        if not real_loaded and not demo:   # no pack: partner-history inputs set to an average outlet (contribute 0)
            idx = [i for i, f in enumerate(col_feature) if f in HISTORY_FEATURES]
            z[:, idx] = ref_mean[idx]
            warnings.insert(0, pack_note)
        p_raw = np.clip(pipe["model"].predict_proba(z)[:, 1], 1e-6, 1 - 1e-6)   # same steps as train.predict_proba
        raw = np.log(p_raw / (1 - p_raw))
        p = float(1 / (1 + np.exp(-(platt[0] * raw[0] + platt[1]))))
        contrib = coef * (z[0] - ref_mean)
        f = X.iloc[0]
        amount = claim.claim_amount_inr
        ev = p * amount - (1 - p) * GOODWILL_RS - CHECK_COST_RS
        decision = "check" if ev > 0 else "pay"
        band = "high" if p >= HIGH_BAND else "medium" if p >= LOW_BAND else "low"
        up, down = reasons(contrib, f, claim, frame.iloc[0], known and (real_loaded or demo))
        return {
            "claim_id": claim.claim_id,
            "fraud_probability": round(p, 6),
            "risk_band": band,
            "decision": decision,
            "rupee_calculation": {
                "expected_fraud_stopped_rs": round(p * amount, 2),
                "expected_goodwill_cost_rs": round((1 - p) * GOODWILL_RS, 2),
                "check_cost_rs": CHECK_COST_RS,
                "expected_net_rs": round(ev, 2),
                "explanation": (f"{p:.1%} chance of fraud x Rs {amount:,.0f} = Rs {p * amount:,.0f} expected fraud "
                                f"stopped, minus {1 - p:.1%} x Rs {GOODWILL_RS} = Rs {(1 - p) * GOODWILL_RS:,.0f} "
                                f"goodwill if genuine, minus Rs {CHECK_COST_RS} for the check = {money(ev)}. "
                                + ("Positive, so checking is worth it." if ev > 0 else
                                   "Negative, so paying is cheaper than checking.")),
                "capacity_note": "The desk can check at most 40 claims a month; when more qualify, check the "
                                 "highest expected rupees first.",
            },
            "reasons": up,
            "reason_in_favour": down,
            "model_version": bundle["version"],
            "fraud_results_known_up_to": known_up_to,
            "scoring_mode": ("demo outlet (synthetic history)" if demo else
                             "full" if real_loaded else "claim details only"),
            "warnings": warnings,
        }

    # ---- plain-English reasons ----
    def reasons(contrib, f, claim: Claim, row, partner_history: bool):
        group_effect = {g: float(sum(contrib[i] for i, c in enumerate(col_feature) if c in cols))
                        for g, cols in GROUPS.items()}
        typical = explain["typical_recent"]
        texts = []
        for g, eff in group_effect.items():
            if abs(eff) < REASON_MIN or (g in PARTNER_GROUPS and not partner_history):
                continue
            t = reason_text(g, eff > 0, f, claim, row, typical, contrib)
            if t:
                texts.append({"text": t, "direction": "up" if eff > 0 else "down", "strength": round(abs(eff), 3)})
        ups = sorted([t for t in texts if t["direction"] == "up"], key=lambda t: -t["strength"])[:3]
        downs = sorted([t for t in texts if t["direction"] == "down"], key=lambda t: -t["strength"])[:1]
        return ups, (downs[0] if downs else None)

    def reason_text(g, up, f, claim: Claim, row, typical, contrib):
        """One plain sentence per group; returns None when the wording would contradict the model (no reason)."""
        amt = claim.claim_amount_inr
        if g == "fraud_history":
            past, recent = int(round(f["p_past_frauds"])), int(round(f["p_recent_frauds"]))
            if up and past > 0:
                if past == 1:
                    return ("This outlet has 1 confirmed fraud on record"
                            + (f", in the 90 days up to {known_up_to}." if recent else "."))
                when = "all of them" if recent == past else f"{recent} of them"
                return (f"This outlet has {past} confirmed frauds on record"
                        + (f", {when} in the 90 days up to {known_up_to}." if recent else "."))
            if not up and past == 0:
                return "This outlet has no confirmed fraud on record."
            return None
        if g == "volume":
            n90, typ = int(f["p_claims_90d"]), int(typical["p_claims_90d"])
            if up and n90 > typ:
                return f"This outlet filed {n90} claims in the last 90 days, above normal (a typical outlet files {typ})."
            if not up and n90 <= typ:
                return f"This outlet filed {n90} claims in the last 90 days, not more than a typical outlet ({typ})."
            return None
        if g == "mix":
            names = {"p_near_threshold_share_90d": "just under Rs 2,000", "p_small_share_90d": "under Rs 2,000",
                     "p_no_photo_share_90d": "without a photo"}
            effects = {c: sum(contrib[i] for i, x in enumerate(col_feature) if x == c) for c in names}
            c = max(effects, key=lambda k: effects[k] if up else -effects[k])
            share, typ = f[c], typical[c]
            clear_gap = share >= 2 * typ and share - typ >= 0.03     # only a clearly unusual mix is worth a reason
            if (up and clear_gap) or (not up and share <= typ):
                return (f"{share_text(share)} of this outlet's recent claims were {names[c]} "
                        f"(typical outlet: {share_text(typ)}).")
            return None
        if g == "auto":
            if f["auto_approved"]:
                if not up:
                    return None
                if claim.partner_inspected == "N":
                    return (f"At Rs {amt:,.0f}, the claim is just under the Rs 2,000 limit, so it is approved without "
                            "inspection." if f["near_threshold"] else
                            "The claim is under Rs 2,000, so it is approved without inspection.")
                return (f"At Rs {amt:,.0f}, the claim is just under the Rs 2,000 auto-approval limit, where most recent "
                        "fraud has been." if f["near_threshold"] else
                        "The claim is under the Rs 2,000 auto-approval limit, where most recent fraud has been.")
            if not up:
                return (f"At Rs {amt:,.0f} the claim is above the Rs 2,000 auto-approval limit; most recent fraud "
                        "has been in smaller, auto-approved claims." if f["after_policy_change"] else
                        "Filed before the May 2026 rule change, when every claim needed an inspection.")
            return None
        if g == "amount":
            ratio = f["amount_to_list_price"]
            text = (f"The claim is {ratio:.0%} of the product's list price "
                    f"(Rs {amt:,.0f} of Rs {row['list_price_inr']:,.0f}).")
            if up and ratio >= 0.35:
                return text
            if not up and ratio < 0.35:
                return text
            return None
        if g == "inspection":
            insp, photo = claim.partner_inspected == "Y", claim.photo_attached == "Y"
            if up and not (insp and photo):
                return ("The partner did not inspect the unit and no photo was attached." if not insp and not photo
                        else "No photo was attached." if not photo else "The partner did not inspect the unit.")
            if not up and (insp or photo):
                return ("The unit was inspected and a photo was attached." if insp and photo
                        else "The unit was inspected." if insp else "A photo was attached.")
            return None
        if g == "customer":
            n = claim.customer_prior_claims
            if up and n > 0:
                return f"The customer has made {n} earlier claim{'s' if n != 1 else ''}."
            if not up and n == 0:
                return "The customer has no earlier claims."
            return None
        if g == "warranty":
            used = f["warranty_used"]
            if up and used >= 0.9:
                return f"Filed near the end of the warranty ({used:.0%} of the period used)."
            if up and used < 0.25:
                return f"Filed early in the warranty ({used:.0%} of the period used)."
            return None
        if g in ("product", "partner_type"):
            key = row["family"] if g == "product" else row["partner_type"]
            rates = explain["family_fraud_rate" if g == "product" else "partner_type_fraud_rate"]
            if key not in rates:
                return None
            r, overall = rates[key], explain["overall_fraud_rate"]
            name = key if g == "product" else key.replace("_", " ").replace("authorised", "authorised")
            noun = f"{name} claims" if g == "product" else f"Claims from {name}s"
            if abs(r - overall) < 0.1 * overall:      # too close to call: a reason would only confuse
                return None
            if (up and r > overall) or (not up and r < overall):
                return (f"{noun} have had a {'higher' if r > overall else 'lower'} fraud rate "
                        f"({r:.1%} vs {overall:.1%} overall).")
            return None
        if g == "serial":
            fmt = f["serial_format"]
            if up and fmt in ("hyphen", "lowercase"):
                return f"The serial number was typed in an unusual way ({'with a hyphen' if fmt == 'hyphen' else 'in lower case'})."
            if not up and fmt == "standard":
                return "The serial number is in the standard format."
            return None
        if g == "description":
            return (f"The fault description (\"{claim.claim_description[:60]}\") is a type that has had slightly "
                    "more fraud.") if up else None
        return None

    # ---- routes ----
    @app.post("/score")
    def score(claim: Claim):
        if claim.sku not in catalogue.index:
            return problem([{"field": "sku", "message": f"'{claim.sku}' is not a Kestrel product code "
                                                        "(see GET /meta for the list)"}])
        return score_claim(claim)

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": bundle["version"], "history_loaded": real_loaded}

    @app.get("/meta")
    def meta():
        return {
            "model_version": bundle["version"],
            "fraud_results_known_up_to": known_up_to,
            "history_loaded": real_loaded,
            "scoring_mode": "full" if real_loaded else "claim details only",
            "demo_outlets": sorted(demo_ids),
            "skus": [{"sku": s, "family": r["family"], "list_price_inr": float(r["list_price_inr"]),
                      "warranty_months": int(r["warranty_months"])} for s, r in catalogue.iterrows()],
            "risk_bands": {"low": f"below {LOW_BAND:.0%}", "medium": f"{LOW_BAND:.0%} to {HIGH_BAND:.0%}",
                           "high": f"{HIGH_BAND:.0%} or more"},
            "check_rule": f"check if p x amount - (1-p) x {GOODWILL_RS} - {CHECK_COST_RS} > 0; at most 40 a month",
        }

    if (DIST / "index.html").exists():
        if (DIST / "assets").exists():
            app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

        @app.get("/", include_in_schema=False)
        def index():
            return FileResponse(DIST / "index.html")
    else:
        @app.get("/", include_in_schema=False)
        def index():
            return HTMLResponse("<p>Frontend not built. Run <code>npm run build</code> in frontend/, or use /docs.</p>")

    return app


app = create_app()
