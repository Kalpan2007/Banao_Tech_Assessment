"""
Tests for src/features.py build_features().

1. Leakage: no feature changes when we change anything about claims submitted at or after the current claim,
   or any label submitted on/after label_cutoff (or on/after the claim's own day).
2. Batch == single: a claim gets the same features whether scored in a batch or alone (as the API will).
3. Banned columns (is_fraud, resubmission_count, source, is_legacy, claim_id, ...) never change the output.
4. No missing values, even for a brand-new partner with no history.
5. A hand-worked example with exact expected numbers.
Tests marked "real data" run only when data/clean/ exists (it is gitignored, so they skip on a clean machine).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import BANNED_COLUMNS, FEATURE_COLUMNS, build_features  # noqa: E402

CLEAN = ROOT / "data" / "clean"
needs_data = pytest.mark.skipif(not (CLEAN / "history_claims.csv").exists(), reason="data/clean not present")
LOOKUPS = dict(onboarded_date="2025-06-01", partner_type="franchise", family="Air Fryer",
               list_price_inr=5000.0, warranty_months=12)


def claim(cid, when, partner="P1", amount=1500.0, photo="Y", serial="KH000000001", fraud=np.nan, **extra):
    row = dict(claim_id=cid, submitted_at=pd.Timestamp(when), partner_id=partner, product_serial=serial,
               days_since_purchase=100, claim_amount_inr=amount, photo_attached=photo, partner_inspected="N",
               claim_description="motor not running", inspector_note=np.nan, customer_prior_claims=0,
               is_fraud=fraud, resubmission_count=0, source="crm", is_legacy=0, **LOOKUPS)
    row.update(extra)
    return row


def random_history(n=400, seed=0):
    """Synthetic claims over Jan-Sep 2026 for 6 partners, some labels missing (undecided / test)."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-01")
    rows = []
    for i in range(n):
        when = start + pd.Timedelta(minutes=int(rng.integers(0, 270 * 24 * 60)))
        fraud = rng.choice([0, 1, np.nan], p=[0.8, 0.1, 0.1])
        rows.append(claim(f"C{i:04d}", when, partner=f"P{rng.integers(1, 7)}",
                          amount=float(rng.choice([800, 1950, 3500, 12000])), photo=rng.choice(["Y", "N"]),
                          serial=f"KH00000000{rng.integers(0, 9)}", fraud=fraud))
    return pd.DataFrame(rows).sort_values("submitted_at").reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------
def test_hand_worked_example():
    t = pd.Timestamp("2026-06-15 12:00")
    history = pd.DataFrame([
        claim("H1", t - pd.Timedelta(days=100), amount=900, fraud=1),     # labelled fraud, 100 days before
        claim("H2", t - pd.Timedelta(days=40), amount=1950, photo="N", fraud=0),
        claim("H3", t - pd.Timedelta(days=10), amount=500, fraud=1),       # after the label cutoff -> label unused
        claim("H4", t - pd.Timedelta(hours=1), amount=5000, fraud=np.nan),  # undecided, but still activity
        claim("H5", t, amount=700, fraud=1),                                # same moment -> never counts
        claim("H6", t + pd.Timedelta(days=1), amount=700, fraud=1),        # later -> never counts
    ])
    target = pd.DataFrame([claim("X", t, amount=1950)])
    f = build_features(target, history, label_cutoff=t - pd.Timedelta(days=20)).iloc[0]

    assert f["p_claims_30d"] == 2            # H3, H4
    assert f["p_claims_90d"] == 3            # H2, H3, H4
    assert f["serial_seen_before"] == 4      # H1-H4 share the serial; H5 (same moment) and H6 (later) do not count
    assert f["p_labelled_claims"] == 2       # H1, H2 (H3 is after the cutoff, H4 undecided)
    assert f["p_past_frauds"] == 1           # H1
    # label horizon = cutoff = t-20d; recent window = [t-110d, t-20d) -> H1 (t-100d) is inside
    assert f["p_recent_frauds"] == 1
    overall = (1 + 0) / 2                    # labels before the cutoff: H1=1, H2=0
    assert f["p_fraud_rate_smoothed"] == pytest.approx((1 + 20 * overall) / (2 + 20))
    assert f["near_threshold"] == 1 and f["auto_approved"] == 1 and f["after_policy_change"] == 1
    assert f["amount_to_list_price"] == pytest.approx(1950 / 5000)


def test_recent_frauds_window_exact():
    t = pd.Timestamp("2026-06-15 12:00")
    cutoff = pd.Timestamp("2026-06-01")
    history = pd.DataFrame([
        claim("A", cutoff - pd.Timedelta(days=91), fraud=1),   # outside the 90-day window
        claim("B", cutoff - pd.Timedelta(days=89), fraud=1),   # inside
        claim("C", cutoff - pd.Timedelta(hours=1), fraud=1),   # inside
        claim("D", cutoff + pd.Timedelta(days=1), fraud=1),    # after cutoff -> unused
    ])
    f = build_features(pd.DataFrame([claim("X", t)]), history, cutoff).iloc[0]
    assert f["p_recent_frauds"] == 2         # B, C (A is 91 days before the cutoff, D is after it)
    assert f["p_past_frauds"] == 3           # A, B, C
    assert f["p_labelled_claims"] == 3


def test_no_future_claims_and_no_labels_after_cutoff_change_anything():
    """For many claims: scramble every history row at/after the claim, and every label at/after the cutoff
    (or the claim's day). Features must be identical."""
    history = random_history()
    cutoff = pd.Timestamp("2026-05-01")
    rng = np.random.default_rng(1)
    for i in rng.choice(len(history), 40, replace=False):
        target = history.iloc[[i]]
        t = target["submitted_at"].iloc[0]
        base = build_features(target, history, cutoff)

        scrambled = history.copy()
        future = scrambled["submitted_at"] >= t
        scrambled.loc[future, "claim_amount_inr"] = 1999.0
        scrambled.loc[future, "photo_attached"] = "N"
        scrambled.loc[future, "partner_id"] = target["partner_id"].iloc[0]
        scrambled.loc[future, "product_serial"] = target["product_serial"].iloc[0]
        horizon = min(cutoff, t.normalize())
        late_label = (scrambled["submitted_at"] >= horizon) & scrambled["is_fraud"].notna()
        scrambled.loc[late_label, "is_fraud"] = 1 - scrambled.loc[late_label, "is_fraud"]
        extra = pd.DataFrame([claim("NEW", t + pd.Timedelta(minutes=5), partner=target["partner_id"].iloc[0],
                                    serial=target["product_serial"].iloc[0], fraud=1)])
        scrambled = pd.concat([scrambled, extra], ignore_index=True)

        pd.testing.assert_frame_equal(base, build_features(target, scrambled, cutoff))


def test_batch_equals_single():
    history = random_history(seed=3)
    claims = history.sample(60, random_state=0)
    batch = build_features(claims, history, "2026-07-01")
    for idx in claims.index:
        alone = build_features(claims.loc[[idx]], history, "2026-07-01")
        pd.testing.assert_frame_equal(batch.loc[[idx]], alone)
    # Same if the claim is NOT in history (a brand-new claim arriving at the API).
    alone = build_features(claims.iloc[[0]], history.drop(index=claims.index[0]), "2026-07-01")
    pd.testing.assert_frame_equal(batch.iloc[[0]], alone)


def test_banned_columns_are_never_used():
    assert not set(BANNED_COLUMNS) & set(FEATURE_COLUMNS)
    assert not any("month" in c or "partner_id" == c or "city" == c for c in FEATURE_COLUMNS)
    history = random_history(seed=4)
    claims = history.sample(50, random_state=1)
    base = build_features(claims, history, "2026-05-01")
    changed = claims.assign(is_fraud=1, resubmission_count=7, source="legacy_zoho", is_legacy=1,
                            first_submitted_at=pd.Timestamp("2020-01-01"),
                            claim_id=[f"Z{i}" for i in range(len(claims))])
    pd.testing.assert_frame_equal(base, build_features(changed, history, "2026-05-01"))
    # The claim's OWN label in history must not matter either (it is never before itself).
    for idx in claims.index[:20]:
        flipped = history.copy()
        flipped.loc[idx, "is_fraud"] = 1 - flipped.loc[idx, "is_fraud"] if pd.notna(flipped.loc[idx, "is_fraud"]) else 1
        pd.testing.assert_frame_equal(base.loc[[idx]], build_features(claims.loc[[idx]], flipped, "2026-05-01"))


def test_no_missing_values_for_brand_new_partner():
    history = random_history(seed=5)
    new = pd.DataFrame([claim("N1", "2026-08-01", partner="NEVER_SEEN", serial="KH999999999",
                              inspector_note=None, claim_description=None, photo_attached="N")])
    f = build_features(new, history, "2026-07-01")
    assert list(f.columns) == FEATURE_COLUMNS
    assert not f.isna().any().any()
    assert f["p_claims_90d"].iloc[0] == 0 and f["p_past_frauds"].iloc[0] == 0
    assert f["p_fraud_rate_smoothed"].iloc[0] > 0          # falls back to the overall rate, not 0 or NaN


def test_missing_input_column_is_a_clear_error():
    history = random_history(n=20)
    with pytest.raises(ValueError, match="missing columns"):
        build_features(history.drop(columns="family"), history, "2026-07-01")


# ---- real data (skipped on a clean machine) ---------------------------------------------------------------
@needs_data
def test_real_test_rows_have_no_missing_values_and_match_single_calls():
    history = pd.read_csv(CLEAN / "history_claims.csv")
    test = pd.read_csv(CLEAN / "test_clean.csv")
    batch = build_features(test, history, "2026-07-01")
    assert len(batch) == 2252 and not batch.isna().any().any()
    for idx in test.sample(40, random_state=0).index:
        pd.testing.assert_frame_equal(batch.loc[[idx]], build_features(test.loc[[idx]], history, "2026-07-01"))


OUTCOME_WORDS = ["fraud", "fake", "reject", "denied", "decline", "suspicious", "suspect", "investigat", "chargeback",
                 "blacklist", "recover", "not genuine", "tamper", "forged", "duplicate", "bogus", "scam", "penalt"]


@needs_data
def test_inspector_notes_have_no_outcome_words():
    history = pd.read_csv(CLEAN / "history_claims.csv")
    notes = history["inspector_note"].dropna().str.lower()
    hits = {w: int(notes.str.contains(w, regex=False).sum()) for w in OUTCOME_WORDS}
    assert sum(hits.values()) == 0, hits
