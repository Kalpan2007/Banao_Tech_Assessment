"""
The ONE place features are made: build_features(claims, history, label_cutoff).
Training, prediction (predictions.csv) and the API all call this same function (hard rule 4).

Inputs
  claims        the claims to describe (one row each). Needs the claim form fields plus the partner and product
                lookup columns that clean.join_lookups adds (onboarded_date, partner_type, family, list_price_inr,
                warranty_months).
  history       every claim we know about (data/clean/history_claims.csv: train incl. undecided + test).
                is_fraud is 0/1 where decided, blank (NaN) where unknown.
  label_cutoff  frozen date: only labels of claims submitted BEFORE this date may be used (CLAUDE.md rule 9).
                Validation Apr-Jun 2026 -> 2026-04-01. Test Jul-Sep 2026 -> 2026-07-01.

Three groups of features
  1. Claim features      - read straight off the claim form / product / partner record.
  2. Partner behaviour   - counts and shares of the partner's EARLIER claims (strictly earlier timestamp). No labels.
  3. Partner label history - the partner's past confirmed fraud, using only labels before BOTH label_cutoff and
                           the claim's own calendar day, smoothed so partners with few claims are not extreme.

Why the output for a claim never depends on the other claims in the batch: every history feature is read from
`history`, never from `claims`. So scoring 2,252 test claims at once or one claim through the API gives the same
numbers (tests/test_features.py checks this).

Never used as features (hard rule 2 / leakage / not known at submission or not meaningful):
  is_fraud, resubmission_count, first_submitted_at, source, is_legacy, claim_id, calendar month, partner_id itself,
  city (fraud by city was explained by a few outlets, Step 2).
"""

import re

import numpy as np
import pandas as pd

from clean import POLICY_CHANGE_DATE, normalise_serial

# ---- settings (each one explained where it is used) --------------------------------------------------------
AUTO_APPROVE_LIMIT_RS = 2000      # policy §5: claims under Rs 2,000 auto-approved from 1 May 2026
NEAR_THRESHOLD_RS = (1900, 2000)  # Rs 1,900-1,999: just under the auto-approve limit
NEW_PARTNER_DAYS = 365            # "new partner" = onboarded within 12 months before the claim (Step 2)
NEAR_WARRANTY_END = 0.90          # last 10% of the warranty period
DAYS_PER_MONTH = 30.4375
SHARE_WINDOW_DAYS = 90            # window for the partner's recent claim mix
SHARE_SMOOTHING = 5               # pseudo-claims pulling a partner's shares towards the all-partner share
VOLUME_EARLIER_DAYS = (30, 210)   # "earlier average" = days 30-210 before the claim (6 months, per 30 days)
LABEL_SMOOTHING = 20              # pseudo-claims pulling a partner's fraud rate towards the overall rate
RECENT_FRAUD_DAYS = 90            # "recent" confirmed fraud = within 90 days before the label horizon

# Simple keyword flags on the free-text fault description (lower-cased). Fault words only - no outcome words.
KEYWORDS = {
    "kw_water": r"leak|water",
    "kw_display": r"display|indicator|remote",
    "kw_heat_smell": r"heat|burn|smell",
    "kw_motor_noise": r"motor|jam|noise|blade",
    "kw_power": r"power|charg|mcb|trip",
}

CLAIM_FEATURES = [
    "claim_amount_inr", "amount_to_list_price", "near_threshold", "after_policy_change", "auto_approved",
    "warranty_used", "near_warranty_end", "photo_attached", "partner_inspected", "inspector_note_present",
    "customer_prior_claims", "family", "partner_type", "partner_age_days", "new_partner", "serial_format",
    "serial_seen_before", *KEYWORDS,
]
BEHAVIOUR_FEATURES = [
    "p_claims_30d", "p_claims_90d", "p_small_share_90d", "p_near_threshold_share_90d", "p_no_photo_share_90d",
    "p_volume_jump",
]
LABEL_FEATURES = ["p_labelled_claims", "p_past_frauds", "p_fraud_rate_smoothed", "p_recent_frauds"]
FEATURE_COLUMNS = CLAIM_FEATURES + BEHAVIOUR_FEATURES + LABEL_FEATURES
CATEGORICAL_FEATURES = ["family", "partner_type", "serial_format"]

# Columns that must NEVER feed a feature (checked by tests and the verifier).
BANNED_COLUMNS = ["is_fraud", "resubmission_count", "first_submitted_at", "source", "is_legacy", "claim_id"]

CLAIM_INPUT_COLUMNS = [
    "submitted_at", "partner_id", "product_serial", "days_since_purchase", "claim_amount_inr", "photo_attached",
    "partner_inspected", "claim_description", "inspector_note", "customer_prior_claims",
    "onboarded_date", "partner_type", "family", "list_price_inr", "warranty_months",
]
HISTORY_INPUT_COLUMNS = ["submitted_at", "partner_id", "product_serial", "claim_amount_inr", "photo_attached",
                         "is_fraud"]


# ---- small helpers -----------------------------------------------------------------------------------------
def _check_columns(df: pd.DataFrame, needed: list[str], name: str) -> None:
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"build_features(): `{name}` is missing columns {missing}")


def _ns(values) -> np.ndarray:
    """Datetimes -> int64 nanoseconds, so we can use fast numpy searchsorted."""
    return pd.to_datetime(pd.Series(values)).to_numpy("datetime64[ns]").astype(np.int64)


def _yes(series: pd.Series) -> pd.Series:
    return (series.astype(str).str.strip().str.upper() == "Y").astype(int)


def serial_format(raw_serial: pd.Series) -> pd.Series:
    """How the partner TYPED the serial (they are hand-typed, Tanmay's email): standard / lower-case / hyphen / space."""
    s = raw_serial.fillna("").astype(str)
    out = pd.Series("other", index=s.index)
    out[s.str.fullmatch(r"KH\d{9}")] = "standard"
    out[s.str.fullmatch(r"kh\d{9}", flags=re.IGNORECASE) & ~s.str.startswith("KH")] = "lowercase"
    out[s.str.contains("-", regex=False)] = "hyphen"
    out[s.str.match(r"^\s")] = "leading_space"
    return out


def _window_sums(claim_keys, claim_lo, claim_hi, hist_keys, hist_t, hist_vals) -> np.ndarray:
    """
    For each claim i: sum of hist_vals over history rows with the same key and claim_lo[i] <= time < claim_hi[i].
    (Strictly before claim_hi, so a claim never counts itself or anything at the same moment or later.)
    Done per key with sorted times + cumulative sums + searchsorted, so it is fast and exact.
    """
    hist_vals = np.asarray(hist_vals, dtype=float)
    if hist_vals.ndim == 1:
        hist_vals = hist_vals[:, None]                 # one value column
    out = np.zeros((len(claim_keys), hist_vals.shape[1]))
    hist_groups = pd.Series(np.arange(len(hist_keys))).groupby(np.asarray(hist_keys)).indices
    claim_groups = pd.Series(np.arange(len(claim_keys))).groupby(np.asarray(claim_keys)).indices
    for key, rows in claim_groups.items():
        if key not in hist_groups:
            continue                                   # partner / serial never seen before -> zeros
        pos = hist_groups[key]
        order = np.argsort(hist_t[pos], kind="stable")
        times = hist_t[pos][order]
        cum = np.vstack([np.zeros(hist_vals.shape[1]), np.cumsum(hist_vals[pos][order], axis=0)])
        hi = np.searchsorted(times, claim_hi[rows], side="left")
        lo = np.searchsorted(times, claim_lo[rows], side="left")
        out[rows] = cum[hi] - cum[np.minimum(lo, hi)]
    return out


# ---- the one feature function ------------------------------------------------------------------------------
def build_features(claims: pd.DataFrame, history: pd.DataFrame, label_cutoff) -> pd.DataFrame:
    """
    Returns one row per claim (same index as `claims`) with the columns in FEATURE_COLUMNS, no missing values.
    Categorical columns (family, partner_type, serial_format) are strings; everything else is numeric.
    """
    _check_columns(claims, CLAIM_INPUT_COLUMNS, "claims")
    _check_columns(history, HISTORY_INPUT_COLUMNS, "history")
    label_cutoff = pd.Timestamp(label_cutoff)

    c = claims[CLAIM_INPUT_COLUMNS].copy()       # only the allowed inputs - banned columns cannot leak in
    c["submitted_at"] = pd.to_datetime(c["submitted_at"])
    c["onboarded_date"] = pd.to_datetime(c["onboarded_date"])
    if c["submitted_at"].isna().any():
        raise ValueError("build_features(): every claim needs a submitted_at time")
    amount = c["claim_amount_inr"].astype(float)
    after_policy = c["submitted_at"] >= POLICY_CHANGE_DATE

    f = pd.DataFrame(index=claims.index)

    # ---- 1. claim features ------------------------------------------------------------------------------
    f["claim_amount_inr"] = amount
    f["amount_to_list_price"] = amount / c["list_price_inr"].astype(float)
    f["near_threshold"] = amount.between(*NEAR_THRESHOLD_RS, inclusive="left").astype(int)
    f["after_policy_change"] = after_policy.astype(int)            # policy regime flag, not a calendar month
    f["auto_approved"] = ((amount < AUTO_APPROVE_LIMIT_RS) & after_policy).astype(int)
    f["warranty_used"] = c["days_since_purchase"].astype(float) / (c["warranty_months"].astype(float) * DAYS_PER_MONTH)
    f["near_warranty_end"] = (f["warranty_used"] >= NEAR_WARRANTY_END).astype(int)
    f["photo_attached"] = _yes(c["photo_attached"])
    f["partner_inspected"] = _yes(c["partner_inspected"])
    f["inspector_note_present"] = c["inspector_note"].fillna("").astype(str).str.strip().ne("").astype(int)
    f["customer_prior_claims"] = c["customer_prior_claims"].astype(float)
    f["family"] = c["family"].fillna("unknown").astype(str)
    f["partner_type"] = c["partner_type"].fillna("unknown").astype(str)
    f["partner_age_days"] = (c["submitted_at"].dt.normalize() - c["onboarded_date"]).dt.days.clip(lower=0).astype(float)
    f["new_partner"] = (f["partner_age_days"] < NEW_PARTNER_DAYS).astype(int)
    f["serial_format"] = serial_format(c["product_serial"])
    text = c["claim_description"].fillna("").astype(str).str.lower()
    for name, pattern in KEYWORDS.items():
        f[name] = text.str.contains(pattern, regex=True).astype(int)

    # Times as numbers for the window counts below.
    t = _ns(c["submitted_at"])
    day = 24 * 3600 * 10**9
    h_t = _ns(history["submitted_at"])

    # Same serial on earlier claims (any partner): a unit claimed again and again is suspicious.
    claim_serial = normalise_serial(c["product_serial"].fillna("").astype(str)).to_numpy()
    hist_serial = normalise_serial(history["product_serial"].fillna("").astype(str)).to_numpy()
    f["serial_seen_before"] = _window_sums(claim_serial, np.full(len(t), np.iinfo(np.int64).min), t,
                                           hist_serial, h_t, np.ones(len(h_t)))[:, 0]

    # ---- 2. partner behaviour (no labels; only claims submitted strictly before this claim) -------------
    h_amount = history["claim_amount_inr"].astype(float).to_numpy()
    h_vals = np.column_stack([
        np.ones(len(h_t)),                                                      # claims
        (h_amount < AUTO_APPROVE_LIMIT_RS),                                     # small claims
        ((h_amount >= NEAR_THRESHOLD_RS[0]) & (h_amount < NEAR_THRESHOLD_RS[1])),  # near threshold
        1 - _yes(history["photo_attached"]).to_numpy(),                         # no photo
    ]).astype(float)
    p_keys, hp_keys = c["partner_id"].astype(str).to_numpy(), history["partner_id"].astype(str).to_numpy()

    n30 = _window_sums(p_keys, t - 30 * day, t, hp_keys, h_t, h_vals[:, 0])[:, 0]
    w90 = _window_sums(p_keys, t - SHARE_WINDOW_DAYS * day, t, hp_keys, h_t, h_vals)
    early_lo, early_hi = t - VOLUME_EARLIER_DAYS[1] * day, t - VOLUME_EARLIER_DAYS[0] * day
    n_early = _window_sums(p_keys, early_lo, early_hi, hp_keys, h_t, h_vals[:, 0])[:, 0]

    # Smoothing prior = the share across ALL partners in the same 90 days before this claim (the "market" mix,
    # which jumped after the May policy change). Read from history only, strictly before the claim.
    everyone = _window_sums(np.zeros(len(t)), t - SHARE_WINDOW_DAYS * day, t, np.zeros(len(h_t)), h_t, h_vals)
    prior = everyone[:, 1:] / np.maximum(everyone[:, [0]], 1)
    shares = (w90[:, 1:] + SHARE_SMOOTHING * prior) / (w90[:, [0]] + SHARE_SMOOTHING)

    f["p_claims_30d"] = n30
    f["p_claims_90d"] = w90[:, 0]
    f["p_small_share_90d"] = shares[:, 0]
    f["p_near_threshold_share_90d"] = shares[:, 1]
    f["p_no_photo_share_90d"] = shares[:, 2]
    months_early = (VOLUME_EARLIER_DAYS[1] - VOLUME_EARLIER_DAYS[0]) / 30
    f["p_volume_jump"] = (n30 + 1) / (n_early / months_early + 1)   # >1 = busier than its own usual month

    # ---- 3. partner label history (frozen label cutoff) ------------------------------------------------
    # A label counts only if its claim was submitted before label_cutoff AND before this claim's calendar day.
    # (The window sums below stop at that horizon, so the cutoff filter here is just belt and braces.)
    labelled = history["is_fraud"].notna().to_numpy() & (h_t < _ns([label_cutoff])[0])
    lab_t = h_t[labelled]
    lab_vals = np.column_stack([np.ones(labelled.sum()), history["is_fraud"].to_numpy()[labelled].astype(float)])
    horizon = np.minimum(_ns(c["submitted_at"].dt.normalize()), _ns([label_cutoff])[0])
    since_start = np.full(len(t), np.iinfo(np.int64).min)
    lab = _window_sums(p_keys, since_start, horizon, hp_keys[labelled], lab_t, lab_vals)
    recent = _window_sums(p_keys, horizon - RECENT_FRAUD_DAYS * day, horizon, hp_keys[labelled], lab_t,
                          lab_vals[:, 1])[:, 0]
    # Overall fraud rate across all partners, from the same labels (before the horizon) - the smoothing prior.
    all_lab = _window_sums(np.zeros(len(t)), since_start, horizon, np.zeros(len(lab_t)), lab_t, lab_vals)
    overall_rate = all_lab[:, 1] / np.maximum(all_lab[:, 0], 1)

    f["p_labelled_claims"] = lab[:, 0]
    f["p_past_frauds"] = lab[:, 1]
    f["p_fraud_rate_smoothed"] = (lab[:, 1] + LABEL_SMOOTHING * overall_rate) / (lab[:, 0] + LABEL_SMOOTHING)
    f["p_recent_frauds"] = recent

    f = f[FEATURE_COLUMNS]
    if f.isna().any().any():
        bad = f.columns[f.isna().any()].tolist()
        raise ValueError(f"build_features(): missing values in {bad} - check the input claims")
    return f


def build_features_by_quarter(claims: pd.DataFrame, history: pd.DataFrame, label_lag_days: int = 0) -> pd.DataFrame:
    """
    Features for many months of claims, the way the model would really be used: labels are refreshed once a
    quarter, so each calendar quarter is built with label_cutoff = the first day of that quarter.
    Apr-Jun 2026 -> cutoff 1 Apr 2026 and Jul-Sep 2026 -> 1 Jul 2026, exactly as in CLAUDE.md rule 9.
    Training rows therefore see labels that are 0-3 months stale, just like the validation and test rows.
    label_lag_days > 0 moves every cutoff earlier (a sensitivity check: "labels take N days to be decided").
    """
    quarter_start = pd.to_datetime(claims["submitted_at"]).dt.to_period("Q").dt.start_time
    lag = pd.Timedelta(days=label_lag_days)
    parts = [build_features(claims.loc[idx], history, cutoff - lag)
             for cutoff, idx in quarter_start.groupby(quarter_start).groups.items()]
    return pd.concat(parts).loc[claims.index]
