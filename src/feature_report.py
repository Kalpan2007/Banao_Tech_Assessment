"""
Step 4 report: writes reports/features.md.

For every feature built by features.build_features():
  - what it is and why it is known at submission time,
  - its fraud rate by bucket on the labelled train claims (Apr 2025 - Jun 2026), plus the share of test claims
    in each bucket (to show train -> test shift),
  - a "too good to be true" screen: single-feature ROC-AUC / PR-AUC on all train and on May-Jun 2026.
Also checks inspector_note and claim_description text for outcome words (leakage check).

Train features are built the deployment way (features.build_features_by_quarter: label cutoff = first day of each
quarter). Test features use label_cutoff = 1 Jul 2026.

Run:  python src/feature_report.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from clean import POLICY_CHANGE_DATE
from features import (BEHAVIOUR_FEATURES, CATEGORICAL_FEATURES, CLAIM_FEATURES, FEATURE_COLUMNS, LABEL_FEATURES,
                      LABEL_SMOOTHING, SHARE_SMOOTHING, build_features, build_features_by_quarter)
from masking import mask_text

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "reports" / "features.md"
TEST_CUTOFF = "2026-07-01"
SMALL_CLAIMS, SMALL_FRAUDS = 100, 5          # buckets below either are tagged "small"
TOO_GOOD_AUC, TOO_GOOD_RATE, TOO_GOOD_MIN_N = 0.80, 0.25, 30

# What each feature is, and why it is known when the claim is submitted.
INFO = {
    "claim_amount_inr": ("Claim amount (Rs)", "yes - typed on the claim form"),
    "amount_to_list_price": ("Claim amount ÷ product list price", "yes - claim form + product catalogue"),
    "near_threshold": ("Amount Rs 1,900-1,999 (just under the auto-approve limit)", "yes - from the amount"),
    "after_policy_change": ("Submitted on/after 1 May 2026 (policy regime, not a month)",
                            "yes - submission date vs a published policy date"),
    "auto_approved": ("Under Rs 2,000 AND on/after 1 May 2026 (no inspection needed)",
                      "yes - amount + date + policy §5"),
    "warranty_used": ("days_since_purchase ÷ warranty length", "yes - claim form + product warranty months"),
    "near_warranty_end": ("In the last 10% of the warranty", "yes - from warranty_used"),
    "photo_attached": ("Photo attached (Y=1)", "yes - part of the submission"),
    "partner_inspected": ("Partner inspected the unit (Y=1)", "yes - part of the submission"),
    "inspector_note_present": ("Inspector note filled in", "yes (assumed) - partner's inspector note on the claim; "
                               "text has no outcome words (checked below)"),
    "customer_prior_claims": ("Customer's earlier claims (given on the claim)", "yes - field on the claim"),
    "family": ("Product family", "yes - from the SKU"),
    "partner_type": ("ASC / franchise / freelance", "yes - partner record"),
    "partner_age_days": ("Days since partner onboarding, at claim date", "yes - partner record + claim date"),
    "new_partner": ("Partner onboarded < 365 days before the claim", "yes - from partner_age_days"),
    "serial_format": ("How the serial was typed: standard / lowercase / hyphen / leading space",
                      "yes - raw serial on the claim"),
    "serial_seen_before": ("Earlier claims (any partner) with the same cleaned serial",
                           "yes - only claims submitted strictly before this one"),
    "kw_water": ("Description mentions leak/water", "yes - claim description"),
    "kw_display": ("Description mentions display/indicator/remote", "yes - claim description"),
    "kw_heat_smell": ("Description mentions heat/burn/smell", "yes - claim description"),
    "kw_motor_noise": ("Description mentions motor/jam/noise/blade", "yes - claim description"),
    "kw_power": ("Description mentions power/charging/MCB/trip", "yes - claim description"),
    "p_claims_30d": ("Partner's claims in the previous 30 days", "yes - earlier claims only, no labels"),
    "p_claims_90d": ("Partner's claims in the previous 90 days", "yes - earlier claims only, no labels"),
    "p_small_share_90d": (f"Share of partner's last-90-day claims under Rs 2,000 (smoothed, {SHARE_SMOOTHING} "
                          "pseudo-claims at the all-partner share)", "yes - earlier claims only, no labels"),
    "p_near_threshold_share_90d": ("Share of partner's last-90-day claims at Rs 1,900-1,999 (smoothed)",
                                   "yes - earlier claims only, no labels"),
    "p_no_photo_share_90d": ("Share of partner's last-90-day claims without a photo (smoothed)",
                             "yes - earlier claims only, no labels"),
    "p_volume_jump": ("(claims last 30 days + 1) ÷ (average per 30 days over days 30-210 before + 1)",
                      "yes - earlier claims only, no labels"),
    "p_labelled_claims": ("Partner's decided claims before the label cutoff", "yes - frozen label cutoff"),
    "p_past_frauds": ("Partner's confirmed frauds before the label cutoff", "yes - frozen label cutoff"),
    "p_fraud_rate_smoothed": (f"(frauds + {LABEL_SMOOTHING} × overall rate) ÷ (decided claims + {LABEL_SMOOTHING})",
                              "yes - frozen label cutoff"),
    "p_recent_frauds": ("Partner's confirmed frauds in the 90 days before the label cutoff",
                        "yes - frozen label cutoff"),
}
assert set(INFO) == set(FEATURE_COLUMNS), set(INFO) ^ set(FEATURE_COLUMNS)

INF = np.inf
BINS = {  # (edges, labels) for numeric features; binary and categorical features use their own values
    "claim_amount_inr": ([0, 1000, 1900, 2000, 5000, 10000, INF],
                         ["< 1,000", "1,000-1,899", "1,900-1,999", "2,000-4,999", "5,000-9,999", "10,000+"]),
    "amount_to_list_price": ([0, .15, .25, .35, .5, INF], ["< 0.15", "0.15-0.25", "0.25-0.35", "0.35-0.5", "0.5+"]),
    "warranty_used": ([0, .25, .5, .75, .9, INF], ["< 0.25", "0.25-0.5", "0.5-0.75", "0.75-0.9", "0.9+"]),
    "customer_prior_claims": ([-1, 0, 1, 2, INF], ["0", "1", "2", "3+"]),
    "partner_age_days": ([-1, 180, 365, 730, INF], ["< 180", "180-364", "365-729", "730+"]),
    "serial_seen_before": ([-1, 0, 1, 2, INF], ["0", "1", "2", "3+"]),
    "p_claims_30d": ([-1, 0, 2, 4, INF], ["0", "1-2", "3-4", "5+"]),
    "p_claims_90d": ([-1, 3, 6, 9, INF], ["0-3", "4-6", "7-9", "10+"]),
    "p_small_share_90d": ([-1, .4, .55, .7, INF], ["< 0.40", "0.40-0.55", "0.55-0.70", "0.70+"]),
    "p_near_threshold_share_90d": ([-1, .01, .03, .1, INF], ["< 0.01", "0.01-0.03", "0.03-0.10", "0.10+"]),
    "p_no_photo_share_90d": ([-1, .1, .2, .3, INF], ["< 0.10", "0.10-0.20", "0.20-0.30", "0.30+"]),
    "p_volume_jump": ([-1, .75, 1.25, 2, INF], ["< 0.75", "0.75-1.25", "1.25-2", "2+"]),
    "p_labelled_claims": ([-1, 0, 9, 19, INF], ["0", "1-9", "10-19", "20+"]),
    "p_past_frauds": ([-1, 0, 1, 4, INF], ["0", "1", "2-4", "5+"]),
    "p_fraud_rate_smoothed": ([-1, .005, .01, .02, .05, INF], ["< 0.5%", "0.5-1%", "1-2%", "2-5%", "5%+"]),
    "p_recent_frauds": ([-1, 0, 1, INF], ["0", "1", "2+"]),
}
OUTCOME_WORDS = ["fraud", "fake", "reject", "denied", "decline", "suspicious", "suspect", "investigat", "chargeback",
                 "blacklist", "recover", "not genuine", "tamper", "forged", "duplicate", "bogus", "scam", "penalt"]


COUNT_FEATURES = {"customer_prior_claims", "serial_seen_before", "p_claims_30d", "p_claims_90d", "p_labelled_claims",
                  "p_past_frauds", "p_recent_frauds"}


def bucket(series: pd.Series, name: str) -> pd.Series:
    """Counts: right-closed bins on integers ("1-2" = 1 or 2). Continuous: left-closed, so "1,900-1,999" = [1900, 2000)."""
    if name in BINS:
        edges, labels = BINS[name]
        return pd.cut(series, edges, labels=labels, right=name in COUNT_FEATURES).astype(str)
    return series.astype(str) if name in CATEGORICAL_FEATURES else series.astype(int).astype(str)


def single_feature_strength(x: np.ndarray, y: np.ndarray) -> tuple[float, float, str]:
    """ROC-AUC and PR-AUC of one feature alone, in whichever direction ranks fraud higher."""
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan, np.nan, ""
    auc = roc_auc_score(y, x)
    sign = 1 if auc >= 0.5 else -1
    return max(auc, 1 - auc), average_precision_score(y, sign * x), "+" if sign > 0 else "−"


def main() -> None:
    history = pd.read_csv(CLEAN / "history_claims.csv")
    train = pd.read_csv(CLEAN / "train_clean.csv", parse_dates=["submitted_at"])
    test = pd.read_csv(CLEAN / "test_clean.csv", parse_dates=["submitted_at"])
    F = build_features_by_quarter(train, history)
    G = build_features(test, history, TEST_CUTOFF)
    y = train["is_fraud"].to_numpy(int)
    may_jun = (train["submitted_at"] >= POLICY_CHANGE_DATE).to_numpy()
    assert not G.isna().any().any() and len(G) == 2252

    L = []
    L.append("# Features (Step 4)\n")
    L.append("All features come from one function, `build_features(claims, history, label_cutoff)` in "
             "`src/features.py`, used by training, prediction and the API.\n")
    L.append(f"- **Train rows:** {len(train):,} labelled claims (Apr 2025 - Jun 2026), {y.sum()} frauds. Built the "
             "deployment way: each calendar quarter uses `label_cutoff` = the first day of that quarter, so label "
             "features are 0-3 months stale, exactly as for validation (Apr-Jun 2026, cutoff 1 Apr 2026) and test "
             f"(Jul-Sep 2026, cutoff 1 Jul 2026).")
    L.append(f"- **Test rows:** {len(G):,} claims, cutoff 1 Jul 2026. Missing values in test features: "
             f"**{int(G.isna().sum().sum())}**.")
    L.append(f"- **History** = every submitted claim ({len(history):,}: train incl. {int(history['is_fraud'].isna().sum() - len(test))} "
             "undecided, plus test). Unlabelled claims count as partner activity, never as labels.")
    L.append("- **Not used:** is_fraud, resubmission_count, first_submitted_at, source / is_legacy, claim_id, "
             "calendar month, partner_id itself, city. `tests/test_features.py` shows that changing is_fraud, "
             "resubmission_count, first_submitted_at, source / is_legacy or claim_id never changes a feature. City and "
             "calendar month are not inputs at all. partner_id is used only as the key to look up the partner's own "
             "history, never as a feature value.\n")

    # ---- 1. the feature list ----
    L.append("## 1. Every feature and why it is known at submission time\n")
    L.append("| # | Feature | Group | What it is | Known at submission? |")
    L.append("|---|---|---|---|---|")
    groups = {**{c: "1 claim" for c in CLAIM_FEATURES}, **{c: "2 partner behaviour" for c in BEHAVIOUR_FEATURES},
              **{c: "3 partner label history" for c in LABEL_FEATURES}}
    for i, c in enumerate(FEATURE_COLUMNS, 1):
        L.append(f"| {i} | `{c}` | {groups[c]} | {INFO[c][0]} | {INFO[c][1]} |")
    L.append("")

    # ---- 2. too-good-to-be-true screen ----
    L.append("## 2. How strong is each feature on its own? (\"too good to be true\" screen)\n")
    L.append(f"Single-feature ROC-AUC (0.5 = useless, 1 = perfect) and PR-AUC (fraud base rate = "
             f"{y.mean():.3f} all train, {y[may_jun].mean():.3f} May-Jun). Direction: + means higher value = more fraud. "
             f"Flag ⚠ = ROC-AUC ≥ {TOO_GOOD_AUC} in either window, or a bucket with ≥ {TOO_GOOD_RATE:.0%} fraud "
             f"and ≥ {TOO_GOOD_MIN_N} claims. May-Jun has only {y[may_jun].sum()} frauds, so its numbers are noisy.\n")
    L.append("| Feature | ROC-AUC all train | PR-AUC all train | ROC-AUC May-Jun | PR-AUC May-Jun | Dir | Flag |")
    L.append("|---|---|---|---|---|---|---|")
    flagged = []
    bucket_tables = {}
    for c in FEATURE_COLUMNS:
        b_train, b_test = bucket(F[c], c), bucket(G[c], c)
        tab = (pd.DataFrame({"b": b_train, "y": y}).groupby("b")["y"].agg(claims="size", frauds="sum"))
        tab["rate"] = tab["frauds"] / tab["claims"]
        tab["test_share"] = b_test.value_counts(normalize=True).reindex(tab.index).fillna(0)
        extra = sorted(set(b_test) - set(tab.index))
        order = BINS[c][1] if c in BINS else sorted(tab.index.union(extra))
        tab = tab.reindex([o for o in order if o in tab.index or o in extra])
        tab.loc[extra, "test_share"] = b_test.value_counts(normalize=True).reindex(extra)
        bucket_tables[c] = tab
        hot = tab[(tab["rate"] >= TOO_GOOD_RATE) & (tab["claims"] >= TOO_GOOD_MIN_N)]
        if c in CATEGORICAL_FEATURES:
            L.append(f"| `{c}` | (categorical - see buckets) | | | | | {'⚠' if len(hot) else ''} |")
            if len(hot):
                flagged.append(c)
            continue
        a1, p1, d1 = single_feature_strength(F[c].to_numpy(float), y)
        a2, p2, _ = single_feature_strength(F[c].to_numpy(float)[may_jun], y[may_jun])
        flag = (a1 >= TOO_GOOD_AUC) or (a2 >= TOO_GOOD_AUC) or len(hot) > 0
        if flag:
            flagged.append(c)
        L.append(f"| `{c}` | {a1:.3f} | {p1:.3f} | {a2:.3f} | {p2:.3f} | {d1} | {'⚠' if flag else ''} |")
    L.append("")

    # ---- 3. flagged features, explained ----
    L.append("### Flagged features - are they too good to be true?\n")
    L.append(f"Flagged: {', '.join(f'`{c}`' for c in flagged) if flagged else 'none'}.\n")
    t = bucket_tables
    nb, pf, rf, c90 = t["new_partner"], t["p_past_frauds"], t["p_recent_frauds"], t["p_claims_90d"]
    mj = pd.DataFrame({"new": F["new_partner"][may_jun], "y": y[may_jun]}).groupby("new")["y"].agg(["size", "sum"])
    mj90 = pd.DataFrame({"b": bucket(F["p_claims_90d"][may_jun], "p_claims_90d"), "y": y[may_jun]}).groupby("b")["y"].agg(["size", "sum"])
    post_fraud_partners = train.loc[may_jun & (y == 1), "partner_id"].nunique()
    post_new_fraud_partners = train.loc[may_jun & (y == 1) & (F["new_partner"] == 1).to_numpy(), "partner_id"].nunique()
    post_new_partners = train.loc[may_jun & (F["new_partner"] == 1).to_numpy(), "partner_id"].nunique()
    L.append(f"- **`new_partner` / `partner_age_days`** - strong only after May: new partners {mj.loc[1, 'sum']}/"
             f"{mj.loc[1, 'size']} fraud vs old {mj.loc[0, 'sum']}/{mj.loc[0, 'size']} in May-Jun, but over all train "
             f"new partners are {nb.loc['1', 'frauds']}/{nb.loc['1', 'claims']} ({nb.loc['1', 'rate']:.1%}) vs old "
             f"{nb.loc['0', 'frauds']}/{nb.loc['0', 'claims']} ({nb.loc['0', 'rate']:.1%}). Not leakage (onboarding "
             f"date is known), but all May-Jun fraud comes from only {post_fraud_partners} partners, and the new-partner "
             f"fraud from {post_new_fraud_partners} of the {post_new_partners} new partners active then - most new "
             "partners are fine (Step 2). Risk: the model learns \"new = fraud\". Keep it, but only next to the "
             "policy-period features, and check the reasons it gives.")
    L.append(f"- **`p_claims_90d`** - busy partners: in May-Jun, partners with 10+ claims in the previous 90 days "
             f"had {int(mj90.loc['10+', 'sum']) if '10+' in mj90.index else 0}/{int(mj90.loc['10+', 'size']) if '10+' in mj90.index else 0} "
             "fraud. Uses no labels and only earlier claims, so it is not leakage; it is Meenal's \"the same few "
             "outlets repeat\". Fragile because it rests on a handful of outlets.")
    # Did the earlier fraud outlets stop? Partners with 3+ frauds before 1 Apr 2026 vs their May-Jun claims.
    pre = train["submitted_at"] < pd.Timestamp("2026-04-01")
    pre_frauds = train[pre].groupby("partner_id")["is_fraud"].sum()
    old_bad = set(pre_frauds[pre_frauds >= 3].index)
    old_bad_mj = train[may_jun & train["partner_id"].isin(old_bad).to_numpy()]
    mj_fraud_no_history = int(((F["p_past_frauds"] == 0).to_numpy() & may_jun & (y == 1)).sum())
    L.append(f"- **`p_past_frauds` / `p_recent_frauds` / `p_fraud_rate_smoothed`** - partners with 5+ past frauds: "
             f"{pf.loc['5+', 'frauds']}/{pf.loc['5+', 'claims']} ({pf.loc['5+', 'rate']:.0%}) fraud; 2+ recent frauds: "
             f"{rf.loc['2+', 'frauds']}/{rf.loc['2+', 'claims']} ({rf.loc['2+', 'rate']:.0%}). These use labels, so "
             "they are the main leakage risk. There is no look-ahead on submission date: labels stop at the frozen "
             "cutoff and before the claim's own day (unit-tested). **Caveat:** the data has no decision date for a "
             "label, so a claim submitted just before the cutoff may not really have been decided by then; validation "
             "may therefore be slightly optimistic for these features. They are much weaker in May-Jun (see table): "
             f"the {len(old_bad)} outlets with 3+ frauds before April had {int(old_bad_mj['is_fraud'].sum())} frauds in "
             f"{len(old_bad_mj)} May-Jun claims (small sample), and {mj_fraud_no_history} of the {int(y[may_jun].sum())} "
             "May-Jun frauds came from partners with no earlier confirmed fraud. Label history looks backward; "
             "behaviour features react sooner.")
    no_insp_note = int(((F["partner_inspected"] == 0) & (F["inspector_note_present"] == 1)).sum())
    insp_blank = int(((F["partner_inspected"] == 1) & (F["inspector_note_present"] == 0)).sum())
    L.append("- **Not flagged but worth knowing:** `inspector_note_present` overlaps with `partner_inspected`: "
             f"uninspected claims with a note = {no_insp_note}; inspected claims with a blank note = {insp_blank:,} "
             "(train). So it adds a little beyond `partner_inspected`, no more; "
             "`after_policy_change` is a regime flag, the same for every test claim (all are after 1 May 2026), so it "
             "only helps the model learn the old regime separately.")
    cp = t["customer_prior_claims"]
    L.append(f"- **`customer_prior_claims`** - 3+ earlier claims: {cp.loc['3+', 'frauds']}/{cp.loc['3+', 'claims']} "
             f"({cp.loc['3+', 'rate']:.0%}) fraud (small sample). We take this field as given on the claim. If Kestrel's "
             "system back-fills it later, it could count claims made AFTER this one - worth confirming with Tanmay "
             "(Data/IT) before relying on it.\n")

    # ---- 4. text leakage check ----
    L.append("## 3. Text fields: outcome-word check\n")
    notes = history["inspector_note"].dropna().astype(str).str.lower()
    desc = history["claim_description"].dropna().astype(str).str.lower()
    hits_n = {w: int(notes.str.contains(w, regex=False).sum()) for w in OUTCOME_WORDS}
    hits_d = {w: int(desc.str.contains(w, regex=False).sum()) for w in OUTCOME_WORDS}
    L.append(f"Searched {len(notes):,} inspector notes and {len(desc):,} descriptions (train + test) for: "
             f"{', '.join(OUTCOME_WORDS)}.")
    L.append(f"- Hits in inspector notes: **{sum(hits_n.values())}**. Hits in descriptions: **{sum(hits_d.values())}**.")
    L.append("- The notes are 7 fixed phrases. We assume (the pack does not say) they are written by the partner's "
             "inspector at submission; every uninspected claim has a blank note, which fits that. Words like "
             "\"confirmed\" and \"approved\" (\"Photos match fault, approved\") describe the inspector's view of the "
             "FAULT, not Kestrel's fraud decision. That phrase's fraud rate is below the overall rate.")
    L.append("- Fraud rate by note (train): no phrase stands out, and the blank note has the highest rate, so the "
             "text does not leak the outcome:\n")
    L.append("| Inspector note | Claims | Frauds | Fraud rate |")
    L.append("|---|---|---|---|")
    nt = train.assign(n=train["inspector_note"].fillna("(blank)")).groupby("n")["is_fraud"].agg(["size", "sum"])
    for note, r in nt.sort_values("size", ascending=False).iterrows():
        L.append(f"| {note} | {r['size']:,} | {r['sum']} | {r['sum'] / r['size']:.2%} |")
    L.append("\nOnly `inspector_note_present` (filled in or not) is used as a feature, not the phrase itself.\n")

    # ---- 5. buckets ----
    L.append("## 4. Fraud rate by bucket (train) and share of test claims\n")
    L.append(f"\"small\" = fewer than {SMALL_CLAIMS} claims or fewer than {SMALL_FRAUDS} frauds in the bucket - "
             "treat the rate as a rough hint. \"Test share\" shows how test (Jul-Sep 2026) differs from train.\n")
    for c in FEATURE_COLUMNS:
        tab = bucket_tables[c]
        L.append(f"**`{c}`** - {INFO[c][0]}\n")
        L.append("| Bucket | Train claims | Frauds | Fraud rate | Test share | Note |")
        L.append("|---|---|---|---|---|---|")
        for b, r in tab.iterrows():
            if pd.isna(r["claims"]):
                L.append(f"| {b} | 0 | 0 | - | {r['test_share']:.1%} | only in test |")
                continue
            small = "small" if (r["claims"] < SMALL_CLAIMS or r["frauds"] < SMALL_FRAUDS) else ""
            L.append(f"| {b} | {int(r['claims']):,} | {int(r['frauds'])} | {r['rate']:.2%} | {r['test_share']:.1%} | {small} |")
        L.append("")

    # ---- 6. drift ----
    L.append("## 5. Train vs test drift to watch\n")
    L.append("| Feature | Train mean | Test mean |")
    L.append("|---|---|---|")
    for c in ["auto_approved", "partner_inspected", "near_threshold", "p_small_share_90d", "serial_seen_before",
              "p_labelled_claims", "p_past_frauds"]:
        L.append(f"| `{c}` | {F[c].mean():.3f} | {G[c].mean():.3f} |")
    L.append("\n- `auto_approved`, `partner_inspected`, `near_threshold`: test is entirely after the May change, "
             "so it looks like May-Jun, not like most of train. This is why validation focuses on May-Jun.")
    L.append("- `serial_seen_before` and `p_labelled_claims` grow with time simply because history gets longer. "
             "A model could read them as a clock. Step 5 should check they do not dominate.\n")

    OUT.write_text(mask_text("\n".join(L)) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} ({len(flagged)} flagged: {', '.join(flagged)})")


if __name__ == "__main__":
    main()
