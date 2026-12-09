"""
Step 1 - Clean the raw Kestrel warranty data.

What this script does (in order):
  1. Load raw train / test claims (and the partners + products lookup tables).
  2. Tidy basic types (dates, numbers, Y/N flags) and normalise the messy serial number.
  3. Handle re-submitted claims: the same claim_id can appear twice. Keep the LATEST copy
     and record how many times it was re-submitted.
  4. Drop train rows with a blank is_fraud (case still under investigation - no label yet).
  5. Flag legacy_zoho rows (their 0 labels may hide undecided cases, see email from Tanmay).
  6. Join partner and product details onto every claim (must not lose or add any rows).
  7. Save to data/clean/ and print row counts + fraud rates so we can sanity-check.
     Also saves history_claims.csv: every submitted claim (train incl. undecided, plus test, is_fraud blank
     where unknown). Step 4 uses it for partner activity counts; blank labels are never used as labels.

Run:  python src/clean.py
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CLEAN_DIR = DATA_DIR / "clean"

# Policy §5: from 1 May 2026, claims under Rs 2,000 are auto-approved without inspection.
POLICY_CHANGE_DATE = pd.Timestamp("2026-05-01")


# MD5 of the original client files. If any raw file changes (edited, re-exported, damaged), we stop
# instead of silently producing different numbers. See DECISIONS.md "Data incident" for why this exists.
RAW_MD5 = {
    "train.csv": "327013331ee41051d5adb5e18b289397",
    "test_unlabelled.csv": "8f98160cdaa20da5d8d3e7d62f7538fb",
    "partners.csv": "a5d081828ff1910577cfabcff38a1678",
    "products.csv": "bfe6bad48c72fbaf66d0bba344f5f720",
}


def md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def find_data_file(name: str, data_dir: Path = DATA_DIR) -> Path:
    """Return data/<name> after checking its MD5 against the original pack. Fails loudly on any change."""
    path = Path(data_dir) / name
    if not path.exists():
        raise FileNotFoundError(f"Missing raw file {path}. Restore it from data/raw_backup/.")
    if name in RAW_MD5 and md5_of(path) != RAW_MD5[name]:
        raise RuntimeError(f"{path} does not match the original pack (MD5 changed). "
                           f"Do not continue - restore it from data/raw_backup/.")
    return path


def log(step: str, before: int, after: int) -> None:
    """Print a one-line row-count report for a cleaning step."""
    print(f"  {step:<45} {before:>6} -> {after:>6}  (change {after - before:+d})")


# ---------------------------------------------------------------------------
# Cleaning steps - each one is a small function that takes and returns a DataFrame
# ---------------------------------------------------------------------------
def load_raw(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the four CSVs. Everything is read as text first; we convert types ourselves."""
    def read(name):
        return pd.read_csv(find_data_file(name, data_dir), dtype=str, keep_default_na=False)
    return read("train.csv"), read("test_unlabelled.csv"), read("partners.csv"), read("products.csv")


def build_history(train_deduped: pd.DataFrame, test_joined: pd.DataFrame, partners: pd.DataFrame,
                  products: pd.DataFrame) -> pd.DataFrame:
    """
    Claim history for Step 4 features: EVERY submitted claim we know about (train incl. undecided + test).
    train_deduped = raw train after tidy_types + dedupe_resubmissions (undecided rows still in, is_fraud text).
    Undecided and test claims get is_fraud = NaN: they count as partner activity, never as labels.
    Used by main() below and by the API (app/main.py), so both build history the same way.
    """
    train_all = train_deduped.copy()
    train_all["is_fraud"] = pd.to_numeric(train_all["is_fraud"].str.strip().replace("", None), errors="coerce")
    train_all = join_lookups(add_legacy_flag(train_all), partners, products)
    return pd.concat([train_all, test_joined.assign(is_fraud=np.nan)], ignore_index=True).sort_values("submitted_at")


def history_from_raw(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(history, partners) built straight from the raw pack in data_dir - no data/clean needed."""
    train, test, partners, products = load_raw(data_dir)
    train = dedupe_resubmissions(tidy_types(train))
    test = join_lookups(add_legacy_flag(dedupe_resubmissions(tidy_types(test))), partners, products)
    return build_history(train, test, partners, products), partners


def normalise_serial(serial: pd.Series) -> pd.Series:
    """
    Partners type serials by hand, so we see 'KH123456789', 'kh123456789',
    ' KH123456789' and 'KH-123456789'. Make them all 'KH123456789'.
    """
    return serial.str.strip().str.upper().str.replace("-", "", regex=False).str.replace(" ", "", regex=False)


def tidy_types(df: pd.DataFrame) -> pd.DataFrame:
    """Convert columns to proper types. Does not add or remove rows."""
    df = df.copy()
    df["submitted_at"] = pd.to_datetime(df["submitted_at"], format="%Y-%m-%d %H:%M")  # IST (policy §9)
    df["days_since_purchase"] = df["days_since_purchase"].astype(int)
    df["claim_amount_inr"] = df["claim_amount_inr"].astype(float)
    df["customer_prior_claims"] = df["customer_prior_claims"].astype(int)
    for col in ["photo_attached", "partner_inspected"]:
        df[col] = df[col].str.strip().str.upper()
    df["source"] = df["source"].str.strip()
    df["inspector_note"] = df["inspector_note"].str.strip()
    df["claim_description"] = df["claim_description"].str.strip()
    # Keep the raw serial for traceability, add a cleaned version for matching.
    df["serial_clean"] = normalise_serial(df["product_serial"])
    return df


def dedupe_resubmissions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Partners re-submit bounced claims, so a claim_id can appear more than once.
    In this data the copies differ only in submitted_at (re-sent 0-5 days later) and the label is the same.

    We keep the LATEST copy (the one Kestrel actually decides on) and add:
      - resubmission_count: how many extra times it was sent (0 = sent once)
      - first_submitted_at: when it was first sent (kept for reference / leakage checks later)
    """
    df = df.sort_values(["claim_id", "submitted_at"])
    grouped = df.groupby("claim_id")["submitted_at"]
    df = df.assign(
        resubmission_count=grouped.transform("count") - 1,
        first_submitted_at=grouped.transform("min"),
    )
    df = df.drop_duplicates(subset="claim_id", keep="last")
    return df.sort_values("submitted_at").reset_index(drop=True)


def drop_undecided(df: pd.DataFrame) -> pd.DataFrame:
    """Blank is_fraud = case still under investigation, so we cannot learn from it. Drop it."""
    df = df[df["is_fraud"].str.strip() != ""].copy()
    df["is_fraud"] = df["is_fraud"].astype(int)
    return df


def add_legacy_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Legacy Zoho could not store blanks, so undecided cases there became 0.
    We cannot tell those apart, so we keep the rows but flag them (is_legacy = 1)
    so later steps can check whether legacy rows behave differently.
    """
    df = df.copy()
    df["is_legacy"] = (df["source"] == "legacy_zoho").astype(int)
    return df


def join_lookups(df: pd.DataFrame, partners: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """
    Add partner details (city, onboarded_date, partner_type) and product details
    (family, list_price_inr, warranty_months). A left join with validate='many_to_one'
    guarantees we never duplicate claims; the asserts guarantee every claim found a match.
    """
    partners = partners.copy()
    partners["onboarded_date"] = pd.to_datetime(partners["onboarded_date"], format="%Y-%m-%d")
    products = products.copy()
    products["list_price_inr"] = products["list_price_inr"].astype(float)
    products["warranty_months"] = products["warranty_months"].astype(int)

    out = df.merge(partners, on="partner_id", how="left", validate="many_to_one")
    out = out.merge(products, on="sku", how="left", validate="many_to_one")

    assert len(out) == len(df), "Join changed the number of rows"
    assert out["partner_type"].notna().all(), "Some claims have an unknown partner_id"
    assert out["family"].notna().all(), "Some claims have an unknown sku"
    return out


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def fraud_rate_report(train: pd.DataFrame) -> None:
    """Print the fraud rate overall, by source system, and before/after the 1 May 2026 policy change."""

    def rate(part: pd.DataFrame) -> str:
        return f"{part['is_fraud'].mean() * 100:5.2f}%  ({part['is_fraud'].sum()} fraud / {len(part)} claims)"

    print("\nFraud rate (clean train)")
    print(f"  overall                  {rate(train)}")
    for source, part in train.groupby("source"):
        print(f"  source = {source:<15} {rate(part)}")
    before = train[train["submitted_at"] < POLICY_CHANGE_DATE]
    after = train[train["submitted_at"] >= POLICY_CHANGE_DATE]
    print(f"  before 1 May 2026        {rate(before)}")
    print(f"  from 1 May 2026          {rate(after)}")
    print(f"\n  'Everything is genuine' accuracy baseline = {(1 - train['is_fraud'].mean()) * 100:.2f}%")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    train, test, partners, products = load_raw()
    print(f"Loaded raw: train {len(train)} rows, test {len(test)} rows, "
          f"partners {len(partners)}, products {len(products)}")

    print("\nTRAIN")
    n = len(train); train = tidy_types(train); log("tidy types + normalise serial", n, len(train))
    n = len(train); train = dedupe_resubmissions(train); log("dedupe re-submitted claim_ids (keep latest)", n, len(train))
    train_all = train.copy()  # keeps undecided claims too - used only as claim history (Step 4), never as labels
    n = len(train); train = drop_undecided(train); log("drop blank is_fraud (undecided)", n, len(train))
    n = len(train); train = add_legacy_flag(train); log("add is_legacy flag", n, len(train))
    n = len(train); train = join_lookups(train, partners, products); log("join partners + products", n, len(train))

    print("\nTEST (no labels, so no rows are dropped)")
    n = len(test); test = tidy_types(test); log("tidy types + normalise serial", n, len(test))
    n = len(test); test = dedupe_resubmissions(test); log("dedupe re-submitted claim_ids (keep latest)", n, len(test))
    n = len(test); test = add_legacy_flag(test); log("add is_legacy flag", n, len(test))
    n = len(test); test = join_lookups(test, partners, products); log("join partners + products", n, len(test))

    history = build_history(train_all, test, partners, products)
    print(f"\n  claim history (train incl. undecided + test): {len(history)} rows, "
          f"{int(history['is_fraud'].notna().sum())} with a label")

    # Final safety checks (the script stops loudly if any of these break).
    assert train["claim_id"].is_unique and test["claim_id"].is_unique, "Duplicate claim_id after cleaning"
    assert train["is_fraud"].isin([0, 1]).all(), "Unexpected label values"
    assert len(test) == 2252, f"Test should have 2,252 rows, has {len(test)}"
    assert history["claim_id"].is_unique, "A claim_id appears in both train and test"

    print(f"\n  re-submitted claims kept (resubmission_count > 0): "
          f"train {int((train['resubmission_count'] > 0).sum())}, test {int((test['resubmission_count'] > 0).sum())}")
    print(f"  legacy_zoho rows in clean train: {int(train['is_legacy'].sum())}")

    fraud_rate_report(train)

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(CLEAN_DIR / "train_clean.csv", index=False)
    test.to_csv(CLEAN_DIR / "test_clean.csv", index=False)
    history.to_csv(CLEAN_DIR / "history_claims.csv", index=False)
    print(f"\nSaved {CLEAN_DIR / 'train_clean.csv'} and {CLEAN_DIR / 'test_clean.csv'}")


if __name__ == "__main__":
    main()
