"""
Step 6: score the 2,252 test claims (Jul-Sep 2026) and write predictions.csv in the repo root.

  score = calibrated fraud probability (0-1) from models/model.pkl (CLAUDE.md rule 8).
  The check / no-check decision is separate (p x amount - (1-p) x 380 - 260 > 0) and is not part of the file.

Leakage rules (CLAUDE.md rules 2 and 9):
  - Behaviour features use every claim submitted strictly before each test claim, including earlier test claims
    (that is what Kestrel would know on the day). build_features() reads them from history only.
  - Label features use only labels of claims submitted before 1 Jul 2026 (the model's label_cutoff_for_scoring).
    As a second lock, every history label on/after the cutoff is blanked before features are built.

Run: python src/predict.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from clean import find_data_file
from features import build_features
from train import expected_rs, predict_proba

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
MODEL_PATH = ROOT / "models" / "model.pkl"
OUT = ROOT / "predictions.csv"
EXPECTED_ROWS = 2252


def score_test(bundle: dict) -> pd.DataFrame:
    """Return test claims with their calibrated probability (index aligned with test_clean.csv)."""
    cutoff = pd.Timestamp(bundle["label_cutoff_for_scoring"])
    test = pd.read_csv(CLEAN / "test_clean.csv")
    history = pd.read_csv(CLEAN / "history_claims.csv")
    late = pd.to_datetime(history["submitted_at"]) >= cutoff
    history.loc[late, "is_fraud"] = np.nan                       # no label on/after 1 Jul 2026 can be used
    X = build_features(test, history, cutoff)
    return test.assign(score=predict_proba(bundle, X))


def check(pred: pd.DataFrame, sample: pd.DataFrame, raw_ids: pd.Series) -> None:
    """Format checks; stops loudly if anything is wrong."""
    assert list(pred.columns) == list(sample.columns) == ["claim_id", "score"], pred.columns
    assert len(pred) == len(sample) == EXPECTED_ROWS, len(pred)
    assert pred["claim_id"].is_unique, "duplicate claim_id"
    assert set(pred["claim_id"]) == set(raw_ids) == set(sample["claim_id"]), "claim_ids differ from test_unlabelled"
    assert pred["score"].notna().all(), "missing scores"
    assert pred["score"].between(0, 1).all(), "score outside 0-1"


def main() -> None:
    bundle = joblib.load(MODEL_PATH)
    scored = score_test(bundle)
    sample = pd.read_csv(find_data_file("sample_submission.csv"))
    raw_ids = pd.read_csv(find_data_file("test_unlabelled.csv"), usecols=["claim_id"])["claim_id"]
    pred = sample[["claim_id"]].merge(scored[["claim_id", "score"]], on="claim_id", how="left", validate="one_to_one")
    check(pred, sample, raw_ids)
    pred.to_csv(OUT, index=False, float_format="%.6f")

    ev = expected_rs(scored["score"].to_numpy(), scored["claim_amount_inr"])
    month = pd.to_datetime(scored["submitted_at"]).dt.to_period("M")
    print(f"Model {bundle['version']} (label cutoff {bundle['label_cutoff_for_scoring']}) -> wrote {OUT}")
    print(f"  rows {len(pred):,}, mean score {pred['score'].mean():.4f}, expected frauds (sum of p) "
          f"{pred['score'].sum():.1f}, max {pred['score'].max():.3f}")
    print("  claims passing the check rule per month:", (pd.Series(ev > 0).groupby(month.to_numpy()).sum()).to_dict())


if __name__ == "__main__":
    main()
