"""Format checks for predictions.csv (committed in the repo root, so these run on a clean machine too)."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_predictions_file_format():
    pred = pd.read_csv(ROOT / "predictions.csv")
    assert list(pred.columns) == ["claim_id", "score"]
    assert len(pred) == 2252
    assert pred["claim_id"].is_unique
    assert pred["score"].notna().all()
    assert pred["score"].between(0, 1).all()
