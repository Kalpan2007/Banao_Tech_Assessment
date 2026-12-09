"""
Unit tests for src/metrics.py on a tiny hand-made example where every answer is worked out by hand.

Example (k = 2 checks per month instead of 40, so it is small enough to do on paper):

  Jan 2026                                    Feb 2026
  id  score  fraud  amount                   id  score  fraud  amount
  J1  0.90   yes    1,000   <- checked       F1  0.70   no       700   <- checked (2nd)
  J2  0.80   no       500   <- checked       F2  0.60   yes    2,000
  J3  0.10   yes    3,000                    F3  0.95   no       900   <- checked (1st)
  J4  0.05   no       400

  Top 2 PER MONTH: Jan -> J1, J2 ; Feb -> F3, F1.
  (Here the overall top 4 happens to be the same claims, so test_top_k_is_per_month uses a second
   example where "top 2 per month" and "top 4 overall" pick different claims.)

  checks = 4, fraud caught = 1 (J1, Rs 1,000), genuine held = 3 (J2, F3, F1)
  net Rs = 1,000 - 380 x 3 - 260 x 4 = 1,000 - 1,140 - 1,040 = -1,180
  precision@2 = 1/4, recall = 1/3, recall in Rs = 1,000 / 6,000
  accuracy = (1 fraud caught + 1 genuine not held [J4]) / 7 = 2/7
  ROC-AUC: fraud scores {0.90, 0.10, 0.60} vs genuine {0.80, 0.05, 0.70, 0.95}
           pairs where fraud > genuine: 0.90 beats 3, 0.10 beats 1, 0.60 beats 1 -> 5 of 12 = 0.41667
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metrics import evaluate, pick_top_k  # noqa: E402


def make(rows):
    return pd.DataFrame(rows, columns=["claim_id", "submitted_at", "score", "is_fraud", "claim_amount_inr"]).assign(
        submitted_at=lambda d: pd.to_datetime(d["submitted_at"]))


@pytest.fixture
def example():
    return make([
        ("J1", "2026-01-05", 0.90, 1, 1000), ("J2", "2026-01-06", 0.80, 0, 500),
        ("J3", "2026-01-07", 0.10, 1, 3000), ("J4", "2026-01-08", 0.05, 0, 400),
        ("F1", "2026-02-02", 0.70, 0, 700), ("F2", "2026-02-03", 0.60, 1, 2000),
        ("F3", "2026-02-04", 0.95, 0, 900),
    ])


def test_hand_worked_example(example):
    s, monthly = evaluate(example, k=2, n_boot=0)
    assert s["checks"] == 4
    assert s["fraud_caught"] == 1 and s["fraud_rs_caught"] == 1000
    assert s["genuine_held"] == 3
    assert s["net_rs"] == 1000 - 380 * 3 - 260 * 4 == -1180
    assert s["precision_at_k"] == pytest.approx(1 / 4)
    assert s["recall"] == pytest.approx(1 / 3)
    assert s["recall_rs"] == pytest.approx(1000 / 6000)
    assert s["accuracy_pct"] == pytest.approx(100 * 2 / 7)
    assert s["all_genuine_accuracy_pct"] == pytest.approx(100 * 4 / 7)
    assert s["roc_auc"] == pytest.approx(5 / 12)
    # Per-month rows add up to the total.
    assert list(monthly["checks"]) == [2, 2]
    assert list(monthly["net_rs"]) == [1000 - 380 - 520, -760 - 520]
    assert monthly["net_rs"].sum() == s["net_rs"]


def test_top_k_is_per_month():
    # Jan has 3 high scores, Feb has 3 low scores. Overall top 2 would both be in Jan;
    # per-month top 2 must pick 2 in Jan AND 2 in Feb.
    df = make([
        ("J1", "2026-01-01", 0.9, 0, 100), ("J2", "2026-01-02", 0.8, 0, 100), ("J3", "2026-01-03", 0.7, 1, 100),
        ("F1", "2026-02-01", 0.3, 1, 100), ("F2", "2026-02-02", 0.2, 0, 100), ("F3", "2026-02-03", 0.1, 0, 100),
    ])
    checked = df.loc[pick_top_k(df, k=2), "claim_id"].tolist()
    assert sorted(checked) == ["F1", "F2", "J1", "J2"]


def test_ties_go_to_earliest_and_zero_score_is_never_checked():
    df = make([
        ("A", "2026-03-05", 1.0, 0, 100), ("B", "2026-03-01", 1.0, 1, 500),
        ("C", "2026-03-03", 1.0, 0, 100), ("D", "2026-03-02", 0.0, 1, 900),
    ])
    checked = df.loc[pick_top_k(df, k=2), "claim_id"].tolist()
    assert sorted(checked) == ["B", "C"]          # three tied at 1.0 -> the two earliest (B 1 Mar, C 3 Mar)
    only_flag_one = df.assign(score=[0, 0, 0, 1])
    s, _ = evaluate(only_flag_one, k=40, n_boot=0)
    assert s["checks"] == 1                        # unflagged claims are not checked even with spare capacity


def test_all_genuine_is_zero(example):
    s, _ = evaluate(example.assign(score=0.0), k=2, n_boot=200)
    assert s["checks"] == 0 and s["net_rs"] == 0
    assert s["net_rs_ci_low"] == 0 and s["net_rs_ci_high"] == 0
    assert np.isclose(s["accuracy_pct"], s["all_genuine_accuracy_pct"])


def test_bootstrap_is_reproducible_and_brackets_a_plausible_range(example):
    a, _ = evaluate(example, k=2, n_boot=300, seed=7)
    b, _ = evaluate(example, k=2, n_boot=300, seed=7)
    assert a["net_rs_ci_low"] == b["net_rs_ci_low"] and a["net_rs_ci_high"] == b["net_rs_ci_high"]
    assert a["net_rs_ci_low"] <= a["net_rs_ci_high"]
    # Worst case: 4 genuine checked = -4 x 640; best case: 4 frauds of Rs 3,000 caught - 4 x 260.
    assert a["net_rs_ci_low"] >= -4 * 640 and a["net_rs_ci_high"] <= 4 * 3000 - 4 * 260


def test_missing_column_is_a_clear_error(example):
    with pytest.raises(ValueError, match="missing columns"):
        evaluate(example.drop(columns="claim_amount_inr"), k=2)


def test_pick_top_k_works_with_duplicate_index():
    # Verifier finding: with index [0, 0, 1, 1] the old version flagged the wrong rows.
    df = make([
        ("A", "2026-03-01", 0.0, 0, 100), ("B", "2026-03-02", 1.0, 1, 100),
        ("C", "2026-03-03", 0.0, 0, 100), ("D", "2026-03-04", 0.0, 0, 100),
    ])
    df.index = [0, 0, 1, 1]
    assert pick_top_k(df, k=40).tolist() == [False, True, False, False]


def test_zero_check_cost_and_fraud_rs_per_check(example):
    # Same 4 checks; with Rs 0 per check only goodwill is charged: 1,000 - 380 x 3 = -140.
    s, monthly = evaluate(example, k=2, n_boot=0, check_cost=0)
    assert s["checks"] == 4 and s["net_rs"] == 1000 - 380 * 3 == -140
    assert list(monthly["net_rs"]) == [1000 - 380, -760]
    assert s["fraud_rs_caught_per_check"] == pytest.approx(1000 / 4)   # Farhan's metric
