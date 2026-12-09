"""
Leakage tests for rule (e): a claim may only use fraud labels from an EARLIER calendar date,
within the previous 60 days (and, with a lag, only labels already known by then).
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baselines import recent_partner_fraud  # noqa: E402


def claims(rows):
    return pd.DataFrame(rows, columns=["partner_id", "submitted_at", "is_fraud"]).assign(
        submitted_at=lambda d: pd.to_datetime(d["submitted_at"]))


def test_only_earlier_dates_within_window_count():
    history = claims([
        ("P1", "2026-03-01 10:00", 1),   # 61 days before 1 May -> outside the 60-day window
        ("P1", "2026-03-02 09:00", 1),   # exactly 60 days before 1 May -> inside
        ("P1", "2026-04-30 23:59", 1),   # day before -> inside
        ("P1", "2026-05-01 00:01", 1),   # SAME day as the claim (even earlier that day) -> must NOT count
        ("P1", "2026-05-02 08:00", 1),   # later -> must NOT count
        ("P1", "2026-04-15 12:00", 0),   # genuine -> never counts
        ("P2", "2026-04-20 12:00", 1),   # other partner -> never counts for P1
    ])
    target = claims([("P1", "2026-05-01 18:00", 0), ("P2", "2026-05-01 18:00", 0), ("P3", "2026-05-01 18:00", 0)])
    assert recent_partner_fraud(target, history).tolist() == [2, 1, 0]


def test_claim_never_sees_its_own_label():
    # A fraud claim scored against a history that contains itself must not count itself.
    history = claims([("P1", "2026-06-10 11:00", 1)])
    assert recent_partner_fraud(history, history).tolist() == [0]


def test_investigation_lag_delays_when_a_label_is_known():
    history = claims([("P1", "2026-04-20 12:00", 1)])          # fraud submitted 20 Apr
    target = claims([("P1", "2026-05-10 12:00", 0), ("P1", "2026-05-25 12:00", 0)])
    assert recent_partner_fraud(target, history, lag_days=0).tolist() == [1, 1]
    # With a 30-day lag the label is known on 20 May: not yet on 10 May, known by 25 May.
    assert recent_partner_fraud(target, history, lag_days=30).tolist() == [0, 1]
