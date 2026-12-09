"""
One shared way to score any ranking of claims, used by baselines, model training, evaluation and reports.

The business question (Farhan, policy §4/§5): the investigation desk can check 40 claims a month.
If we pick the 40 claims each month that a score ranks highest, how many rupees do we save?

For each calendar month:
  1. Rank that month's claims by score (highest first).
     Ties: earliest submitted first (the desk works through flagged claims in arrival order), then claim_id.
  2. Check the top 40. A claim with score <= 0 is "not flagged" and is never checked, so a rule that flags
     only 12 claims in a month uses only 12 checks (and "all genuine" checks nothing).
  3. Money, per policy §4:
        fraud caught    -> we save the full claim amount
        genuine checked -> we pay Rs 380 goodwill (customer was held)
        every check     -> costs Rs 260 (service contact)
        net Rs = fraud Rs caught - 380 x genuine held - 260 x checks
     Doing nothing (pay every claim) is net Rs 0, so net Rs is "money saved vs today".

Also reported: precision@40, recall (count and rupees), PR-AUC, ROC-AUC, and accuracy (checked = "fraud")
next to the 98.73% "everything is genuine" baseline. Accuracy is shown only to prove it is the wrong KPI.

Bootstrap 95% range for net Rs: resample claims WITHIN each month (with replacement), re-pick the top 40,
recompute net Rs; repeat 1,000 times; report the 2.5th-97.5th percentiles.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

GOODWILL_RS = 380            # policy §4: genuine claim held for review
CHECK_COST_RS = 260          # policy §4: blended cost of one service contact / check
CHECKS_PER_MONTH = 40        # policy §5: investigation desk capacity
ALL_GENUINE_ACCURACY = 98.73 # % on clean train (Step 1) - the "do nothing" accuracy

REQUIRED = ["claim_id", "submitted_at", "is_fraud", "claim_amount_inr"]


def pick_top_k(df: pd.DataFrame, score_col: str = "score", k: int = CHECKS_PER_MONTH) -> np.ndarray:
    """
    Boolean array (same order as df): True for the claims the desk checks (top k per calendar month, score > 0 only).
    Works by row position, so it is safe even if df's index has duplicates.
    """
    work = df.reset_index(drop=True)
    month = work["submitted_at"].dt.to_period("M")
    order = work.assign(_m=month, _neg=-work[score_col]).sort_values(["_m", "_neg", "submitted_at", "claim_id"])
    order = order[order[score_col] > 0]
    chosen = order.groupby("_m", observed=True).head(k).index  # positions 0..n-1
    mask = np.zeros(len(work), dtype=bool)
    mask[chosen.to_numpy()] = True
    return mask


def _net(caught_rs: float, held: int, checks: int, check_cost: float = CHECK_COST_RS) -> float:
    return caught_rs - GOODWILL_RS * held - check_cost * checks


def _bootstrap_net(df: pd.DataFrame, score_col: str, k: int, n_boot: int, seed: int,
                   check_cost: float = CHECK_COST_RS) -> tuple[float, float]:
    """
    95% range of net Rs: resample claims within each month, re-pick top k, recompute.
    Ties are broken by submitted_at only (no claim_id); exact ties on both are rare and only swap identical-score claims.
    Scores are held fixed per claim, so history-based scores (e.g. rule (e)) are not re-derived per resample.
    """
    rng = np.random.default_rng(seed)
    months = []
    for _, g in df.groupby(df["submitted_at"].dt.to_period("M")):
        months.append((g[score_col].to_numpy(float), g["submitted_at"].to_numpy("datetime64[s]").astype(np.int64),
                       g["is_fraud"].to_numpy(int), g["claim_amount_inr"].to_numpy(float)))
    nets = np.zeros(n_boot)
    for b in range(n_boot):
        total = 0.0
        for s, t, y, amt in months:
            idx = rng.integers(0, len(s), len(s))
            s_b, t_b, y_b, a_b = s[idx], t[idx], y[idx], amt[idx]
            order = np.lexsort((t_b, -s_b))          # highest score first, then earliest
            order = order[s_b[order] > 0][:k]        # only flagged claims, at most k
            caught = y_b[order] == 1
            total += _net(a_b[order][caught].sum(), int((~caught).sum()), len(order), check_cost)
        nets[b] = total
    return float(np.percentile(nets, 2.5)), float(np.percentile(nets, 97.5))


def evaluate(df: pd.DataFrame, score_col: str = "score", k: int = CHECKS_PER_MONTH,
             n_boot: int = 1000, seed: int = 42, check_cost: float = CHECK_COST_RS) -> tuple[dict, pd.DataFrame]:
    """
    Score a ranking. `df` needs claim_id, submitted_at (datetime), is_fraud (0/1), claim_amount_inr and the score.
    check_cost: rupees per check (policy §4: 260). 0 = sensitivity "desk is fixed staff".
    Returns (summary dict over all months, per-month DataFrame).
    """
    missing = [c for c in REQUIRED + [score_col] if c not in df.columns]
    if missing:
        raise ValueError(f"evaluate() is missing columns: {missing}")
    df = df.reset_index(drop=True)
    checked = pick_top_k(df, score_col, k)
    y = df["is_fraud"].to_numpy(int)
    amt = df["claim_amount_inr"].to_numpy(float)
    caught = checked & (y == 1)
    held = checked & (y == 0)

    # Per-month table (shows the top-k really is picked month by month).
    month = df["submitted_at"].dt.to_period("M").astype(str)
    monthly = (pd.DataFrame({"month": month, "claims": 1, "frauds": y, "checks": checked.astype(int),
                             "fraud_caught": caught.astype(int), "fraud_rs_caught": np.where(caught, amt, 0.0),
                             "genuine_held": held.astype(int)})
               .groupby("month", as_index=False).sum())
    monthly["net_rs"] = _net(monthly["fraud_rs_caught"], monthly["genuine_held"], monthly["checks"], check_cost)

    n, n_fraud, n_checks = len(df), int(y.sum()), int(checked.sum())
    caught_rs = float(amt[caught].sum())
    net = _net(caught_rs, int(held.sum()), n_checks, check_cost)
    lo, hi = _bootstrap_net(df, score_col, k, n_boot, seed, check_cost) if n_boot else (np.nan, np.nan)
    scores = df[score_col].to_numpy(float)
    both_classes = 0 < n_fraud < n

    summary = {
        "claims": n,
        "frauds": n_fraud,
        "fraud_rs_total": float(amt[y == 1].sum()),
        "checks": n_checks,
        "fraud_caught": int(caught.sum()),
        "fraud_rs_caught": caught_rs,
        "genuine_held": int(held.sum()),
        "net_rs": net,
        "net_rs_ci_low": lo,
        "net_rs_ci_high": hi,
        "net_rs_per_check": net / n_checks if n_checks else 0.0,
        "fraud_rs_caught_per_check": caught_rs / n_checks if n_checks else 0.0,  # Farhan's metric
        "precision_at_k": caught.sum() / n_checks if n_checks else np.nan,
        "recall": caught.sum() / n_fraud if n_fraud else np.nan,
        "recall_rs": caught_rs / amt[y == 1].sum() if n_fraud else np.nan,
        "pr_auc": average_precision_score(y, scores) if both_classes else np.nan,
        "roc_auc": roc_auc_score(y, scores) if both_classes else np.nan,
        # Accuracy if "checked" means "predicted fraud" - shown only next to the do-nothing baselines.
        "accuracy_pct": 100 * (caught.sum() + ((y == 0) & ~checked).sum()) / n,
        "all_genuine_accuracy_pct": 100 * (1 - n_fraud / n),
        "all_genuine_accuracy_train_pct": ALL_GENUINE_ACCURACY,
    }
    return summary, monthly
