"""
Step 5: train, validate, choose and save the fraud model.

What this script does (run: python src/train.py, ~2-3 minutes):
  1. Builds features with build_features() under the frozen-cutoff rules (CLAUDE.md rules 2, 4, 9).
  2. Two time-based validation folds (never a random split):
       Fold A: train on claims before 1 Apr 2026, validate on Apr-Jun 2026 (label cutoff 1 Apr 2026).
       Fold B: train on claims before 1 Jun 2026, validate on June 2026 (label cutoff 1 Jun 2026) - most test-like,
               because it is the only fold whose training data includes claims after the 1 May policy change.
     Training rows use quarterly label cutoffs (features.build_features_by_quarter), so their label features are
     0-3 months stale, like validation and test.
  3. Two models: logistic regression (scaled, balanced class weights) and a small, regularised LightGBM
     (5 seeds, averaged; the spread is reported).
  4. Calibration (Platt / sigmoid): after fitting, a 1-D logistic curve maps the model's score to a probability,
     fitted on the model's scores for the last 3 months of its training window (the most recent, most test-like
     claims). It is judged out-of-time on the validation rows (calibration tables in the report). An out-of-time
     variant was tried and thrown away - see fit_model().
  5. Decision rule (CLAUDE.md rule 8): check a claim only if  p x amount - (1-p) x 380 - 260 > 0,
     at most 40 a month, highest expected rupees first. metrics.evaluate() scores this (score <= 0 = not checked).
  6. Ablations, a fairness check for new outlets, a paired bootstrap to decide what is "within the noise".
  7. Retrains the chosen setup on all labelled claims (before 1 Jul 2026) and saves models/model.pkl.
     Test claims (Jul-Sep 2026) are never loaded: history is cut at 1 Jul 2026.
Writes reports/model.md.
"""

from datetime import date
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from baselines import recent_partner_fraud
from clean import POLICY_CHANGE_DATE
from features import (BEHAVIOUR_FEATURES, CATEGORICAL_FEATURES, FEATURE_COLUMNS, LABEL_FEATURES, build_features,
                      build_features_by_quarter)
from masking import mask_text
from metrics import CHECK_COST_RS, CHECKS_PER_MONTH, GOODWILL_RS, evaluate, pick_top_k

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
MODEL_PATH = ROOT / "models" / "model.pkl"
REPORT = ROOT / "reports" / "model.md"

MODEL_VERSION = "1.2.0"   # 1.0.0 = Step 5; 1.1.0 = Step 5b; 1.2.0 = Step 5c (May left out of calibration)
TRAIN_END = pd.Timestamp("2026-07-01")        # all labelled claims are before this; also the test label cutoff
FOLDS = {                                     # name -> (validation start = label cutoff, validation end)
    "A": (pd.Timestamp("2026-04-01"), pd.Timestamp("2026-07-01")),
    "B": (pd.Timestamp("2026-06-01"), pd.Timestamp("2026-07-01")),
}
CALIBRATION_MONTHS = 3
SEEDS = [0, 1, 2, 3, 4]
LEGACY_WEIGHT = 0.5                           # ablation only: weight of legacy_zoho rows (undecided stored as 0)
LABEL_LAG_DAYS = 30                           # ablation only: labels take 30 days to be decided
N_BOOT = 1000
LR_C = 0.1                                    # fairly strong L2 penalty: few frauds, ~40 inputs
LGBM_PARAMS = dict(                           # small and regularised: only ~100-140 frauds to learn from
    n_estimators=200, learning_rate=0.05, num_leaves=4, max_depth=2, min_child_samples=150,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, class_weight="balanced",
    n_jobs=1, verbose=-1,
)
# Skewed counts / amounts: log1p before scaling (logistic regression only; trees don't care).
LOG_COLUMNS = ["claim_amount_inr", "customer_prior_claims", "partner_age_days", "serial_seen_before", "p_claims_30d",
               "p_claims_90d", "p_volume_jump", "p_labelled_claims", "p_past_frauds", "p_recent_frauds"]
MODEL_NAMES = {"lr": "Logistic regression", "lgbm": "LightGBM (5-seed mean)"}
DECIDE = "B"   # deciding fold: the only one whose training data includes post-May claims (see report section 1)

# ---- Step 5b (rules pre-registered in DECISIONS.md before any 5b run) ----
STEP5B_FEATURES = [c for c in FEATURE_COLUMNS if c not in
                   ("new_partner", "partner_age_days", "serial_seen_before", "p_labelled_claims",  # Step 5 drops
                    "inspector_note_present")]                                                   # 5b drop
POST_MAY_WEIGHTS = [1, 3, 5]
BACKTEST_MONTHS = [pd.Timestamp("2026-04-01"), pd.Timestamp("2026-05-01"), pd.Timestamp("2026-06-01")]
# Step 5c (post-hoc, see DECISIONS.md): May 2026 is the regime-break month. A model trained before May ranks May
# upside down, so its scores flatten the calibration curve. It is left out of the calibration months.
CALIBRATION_EXCLUDE = (pd.Timestamp("2026-05-01"),)
BACKTEST_PATH = CLEAN / "backtest_predictions.csv"   # out-of-time backtest scores for src/evaluate.py (gitignored)


def without(*cols: str) -> list[str]:
    return [c for c in FEATURE_COLUMNS if c not in cols]


FEATURE_SETS = {
    "all features": FEATURE_COLUMNS,
    "without new_partner": without("new_partner"),
    "without partner age (new_partner + partner_age_days)": without("new_partner", "partner_age_days"),
    "without partner label history": without(*LABEL_FEATURES),
    "without partner behaviour": without(*BEHAVIOUR_FEATURES),
    "without clock features (serial_seen_before, p_labelled_claims)": without("serial_seen_before",
                                                                              "p_labelled_claims"),
}
AGE_FREE = "without partner age (new_partner + partner_age_days)"
CLOCK_FREE = "without clock features (serial_seen_before, p_labelled_claims)"
# (label, feature set, label lag days, legacy weight)
ABLATIONS = [("all features (reference)", "all features", 0, 1.0)] + \
    [(name, name, 0, 1.0) for name in FEATURE_SETS if name != "all features"] + \
    [(f"{LABEL_LAG_DAYS}-day label delay", "all features", LABEL_LAG_DAYS, 1.0),
     (f"legacy Zoho rows weighted {LEGACY_WEIGHT}", "all features", 0, LEGACY_WEIGHT)]


# ---- data ---------------------------------------------------------------------------------------------------
def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Labelled claims + claim history cut at 1 Jul 2026 (so test claims are never touched)."""
    train = pd.read_csv(CLEAN / "train_clean.csv", parse_dates=["submitted_at", "onboarded_date"])
    history = pd.read_csv(CLEAN / "history_claims.csv", parse_dates=["submitted_at"])
    history = history[history["submitted_at"] < TRAIN_END].reset_index(drop=True)
    assert train["submitted_at"].max() < TRAIN_END
    return train.reset_index(drop=True), history


def fold_data(train, history, val_start, val_end, lag_days=0):
    """Training rows (before val_start, quarterly cutoffs) and validation rows (cutoff = val_start)."""
    lag = pd.Timedelta(days=lag_days)
    tr = train[train["submitted_at"] < val_start]
    va = train[(train["submitted_at"] >= val_start) & (train["submitted_at"] < val_end)]
    X_tr = build_features_by_quarter(tr, history, label_lag_days=lag_days)
    X_va = build_features(va, history, val_start - lag)
    return tr, X_tr, va, X_va


# ---- models ---------------------------------------------------------------------------------------------------
def make_pipeline(kind: str, features: list[str], seed: int) -> Pipeline:
    cat = [c for c in features if c in CATEGORICAL_FEATURES]
    num = [c for c in features if c not in cat]
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if kind == "lr":
        logs = [c for c in num if c in LOG_COLUMNS]
        plain = [c for c in num if c not in logs]
        log_scale = Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                              ("scale", StandardScaler())])
        prep = ColumnTransformer([("log", log_scale, logs), ("num", StandardScaler(), plain), ("cat", onehot, cat)])
        model = LogisticRegression(C=LR_C, class_weight="balanced", max_iter=5000)
    else:
        prep = ColumnTransformer([("num", "passthrough", num), ("cat", onehot, cat)])
        model = LGBMClassifier(**LGBM_PARAMS, random_state=seed)
    return Pipeline([("prep", prep), ("model", model)])


def raw_logit(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    p = np.clip(pipe.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(raw: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Platt scaling: p = 1 / (1 + exp(-(a * raw + b))). Two numbers, so it cannot overfit 30 frauds much."""
    m = LogisticRegression(C=1e6, max_iter=1000).fit(raw.reshape(-1, 1), y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def apply_platt(ab: tuple[float, float], raw: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(ab[0] * raw + ab[1])))


def fit_model(kind, features, X, y, t, weight, window_end, calibration: str = "recent",
              exclude_cal_months: tuple = ()) -> dict:
    """
    Fit and calibrate one model. Returns a plain dict 'bundle' that joblib can save.

    calibration="recent" (used): fit the model on the whole training window, then fit Platt on THAT model's
        scores for the last 3 months of the window. Recent months look most like the claims we will score.
    calibration="oot_monthly" (Step 5b, used for the final model): for each of the last 3 months M of the window,
        fit a helper model only on claims before M and score month M. Platt is fitted on those out-of-time scores
        only. Then the model is refitted on the whole window and the curve is applied. No score used for
        calibration comes from a model that saw that claim. exclude_cal_months (Step 5c) skips listed months
        (May 2026, the regime break); the remaining months are still out-of-time.
    calibration="recent" (Step 5, replaced in 5b): Platt fitted on the final model's own scores for the last 3
        months - in-sample, so it can be over-confident.
    calibration="oot_refit" (Step 5 first try, thrown away): fit a helper model on the window minus its last 3 months, fit
        Platt on its scores for those 3 held-out months, then refit on the whole window and reuse the curve.
        It broke under the May 2026 policy change: the helper had never seen a post-May claim, so its curve was
        almost flat and no claim ever cleared the check rule (see reports/model.md, section 7).
    """
    cal_start = window_end - pd.DateOffset(months=CALIBRATION_MONTHS)
    recent = (t >= cal_start).to_numpy()
    members = []
    for seed in (SEEDS if kind == "lgbm" else [0]):
        full = make_pipeline(kind, features, seed).fit(X[features], y, model__sample_weight=weight)
        if calibration == "recent":
            platt = fit_platt(raw_logit(full, X.loc[recent, features]), y[recent])
        elif calibration == "oot_monthly":
            raws, ys = [], []
            for k in range(CALIBRATION_MONTHS, 0, -1):
                m_start = window_end - pd.DateOffset(months=k)
                m_end = m_start + pd.DateOffset(months=1)
                if m_start in exclude_cal_months:
                    continue
                before = (t < m_start).to_numpy()
                month = ((t >= m_start) & (t < m_end)).to_numpy()
                helper = make_pipeline(kind, features, seed).fit(X.loc[before, features], y[before],
                                                                 model__sample_weight=weight[before])
                raws.append(raw_logit(helper, X.loc[month, features]))
                ys.append(y[month])
            platt = fit_platt(np.concatenate(raws), np.concatenate(ys))
        else:
            helper = make_pipeline(kind, features, seed).fit(X.loc[~recent, features], y[~recent],
                                                             model__sample_weight=weight[~recent])
            platt = fit_platt(raw_logit(helper, X.loc[recent, features]), y[recent])
        members.append({"seed": seed, "pipeline": full, "platt": platt})
    return {"kind": kind, "features": list(features), "members": members, "calibration": calibration,
            "calibration_window": (str(cal_start.date()), str(window_end.date())),
            "calibration_excluded_months": [str(m.date()) for m in exclude_cal_months]}


def predict_proba(bundle: dict, X: pd.DataFrame, member: int | None = None) -> np.ndarray:
    """Calibrated fraud probability (mean over seeds, or one seed's member)."""
    ms = bundle["members"] if member is None else [bundle["members"][member]]
    return np.mean([apply_platt(m["platt"], raw_logit(m["pipeline"], X[bundle["features"]])) for m in ms], axis=0)


def predict_uncalibrated(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    return np.mean([m["pipeline"].predict_proba(X[bundle["features"]])[:, 1] for m in bundle["members"]], axis=0)


def expected_rs(p: np.ndarray, amount, check_cost: float = CHECK_COST_RS) -> np.ndarray:
    """CLAUDE.md rule 8: rupees saved by checking = p x amount - (1-p) x 380 - 260. Check only if > 0."""
    return p * np.asarray(amount, float) - (1 - p) * GOODWILL_RS - check_cost


def post_may_weight(rows: pd.DataFrame, w: float) -> np.ndarray:
    """Step 5b: claims on/after 1 May 2026 count w times in training (w=1 = unweighted)."""
    return np.where(rows["submitted_at"].to_numpy() >= np.datetime64(POLICY_CHANGE_DATE), float(w), 1.0)


def lr_coefficients(bundle: dict) -> dict:
    """Logistic-regression coefficient per (scaled) input column, by name."""
    pipe = bundle["members"][0]["pipeline"]
    names = [x.split("__", 1)[1] for x in pipe["prep"].get_feature_names_out()]
    return dict(zip(names, pipe["model"].coef_[0]))


def behaviour_direction_ok(coef: dict) -> bool:
    """Pre-registered rule: claims_30d + claims_90d > 0 (judged together) and near-threshold share > 0."""
    return (coef["p_claims_30d"] + coef["p_claims_90d"] > 0) and coef["p_near_threshold_share_90d"] > 0


# ---- scoring --------------------------------------------------------------------------------------------------
def score(va: pd.DataFrame, p: np.ndarray, is_probability: bool = True) -> dict:
    """Money metrics use the expected-rupee rule; PR-AUC / ROC-AUC are on the probability itself."""
    ev = expected_rs(p, va["claim_amount_inr"]) if is_probability else p
    s, _ = evaluate(va.assign(score=ev), n_boot=N_BOOT)
    y = va["is_fraud"].to_numpy(int)
    s["pr_auc"], s["roc_auc"] = average_precision_score(y, p), roc_auc_score(y, p)
    if is_probability:
        s["net_rs_top40_by_p"] = evaluate(va.assign(score=p), n_boot=0)[0]["net_rs"]
    s["ev"] = ev
    return s


def _net_top_k(s, t, y, amt, k=CHECKS_PER_MONTH) -> float:
    order = np.lexsort((t, -s))
    order = order[s[order] > 0][:k]
    caught = y[order] == 1
    return amt[order][caught].sum() - GOODWILL_RS * (~caught).sum() - CHECK_COST_RS * len(order)


def paired_diff(va: pd.DataFrame, ev_a: np.ndarray, ev_b: np.ndarray, seed: int = 42) -> tuple[float, float]:
    """95% range of (net Rs of A - net Rs of B) when the SAME resampled claims are scored by both."""
    rng = np.random.default_rng(seed)
    month = va["submitted_at"].dt.to_period("M").to_numpy()
    groups = []
    for m in np.unique(month):
        i = np.where(month == m)[0]
        groups.append((va["submitted_at"].to_numpy("datetime64[s]").astype(np.int64)[i], va["is_fraud"].to_numpy(int)[i],
                       va["claim_amount_inr"].to_numpy(float)[i], ev_a[i], ev_b[i]))
    diffs = np.zeros(N_BOOT)
    for b in range(N_BOOT):
        for t, y, amt, a, c in groups:
            j = rng.integers(0, len(t), len(t))
            diffs[b] += _net_top_k(a[j], t[j], y[j], amt[j]) - _net_top_k(c[j], t[j], y[j], amt[j])
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def paired_pr_auc_diff(va: pd.DataFrame, p_a: np.ndarray, p_b: np.ndarray, seed: int = 42) -> tuple[float, float]:
    """95% range of PR-AUC(A) - PR-AUC(B) on the same resampled claims (resampled within each month)."""
    rng = np.random.default_rng(seed)
    month = va["submitted_at"].dt.to_period("M").to_numpy()
    y = va["is_fraud"].to_numpy(int)
    groups = [np.where(month == m)[0] for m in np.unique(month)]
    diffs = []
    for _ in range(N_BOOT):
        j = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        if 0 < y[j].sum() < len(j):
            diffs.append(average_precision_score(y[j], p_a[j]) - average_precision_score(y[j], p_b[j]))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def within_noise(lo: float, hi: float) -> bool:
    return lo <= 0 <= hi


# ---- report helpers ---------------------------------------------------------------------------------------------
def rs(x: float) -> str:
    return f"{x:,.0f}"


def pct(x: float) -> str:
    return "-" if x is None or np.isnan(x) else f"{100 * x:.1f}%"


def results_rows(name: str, s: dict) -> str:
    top40 = rs(s["net_rs_top40_by_p"]) if "net_rs_top40_by_p" in s else "-"
    return (f"| {name} | {s['checks']} | {s['fraud_caught']} (Rs {rs(s['fraud_rs_caught'])}) | {s['genuine_held']} "
            f"| **{rs(s['net_rs'])}** | {rs(s['net_rs_ci_low'])} to {rs(s['net_rs_ci_high'])} "
            f"| {pct(s['precision_at_k'])} | {pct(s['recall'])} / {pct(s['recall_rs'])} | {s['pr_auc']:.3f} "
            f"| {s['roc_auc']:.3f} | {s['accuracy_pct']:.2f}% ({s['all_genuine_accuracy_pct']:.2f}%) | {top40} |")


RESULTS_HEAD = ("| Model / rule | Checks | Fraud caught (Rs) | Genuine held | **Net Rs** | Net Rs 95% range "
                "| Precision of checks | Recall (count / Rs) | PR-AUC | ROC-AUC | Accuracy (all-genuine: this fold; train 98.73%) "
                "| Net Rs if top 40 by p |\n|" + "---|" * 12)


def calibration_table(y: np.ndarray, p: np.ndarray, raw: np.ndarray) -> list[str]:
    edges = [0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 1.0]
    labels = ["< 0.5%", "0.5-1%", "1-2%", "2-5%", "5-10%", "10-20%", "20%+"]
    b = pd.cut(p, edges, labels=labels, right=False, include_lowest=True)
    out = ["| Calibrated p bucket | Claims | Mean predicted p | Actual fraud rate | Frauds (actual) | Frauds expected (Σp) |",
           "|---|---|---|---|---|---|"]
    df = pd.DataFrame({"b": b, "y": y, "p": p})
    for lab in labels:
        g = df[df["b"] == lab]
        if len(g):
            out.append(f"| {lab} | {len(g):,} | {g['p'].mean():.2%} | {g['y'].mean():.2%} | {int(g['y'].sum())} "
                       f"| {g['p'].sum():.1f} |")
    out.append(f"| **All** | {len(df):,} | {p.mean():.2%} | {y.mean():.2%} | {int(y.sum())} | {p.sum():.1f} |")
    out.append("")
    out.append(f"Before calibration the same model's average p was {raw.mean():.1%} (balanced class weights inflate "
               f"it on purpose). Brier score: uncalibrated {brier_score_loss(y, raw):.4f}, calibrated "
               f"{brier_score_loss(y, p):.4f}, always-say-the-average {brier_score_loss(y, np.full(len(y), y.mean())):.4f}.")
    return out


def fairness_rows(va: pd.DataFrame, X_va: pd.DataFrame, ev: np.ndarray) -> dict:
    """Share of claims checked, for outlets with no fraud in the validation window, new vs old."""
    checked = pick_top_k(va.assign(score=ev))
    frauds_by_partner = va.groupby("partner_id")["is_fraud"].transform("sum").to_numpy()
    clean = frauds_by_partner == 0
    new = X_va["new_partner"].to_numpy() == 1
    out = {}
    for name, m in [("new, no fraud", clean & new), ("old, no fraud", clean & ~new)]:
        out[name] = (int(va.loc[m, "partner_id"].nunique()), int(m.sum()), int(checked[m].sum()))
    out["frauds caught at new outlets"] = int((checked & new & (va["is_fraud"].to_numpy() == 1)).sum())
    out["frauds at new outlets"] = int((new & (va["is_fraud"].to_numpy() == 1)).sum())
    return out


def top_features(bundle: dict, X: pd.DataFrame, n: int = 12) -> list[str]:
    """
    How much each ORIGINAL feature moves the score, comparable across numeric and category features.
    Logistic regression: per claim, contribution = coefficient x (transformed value), summed over a feature's
    columns (one-hot categories together); "typical effect" = standard deviation of that contribution across the
    training claims, in log-odds. LightGBM: share of total split gain.
    """
    pipe = bundle["members"][0]["pipeline"]
    out_names = [x.split("__", 1)[1] for x in pipe["prep"].get_feature_names_out()]
    feats = bundle["features"]
    cats = [f for f in feats if f in CATEGORICAL_FEATURES]

    def original(col):
        for f in cats:
            if col.startswith(f + "_"):
                return f
        return col

    groups = np.array([original(c) for c in out_names])
    if bundle["kind"] == "lr":
        coef = pipe["model"].coef_[0]
        contrib = pipe["prep"].transform(X[feats]) * coef
        rows = ["| Feature | Typical effect on log-odds (std across claims) | Direction |", "|---|---|---|"]
        effect = {f: float(contrib[:, groups == f].sum(axis=1).std()) for f in feats}
        for f in sorted(effect, key=effect.get, reverse=True)[:n]:
            idx = np.where(groups == f)[0]
            if f in cats:
                hi, lo = idx[np.argmax(coef[idx])], idx[np.argmin(coef[idx])]
                direction = (f"highest: {out_names[hi][len(f) + 1:]}, lowest: {out_names[lo][len(f) + 1:]}")
            else:
                direction = "higher → more fraud" if coef[idx[0]] > 0 else "higher → less fraud"
            rows.append(f"| `{f}` | {effect[f]:.2f} | {direction} |")
    else:
        gain = np.mean([m["pipeline"]["model"].booster_.feature_importance("gain") for m in bundle["members"]], axis=0)
        share = {f: gain[groups == f].sum() / gain.sum() for f in feats}
        rows = ["| Feature | Share of total gain |", "|---|---|"]
        rows += [f"| `{f}` | {share[f]:.1%} |" for f in sorted(share, key=share.get, reverse=True)[:n]]
    return rows


# ---- main ---------------------------------------------------------------------------------------------------------
def main() -> None:
    train, history = load()
    weight_of = lambda tr, w: np.where(tr["is_legacy"].to_numpy() == 1, w, 1.0)  # noqa: E731
    cache = {}

    def data(fold, lag):
        if (fold, lag) not in cache:
            cache[(fold, lag)] = fold_data(train, history, *FOLDS[fold], lag_days=lag)
        return cache[(fold, lag)]

    def run(kind, fold, feature_set="all features", lag=0, legacy_w=1.0, calibration="recent"):
        tr, X_tr, va, X_va = data(fold, lag)
        bundle = fit_model(kind, FEATURE_SETS[feature_set], X_tr, tr["is_fraud"].to_numpy(int), tr["submitted_at"],
                           weight_of(tr, legacy_w), FOLDS[fold][0], calibration)
        return bundle, predict_proba(bundle, X_va)

    L = ["# Model (Step 5 + 5b)\n",
         "**Read this first:** sections 1-7 are the Step 5 analysis (kept as a record; they use Step 5's in-sample "
         "calibration). Section 8 is Step 5b: out-of-time calibration, post-May weighting, monthly backtest, cost "
         "sensitivity. Section 8.6 is Step 5c (May left out of calibration, post-hoc). Sections 9-10 describe "
         "the final saved model (5c, version 1.2.0).\n"]
    results, probs, bundles = {}, {}, {}

    # ---- 1. main comparison -------------------------------------------------------------------------------------
    print("Main comparison ...")
    for fold in FOLDS:
        tr, X_tr, va, X_va = data(fold, 0)
        labelled_history = train[train["submitted_at"] < FOLDS[fold][1]]
        results[(fold, "nothing")] = score(va, np.zeros(len(va)), is_probability=False)
        rule_e = recent_partner_fraud(va, labelled_history).astype(float).to_numpy()
        results[(fold, "rule_e")] = score(va, rule_e, is_probability=False)
        # Same rule, but only with labels known at the cutoff - all a rule could use on test claims.
        frozen = labelled_history[labelled_history["submitted_at"] < FOLDS[fold][0]]
        rule_e_frozen = recent_partner_fraud(va, frozen).astype(float).to_numpy()
        results[(fold, "rule_e_frozen")] = score(va, rule_e_frozen, is_probability=False)
        for kind in ["lr", "lgbm"]:
            b, p = run(kind, fold)
            bundles[(fold, kind)], probs[(fold, kind)] = b, p
            results[(fold, kind)] = score(va, p)

    L.append("## Setup\n")
    for fold, (start, end) in FOLDS.items():
        tr, _, va, _ = data(fold, 0)
        L.append(f"- **Fold {fold}:** train on {len(tr):,} claims before {start:%d %b %Y} ({int(tr['is_fraud'].sum())} "
                 f"frauds); validate on {len(va):,} claims {start:%d %b} - {end - pd.Timedelta(days=1):%d %b %Y} "
                 f"({int(va['is_fraud'].sum())} frauds, Rs {rs(va.loc[va['is_fraud'] == 1, 'claim_amount_inr'].sum())}). "
                 f"Label cutoff for validation rows: {start:%d %b %Y}.")
    L.append("- Fold B is the most test-like: it is the only fold whose training data includes claims after the "
             "1 May 2026 policy change. Its validation month has only "
             f"{int(data('B', 0)[2]['is_fraud'].sum())} frauds, so every Fold B number is very noisy.")
    L.append("- Features: `build_features()` (32 columns). Training rows use quarterly label cutoffs. History is cut "
             "at 1 Jul 2026, so test claims are never read.")
    L.append(f"- Logistic regression: log1p on counts/amounts, standardised, one-hot categories, L2 C={LR_C}, "
             "balanced class weights. LightGBM: 200 trees, 4 leaves, depth 2, min 150 claims per leaf, row/column "
             "subsampling, L2=5, balanced class weights; 5 seeds, probabilities averaged.")
    L.append(f"- Calibration: Platt (sigmoid), fitted on the model's scores for the last {CALIBRATION_MONTHS} months "
             "of its training window (the most recent claims); judged out-of-time on validation (section 7).")
    L.append("- **Check rule:** check a claim only if p × amount − (1−p) × 380 − 260 > 0, at most 40 per month, "
             "highest expected rupees first. \"Net Rs if top 40 by p\" shows what happens if you instead always "
             "use all 40 checks on the highest probabilities.")
    L.append(f"- 95% ranges: bootstrap of claims within each month ({N_BOOT}×). Model comparisons use a *paired* "
             "bootstrap (both models scored on the same resampled claims); \"within the noise\" = the 95% range of "
             "the difference includes 0.\n")

    L.append("## 1. Results\n")
    for fold in FOLDS:
        va = data(fold, 0)[2]
        L.append(f"### Fold {fold} ({len(va):,} claims, {int(va['is_fraud'].sum())} frauds)\n")
        L.append(RESULTS_HEAD)
        L.append(results_rows("Check nothing (today)", results[(fold, "nothing")]))
        L.append(results_rows("Rule (e): partner fraud in previous 60 days (labels known next day)",
                              results[(fold, "rule_e")]))
        L.append(results_rows("Rule (e), labels frozen at the cutoff (as on test)", results[(fold, "rule_e_frozen")]))
        for kind in ["lr", "lgbm"]:
            L.append(results_rows(MODEL_NAMES[kind], results[(fold, kind)]))
        L.append("")
    L.append("Rule (e) has no probability, so it checks every flagged claim (up to 40). The first version assumes "
             "labels are known the next day (optimistic, Step 3); the frozen version uses only labels from before "
             "the fold's label cutoff, which is the fair comparison with the model.\n")
    L.append("### Why Fold A looks so bad: the pattern flipped on 1 May 2026\n")
    L.append("Fold A's models were trained only on claims before April, i.e. before the policy change. Ranking "
             "quality (ROC-AUC, 0.5 = random) inside Fold A's validation window:\n")
    L.append("| Model | April 2026 (before the change) | May-Jun 2026 (after the change) |")
    L.append("|---|---|---|")
    va_a = data("A", 0)[2]
    pre = (va_a["submitted_at"] < pd.Timestamp("2026-05-01")).to_numpy()
    ya = va_a["is_fraud"].to_numpy(int)
    for kind in ["lr", "lgbm"]:
        pa = probs[("A", kind)]
        L.append(f"| {MODEL_NAMES[kind]} | {roc_auc_score(ya[pre], pa[pre]):.3f} ({int(ya[pre].sum())} frauds) "
                 f"| {roc_auc_score(ya[~pre], pa[~pre]):.3f} ({int(ya[~pre].sum())} frauds) |")
    L.append("\nTrained on the old regime, the models still rank April well but rank May-Jun **worse than random**: "
             "the outlets that used to commit fraud stopped, and new outlets with no history started (Step 4). "
             "A model must see post-May claims to learn the new pattern. Only Fold B and the final model do.\n")

    # ---- 2. LightGBM seed spread ---------------------------------------------------------------------------------------
    L.append("## 2. LightGBM: spread over 5 seeds\n")
    L.append("| Fold | Seed | Net Rs | PR-AUC | ROC-AUC | Checks |")
    L.append("|---|---|---|---|---|---|")
    for fold in FOLDS:
        va, X_va = data(fold, 0)[2], data(fold, 0)[3]
        nets = []
        for i, seed in enumerate(SEEDS):
            p = predict_proba(bundles[(fold, "lgbm")], X_va, member=i)
            s, _ = evaluate(va.assign(score=expected_rs(p, va["claim_amount_inr"])), n_boot=0)
            nets.append(s["net_rs"])
            L.append(f"| {fold} | {seed} | {rs(s['net_rs'])} | {average_precision_score(va['is_fraud'], p):.3f} "
                     f"| {roc_auc_score(va['is_fraud'], p):.3f} | {s['checks']} |")
        L.append(f"| {fold} | **range** | **{rs(min(nets))} to {rs(max(nets))}** | | | |")
    L.append("")

    # ---- 3. family choice (decided on Fold B) ---------------------------------------------------------------------
    print("Paired comparison ...")
    L.append("## 3. Logistic regression vs LightGBM (paired)\n")
    L.append(f"**Deciding fold: {DECIDE}.** Fold A's models never saw a post-May claim and rank May-Jun worse than "
             "random (section 1), so Fold A cannot tell us which model is better for the post-May world that the test "
             "claims (Jul-Sep 2026) live in. It is reported as a stress test. Rule: take the simpler model (logistic "
             "regression) unless LightGBM is better beyond the noise on Fold B in net Rs or PR-AUC, and not worse "
             "beyond the noise in the other.\n")
    L.append("| Fold | Net Rs LightGBM − LR (95% range) | PR-AUC LightGBM − LR (95% range) |")
    L.append("|---|---|---|")
    fam = {}
    for fold in FOLDS:
        va = data(fold, 0)[2]
        d = results[(fold, "lgbm")]["net_rs"] - results[(fold, "lr")]["net_rs"]
        lo, hi = paired_diff(va, results[(fold, "lgbm")]["ev"], results[(fold, "lr")]["ev"])
        dp = results[(fold, "lgbm")]["pr_auc"] - results[(fold, "lr")]["pr_auc"]
        plo, phi = paired_pr_auc_diff(va, probs[(fold, "lgbm")], probs[(fold, "lr")])
        fam[fold] = (lo, hi, plo, phi)
        L.append(f"| {fold} | {rs(d)} ({rs(lo)} to {rs(hi)}) | {dp:+.3f} ({plo:+.3f} to {phi:+.3f}) |")
    lo, hi, plo, phi = fam[DECIDE]
    better, worse = (lo > 0) or (plo > 0), (hi < 0) or (phi < 0)
    family = "lgbm" if better and not worse else "lr"
    L.append(f"\nOn Fold {DECIDE}: LightGBM better beyond the noise: {'yes' if better else 'no'}; worse beyond the "
             f"noise: {'yes' if worse else 'no'}. **Chosen family: {MODEL_NAMES[family]}.**\n")

    # ---- 4. ablations -------------------------------------------------------------------------------------------------
    print("Ablations ...")
    L.append(f"## 4. Ablations ({MODEL_NAMES[family]})\n")
    L.append("Each row changes one thing versus \"all features\" of the chosen model. Fold A (45 frauds) as "
             "requested; remember its models rank post-May claims upside down, so Fold A rows show robustness, not "
             "which choice is better after May. Fold B decides. Difference = variant − reference, paired.\n")
    L.append("| Variant | Fold A net Rs | A: PR-AUC | A: diff vs reference (95% range) | Fold B net Rs | B: PR-AUC "
             "| B: diff vs reference (95% range) |")
    L.append("|---|---|---|---|---|---|---|")
    abl = {}
    for label, fset, lag, lw in ABLATIONS:
        cells, abl[label] = [], {}
        for fold in FOLDS:
            va, X_va = data(fold, lag)[2], data(fold, lag)[3]
            if label.startswith("all features"):
                b, p, s = bundles[(fold, family)], probs[(fold, family)], results[(fold, family)]
            else:
                b, p = run(family, fold, fset, lag, lw)
                s = score(va, p)
            ref = results[(fold, family)]
            lo, hi = (0.0, 0.0) if label.startswith("all features") else paired_diff(va, s["ev"], ref["ev"])
            abl[label][fold] = dict(s=s, p=p, bundle=b, lo=lo, hi=hi, diff=s["net_rs"] - ref["net_rs"])
            cells += [f"{rs(s['net_rs'])}", f"{s['pr_auc']:.3f}",
                      "-" if label.startswith("all features") else f"{rs(s['net_rs'] - ref['net_rs'])} ({rs(lo)} to {rs(hi)})"]
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    L.append("")

    # ---- 5. fairness -------------------------------------------------------------------------------------------------
    L.append("## 5. Fairness check: are clean new outlets being checked?\n")
    L.append("Outlets with **no fraud** in the validation window. \"Checked\" = picked by the check rule. "
             "\"Without partner age\" drops both `new_partner` and `partner_age_days` (dropping only the flag would "
             "leave the same information in the age).\n")
    L.append("| Fold | Model | New clean outlets: claims checked | Old clean outlets: claims checked "
             "| Frauds caught at new outlets | Net Rs |")
    L.append("|---|---|---|---|---|---|")
    for fold in FOLDS:
        va, X_va = data(fold, 0)[2], data(fold, 0)[3]
        for label in ["all features (reference)", "without new_partner", AGE_FREE]:
            r = abl[label][fold]
            f = fairness_rows(va, X_va, r["s"]["ev"])
            n_p, n_c, n_k = f["new, no fraud"]
            o_p, o_c, o_k = f["old, no fraud"]
            L.append(f"| {fold} | {label} | {n_k}/{n_c} ({n_k / max(n_c, 1):.1%}; {n_p} outlets) "
                     f"| {o_k}/{o_c} ({o_k / max(o_c, 1):.1%}; {o_p} outlets) "
                     f"| {f['frauds caught at new outlets']}/{f['frauds at new outlets']} | {rs(r['s']['net_rs'])} |")
    L.append("")

    L.append("Caveat: in Fold B the model checks only a handful of claims a month, so \"0 clean new-outlet claims "
             "checked\" says little about fairness by itself. The stronger argument is section 6: removing partner age "
             "costs almost nothing, so the model cannot be leaning on \"new = suspicious\".\n")

    # ---- 6. decide the final feature set: simplify one step at a time on the deciding fold ---------------------------
    print("Simplification steps ...")
    va_d = data(DECIDE, 0)[2]
    best_kind = max(["lr", "lgbm"], key=lambda k: results[(DECIDE, k)]["net_rs"])
    ref = results[(DECIDE, best_kind)]
    L.append("## 6. Simplification, one step at a time (Fold B)\n")
    L.append(f"Reference = the best full model on Fold {DECIDE} ({MODEL_NAMES[best_kind]}, net Rs {rs(ref['net_rs'])}). "
             "Each step removes features from the setup so far; it is kept only if the result is still within the "
             "noise of the reference (paired 95% range of the difference includes 0) or better. Steps are cumulative, "
             "so the final setup is checked as a whole, not feature by feature.\n")
    L.append("| Step | Net Rs | PR-AUC | Difference vs reference (95% range) | Kept? |")
    L.append("|---|---|---|---|---|")
    current, drops = list(FEATURE_COLUMNS), []
    for step, cols in [("drop partner age: new_partner + partner_age_days (fairness)", ["new_partner", "partner_age_days"]),
                       ("drop clock features: serial_seen_before + p_labelled_claims", ["serial_seen_before", "p_labelled_claims"])]:
        FEATURE_SETS["_candidate"] = [c for c in current if c not in cols]
        _, p_c = run(family, DECIDE, "_candidate")
        s_c = score(va_d, p_c)
        lo, hi = paired_diff(va_d, s_c["ev"], ref["ev"])
        keep = within_noise(lo, hi) or s_c["net_rs"] >= ref["net_rs"]
        if keep:
            current, drops = FEATURE_SETS["_candidate"], drops + cols
        L.append(f"| {step} | {rs(s_c['net_rs'])} | {s_c['pr_auc']:.3f} | {rs(s_c['net_rs'] - ref['net_rs'])} "
                 f"({rs(lo)} to {rs(hi)}) | {'yes' if keep else 'no'} |")
    L.append("\nHonest reading: each kept step costs Rs 640 on Fold B (one more genuine claim held) and passes only "
             "at the edge of the noise test (the upper end of its range is exactly 0, i.e. it is never better). With "
             "22 frauds this test has little power - by the same test, even dropping all partner label history "
             "(section 4) would count as \"within the noise\". So the drops are justified by fairness (partner age) "
             "and drift risk (clock features) at a small measured cost, not by being free.")
    legacy_label = f"legacy Zoho rows weighted {LEGACY_WEIGHT}"
    use_legacy_w = abl[legacy_label][DECIDE]["lo"] > 0           # only if clearly better on the deciding fold
    L.append(f"\nLegacy down-weighting: {'used' if use_legacy_w else 'not used'} (only if clearly better on "
             f"Fold {DECIDE}; section 4).\n")
    final_features = current
    FEATURE_SETS["final"] = final_features
    final_w = LEGACY_WEIGHT if use_legacy_w else 1.0

    print("Final configuration on both folds ...")
    final_val = {}
    L.append("### Final configuration on both folds\n")
    L.append(f"Dropped: {', '.join(f'`{c}`' for c in drops) if drops else 'nothing'}. Legacy weighting: "
             f"{'yes' if use_legacy_w else 'no (all rows weight 1)'}.\n")
    L.append(RESULTS_HEAD)
    for fold in FOLDS:
        va, X_va = data(fold, 0)[2], data(fold, 0)[3]
        b, p = run(family, fold, "final", 0, final_w)
        s = score(va, p)
        lo, hi = paired_diff(va, s["ev"], results[(fold, family)]["ev"])
        best_f = max(["lr", "lgbm"], key=lambda k: results[(fold, k)]["net_rs"])
        lo_b, hi_b = paired_diff(va, s["ev"], results[(fold, best_f)]["ev"])
        final_val[fold] = dict(s=s, p=p, bundle=b, lo=lo, hi=hi, lo_b=lo_b, hi_b=hi_b, best=best_f)
        L.append(results_rows(f"Fold {fold}: final", s))
    L.append("")
    for fold in FOLDS:
        r = final_val[fold]
        L.append(f"- Fold {fold}: final − best full model ({MODEL_NAMES[r['best']]}) = "
                 f"{rs(r['s']['net_rs'] - results[(fold, r['best'])]['net_rs'])} (95% range {rs(r['lo_b'])} to "
                 f"{rs(r['hi_b'])}); vs check-nothing: {rs(r['s']['net_rs'])} (range {rs(r['s']['net_rs_ci_low'])} "
                 f"to {rs(r['s']['net_rs_ci_high'])}).")
    L.append("")

    # ---- 7. calibration --------------------------------------------------------------------------------------------------
    L.append("## 7. Calibration (final configuration, validation rows)\n")
    L.append("The check rule multiplies p by the claim amount, so p must mean what it says: of claims given p = 10%, "
             "about 10 in 100 should be fraud.\n")
    for fold in FOLDS:
        va, X_va = data(fold, 0)[2], data(fold, 0)[3]
        r = final_val[fold]
        L.append(f"**Fold {fold}** (Platt fitted on the model's scores for {r['bundle']['calibration_window'][0]} "
                 f"to {r['bundle']['calibration_window'][1]}; table below is on unseen validation rows)\n")
        L += calibration_table(va["is_fraud"].to_numpy(int), r["p"], predict_uncalibrated(r["bundle"], X_va))
        L.append("")
    L.append("### Calibration method: what I tried first and why I changed it\n")
    L.append("First design (\"out-of-time with refit\"): fit a helper model on the training window minus its last 3 "
             "months, fit Platt on the helper's scores for those 3 months, refit on the whole window and reuse the "
             "curve. Final configuration, same features, both methods, scored on validation:\n")
    L.append("| Fold | Method | Platt slope | Σp vs actual frauds | Highest p | Log loss | Checks | Net Rs |")
    L.append("|---|---|---|---|---|---|---|---|")
    for fold in FOLDS:
        va = data(fold, 0)[2]
        yv = va["is_fraud"].to_numpy(int)
        for method in ["oot_refit", "recent"]:
            b, p = (final_val[fold]["bundle"], final_val[fold]["p"]) if method == "recent" else \
                run(family, fold, "final", 0, final_w, calibration="oot_refit")
            s_m, _ = evaluate(va.assign(score=expected_rs(p, va["claim_amount_inr"])), n_boot=0)
            slope = np.mean([m["platt"][0] for m in b["members"]])
            L.append(f"| {fold} | {'recent months (used)' if method == 'recent' else 'out-of-time with refit'} "
                     f"| {slope:.2f} | {p.sum():.1f} vs {int(yv.sum())} | {p.max():.1%} | {log_loss(yv, p):.4f} "
                     f"| {s_m['checks']} | {rs(s_m['net_rs'])} |")
    L.append("\nWhy the first design failed: in Fold B the 3 calibration months are Mar-May, and the helper was "
             "trained before March, so it had never seen a post-May claim. It ranked May claims badly, so Platt "
             "learned a nearly flat curve, the highest probability stayed tiny, and the check rule almost never "
             "fired. The model actually used for scoring HAS seen May, so calibrating its own recent scores fits "
             "better on Fold B (lower log loss on unseen validation rows, and p now reaches the levels where a check "
             "pays). On Fold A it is worse: that model ranks post-May claims upside down, and a sharper curve makes "
             "its wrong answers more confident. Fold B is the test-like fold, so the recent-months method is used. Risk: the curve is fitted on rows the model was "
             "trained on, which can make p slightly over-confident; the tables above are the out-of-time check.\n")

    # =================================================================================================================
    # STEP 5b
    # =================================================================================================================
    print("Step 5b ...")
    F5B = STEP5B_FEATURES
    FEATURE_SETS["5b"] = F5B
    X_all = build_features_by_quarter(train, history)
    y_all = train["is_fraud"].to_numpy(int)

    def run5b(fold_or_month, w, calibration="oot_monthly", exclude=()):
        """Fit the 5b model for a fold name ("A"/"B") or a backtest month start; return (bundle, va, X_va, p)."""
        if isinstance(fold_or_month, str):
            tr, X_tr, va, X_va = data(fold_or_month, 0)
            end_ = FOLDS[fold_or_month][0]
        else:
            m = fold_or_month
            key = ("month", m)
            if key not in cache:
                cache[key] = fold_data(train, history, m, m + pd.DateOffset(months=1))
            tr, X_tr, va, X_va = cache[key]
            end_ = m
        b = fit_model("lr", F5B, X_tr, tr["is_fraud"].to_numpy(int), tr["submitted_at"],
                      post_may_weight(tr, w), end_, calibration, exclude)
        return b, va, X_va, predict_proba(b, X_va)

    def fit_all(w, exclude=()):
        return fit_model("lr", F5B, X_all, y_all, train["submitted_at"], post_may_weight(train, w), TRAIN_END,
                         "oot_monthly", exclude)

    L.append("## 8. Step 5b: what changed and why\n")
    L.append("Sections 1-7 are the Step 5 analysis, kept as a record (they use the Step 5 in-sample calibration). "
             "Step 5b made five changes. The rules for choosing were written in DECISIONS.md and committed to git "
             "**before** any 5b run.\n")
    L.append("1. **Calibration is now out-of-time.** For each of the last 3 months of a training window, a model "
             "trained only on earlier claims scores that month; Platt is fitted on those scores only. Why: Step 5's "
             "in-sample Platt was fitted on rows the model had already learned, which can make p over-confident, and "
             "p drives the check rule.")
    L.append("2. **`inspector_note_present` dropped** (27 features). It largely overlaps with `partner_inspected` "
             "(a note implies an inspection; 1,189 of 9,353 inspected claims have none) and its coefficient pointed "
             "the confusing way (note present → more fraud), which would make an odd reason.")
    L.append("3. **Post-May weighting tested** (3× and 5×), under a pre-written rule.")
    L.append("4. **Monthly backtest** for Apr, May and Jun 2026, retraining before each month.")
    L.append("5. **Cost sensitivity**: Rs 260 vs Rs 0 per check, plus fraud Rs caught per check (Farhan).\n")

    # ---- 8.1 calibration: out-of-time vs in-sample ----
    print("  calibration comparison ...")
    L.append("### 8.1 Out-of-time calibration vs Step 5's in-sample calibration\n")
    L.append("Same model (27 features, unweighted), two ways to fit Platt, scored on unseen validation rows.\n")
    L.append("| Fold | Calibration | Platt slope | Σp vs actual frauds | Highest p | Log loss | Brier | Checks | Net Rs |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for fold in FOLDS:
        for cal in ["oot_monthly", "recent"]:
            b, va, X_va, p = run5b(fold, 1, cal)
            yv = va["is_fraud"].to_numpy(int)
            s_c, _ = evaluate(va.assign(score=expected_rs(p, va["claim_amount_inr"])), n_boot=0)
            L.append(f"| {fold} | {'out-of-time, monthly (5b)' if cal == 'oot_monthly' else 'in-sample (Step 5)'} "
                     f"| {b['members'][0]['platt'][0]:.2f} | {p.sum():.1f} vs {int(yv.sum())} | {p.max():.1%} "
                     f"| {log_loss(yv, p):.4f} | {brier_score_loss(yv, p):.4f} | {s_c['checks']} | {rs(s_c['net_rs'])} |")
    L.append("\nOut-of-time calibration was a pre-registered choice for a clean method (no score used for "
             "calibration comes from a model that saw the claim), not because it scores better. On Fold B it scores "
             "**worse** than Step 5's in-sample curve (higher log loss and Brier, no checks at all), because its "
             "calibration months include May, scored by a model trained before May that ranks May upside down (the "
             "helpers for March and April never saw post-May claims either, but those months are pre-May too). On Fold A it "
             "is better. See the problem note in section 9.\n")

    # ---- 8.2 post-May weighting ----
    print("  weighting ...")
    L.append("### 8.2 Post-May weighting (rule written before running)\n")
    L.append("Rule: adopt a weight only if Fold B PR-AUC does not drop vs 1× AND, in both the Fold B model and the "
             "all-data model, `p_claims_30d` + `p_claims_90d` coefficients > 0 and `p_near_threshold_share_90d` "
             "coefficient > 0. If both 3× and 5× pass, take the higher Fold B PR-AUC (tie → 3×).\n")
    L.append("| Post-May weight | Fold B PR-AUC | Fold B ROC-AUC | Fold B net Rs (95% range) | Checks / caught "
             "| Fold A PR-AUC | Behaviour direction OK (Fold B model / all-data model) |")
    L.append("|---|---|---|---|---|---|---|")
    wres = {}
    beh_cols = ["p_claims_30d", "p_claims_90d", "p_near_threshold_share_90d", "p_small_share_90d",
                "p_no_photo_share_90d", "p_volume_jump"]
    for w in POST_MAY_WEIGHTS:
        bB, vaB, _, pB = run5b("B", w)
        sB = score(vaB, pB)
        _, vaA, _, pA = run5b("A", w)
        ball = fit_all(w)
        cB, cAll = lr_coefficients(bB), lr_coefficients(ball)
        wres[w] = dict(bundleB=bB, pB=pB, sB=sB, prA=average_precision_score(vaA["is_fraud"], pA),
                       cB=cB, cAll=cAll, okB=behaviour_direction_ok(cB), okAll=behaviour_direction_ok(cAll),
                       all_bundle=ball)
        r = wres[w]
        L.append(f"| {w}× | {sB['pr_auc']:.3f} | {sB['roc_auc']:.3f} | {rs(sB['net_rs'])} "
                 f"({rs(sB['net_rs_ci_low'])} to {rs(sB['net_rs_ci_high'])}) | {sB['checks']} / {sB['fraud_caught']} "
                 f"| {r['prA']:.3f} | {'yes' if r['okB'] else 'no'} / {'yes' if r['okAll'] else 'no'} |")
    L.append("\nFold A's PR-AUC is the same for every weight because Fold A's training data has no post-May rows, "
             "so the weight changes nothing there (the same is true of the Fold B Platt curve, fitted on Mar-May scores "
             "from models trained before each month).")
    L.append("\n**Behaviour coefficients** (scaled inputs; + = more fraud). Post-May data says more claims and more "
             "near-threshold claims → more fraud (Step 4: May-Jun ROC-AUC 0.78 / 0.84 / 0.62 for claims 30d / 90d / "
             "near-threshold share).\n")
    L.append("| Coefficient | " + " | ".join(f"{w}× Fold B | {w}× all data" for w in POST_MAY_WEIGHTS) + " |")
    L.append("|---|" + "---|" * (2 * len(POST_MAY_WEIGHTS)))
    for c in beh_cols:
        L.append(f"| `{c}` | " + " | ".join(f"{wres[w]['cB'][c]:+.3f} | {wres[w]['cAll'][c]:+.3f}"
                                             for w in POST_MAY_WEIGHTS) + " |")
    L.append("| *claims 30d + 90d* | " + " | ".join(
        f"{wres[w]['cB']['p_claims_30d'] + wres[w]['cB']['p_claims_90d']:+.3f} | "
        f"{wres[w]['cAll']['p_claims_30d'] + wres[w]['cAll']['p_claims_90d']:+.3f}" for w in POST_MAY_WEIGHTS) + " |")
    base_pr = round(wres[1]["sB"]["pr_auc"], 3)
    passing = [w for w in POST_MAY_WEIGHTS if w != 1 and round(wres[w]["sB"]["pr_auc"], 3) >= base_pr
               and wres[w]["okB"] and wres[w]["okAll"]]
    chosen_w = max(passing, key=lambda w: (round(wres[w]["sB"]["pr_auc"], 3), -w)) if passing else 1
    L.append("")
    for w in POST_MAY_WEIGHTS[1:]:
        r = wres[w]
        why = []
        why.append(f"PR-AUC {r['sB']['pr_auc']:.3f} vs {base_pr:.3f} ({'ok' if round(r['sB']['pr_auc'], 3) >= base_pr else 'drops'})")
        why.append(f"direction Fold B {'ok' if r['okB'] else 'wrong'}, all data {'ok' if r['okAll'] else 'wrong'}")
        L.append(f"- {w}×: " + "; ".join(why) + f" → **{'passes' if w in passing else 'fails'}**.")
    L.append(f"- 1× reference: direction Fold B {'ok' if wres[1]['okB'] else 'wrong'}, all data "
             f"{'ok' if wres[1]['okAll'] else 'wrong'}.")
    L.append(f"\n**Result of the rule: post-May weight = {chosen_w}×.**\n")

    # ---- 8.3 monthly backtest ----
    print("  monthly backtest ...")
    L.append("### 8.3 Monthly backtest (chosen setup)\n")
    L.append("For each month: train on every labelled claim before the month starts (label cutoff = month start), "
             "calibrate out-of-time on the 3 months before it, score the month. This is how the model would have "
             "run live, retrained monthly. June is the same as Fold B.\n")
    L.append("| Month | Claims | Frauds (Rs) | Training has post-May claims? | PR-AUC | ROC-AUC | Checks | Frauds caught (Rs) "
             "| Net Rs (95% range) | Rule (e), frozen labels: net Rs (checks) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    bt = {}
    for m in BACKTEST_MONTHS:
        b, va, X_va, p = run5b(m, chosen_w)
        s_m = score(va, p)
        rule = recent_partner_fraud(va, train[train["submitted_at"] < m]).astype(float).to_numpy()
        s_r, _ = evaluate(va.assign(score=rule), n_boot=0)
        bt[m] = dict(bundle=b, va=va, X_va=X_va, p=p, s=s_m, rule=s_r)
        L.append(f"| {m:%b %Y} | {len(va):,} | {int(va['is_fraud'].sum())} (Rs "
                 f"{rs(va.loc[va['is_fraud'] == 1, 'claim_amount_inr'].sum())}) | {'yes' if m > POLICY_CHANGE_DATE else 'no'} "
                 f"| {s_m['pr_auc']:.3f} | {s_m['roc_auc']:.3f} | {s_m['checks']} | {s_m['fraud_caught']} "
                 f"(Rs {rs(s_m['fraud_rs_caught'])}) | {rs(s_m['net_rs'])} ({rs(s_m['net_rs_ci_low'])} to "
                 f"{rs(s_m['net_rs_ci_high'])}) | {rs(s_r['net_rs'])} ({s_r['checks']}) |")
    tot_net = sum(bt[m]["s"]["net_rs"] for m in BACKTEST_MONTHS)
    tot_rule = sum(bt[m]["rule"]["net_rs"] for m in BACKTEST_MONTHS)
    L.append(f"| **Apr-Jun total** | | | | | | {sum(bt[m]['s']['checks'] for m in BACKTEST_MONTHS)} "
             f"| {sum(bt[m]['s']['fraud_caught'] for m in BACKTEST_MONTHS)} | **{rs(tot_net)}** | {rs(tot_rule)} |")
    L.append("\nEach month's range is a bootstrap within that month. A model trained before May has never seen the "
             "new pattern, which is why April and May are where it can go wrong; June is the only month whose "
             "model has seen post-May claims.\n")

    # ---- 8.4 cost sensitivity ----
    print("  cost sensitivity ...")
    L.append("### 8.4 Cost sensitivity: Rs 260 vs Rs 0 per check\n")
    L.append("Rs 260 = policy §4 cost of a service contact. Rs 0 = \"the desk is fixed staff\". At Rs 0 the check rule "
             "itself changes (check if p × amount − (1−p) × 380 > 0), so more claims qualify; the table shows both the "
             "same checks re-priced and the re-optimised rule. Fraud Rs caught per check is Farhan's metric.\n")
    L.append("| Period | Checks (Rs 260 rule) | Net Rs at Rs 260 | Same checks at Rs 0 | Checks (Rs 0 rule) "
             "| Net Rs at Rs 0 (re-optimised) | Fraud Rs caught per check (Rs 260 rule) |")
    L.append("|---|---|---|---|---|---|---|")
    cost_rows = [(f"{m:%b %Y}", bt[m]["va"], bt[m]["p"]) for m in BACKTEST_MONTHS]
    _, vaA5, _, pA5 = run5b("A", chosen_w)
    cost_rows.append(("Fold A (Apr-Jun, one model trained before Apr)", vaA5, pA5))
    tot = dict(c260=0, n260=0, same0=0, c0=0, n0=0, caught=0.0)
    for name, va, p in cost_rows:
        s260, _ = evaluate(va.assign(score=expected_rs(p, va["claim_amount_inr"], CHECK_COST_RS)), n_boot=0)
        s0, _ = evaluate(va.assign(score=expected_rs(p, va["claim_amount_inr"], 0)), n_boot=0, check_cost=0)
        same0 = s260["net_rs"] + CHECK_COST_RS * s260["checks"]
        L.append(f"| {name} | {s260['checks']} | {rs(s260['net_rs'])} | {rs(same0)} | {s0['checks']} | {rs(s0['net_rs'])} "
                 f"| {rs(s260['fraud_rs_caught_per_check'])} |")
        if not name.startswith("Fold A"):
            tot["c260"] += s260["checks"]; tot["n260"] += s260["net_rs"]; tot["same0"] += same0
            tot["c0"] += s0["checks"]; tot["n0"] += s0["net_rs"]; tot["caught"] += s260["fraud_rs_caught"]
    L.append(f"| **Backtest Apr-Jun total** | {tot['c260']} | **{rs(tot['n260'])}** | {rs(tot['same0'])} | {tot['c0']} "
             f"| {rs(tot['n0'])} | {rs(tot['caught'] / tot['c260']) if tot['c260'] else '-'} |")
    L.append("\n**The memo leads with Rs 260 per check** (decided in DECISIONS.md before these numbers were run): it is "
             "the cost in Kestrel's own ops policy (§4), and it is the conservative choice for the same checks - re-pricing "
             "them at Rs 260 can only lower net Rs. (With the rule re-optimised for Rs 0, a single month can go either "
             "way: May is worse at Rs 0 because the cheaper rule makes more wrong checks.) Even if the desk's salaries are fixed, every check uses one of only 40 "
             "monthly slots, a call to the customer and a delayed payout. Rs 0 is shown as a sensitivity, and fraud "
             "Rs caught per check answers Farhan's question directly.\n")

    # ---- 8.5 calibration tables for the chosen setup ----
    L.append("### 8.5 Calibration of the chosen setup (unseen rows)\n")
    yb = np.concatenate([bt[m]["va"]["is_fraud"].to_numpy(int) for m in BACKTEST_MONTHS])
    pb = np.concatenate([bt[m]["p"] for m in BACKTEST_MONTHS])
    rb = np.concatenate([predict_uncalibrated(bt[m]["bundle"], bt[m]["X_va"]) for m in BACKTEST_MONTHS])
    L.append("**Monthly backtest, Apr-Jun pooled** (each month scored by its own model)\n")
    L += calibration_table(yb, pb, rb)
    L.append("")
    jun = bt[BACKTEST_MONTHS[-1]]
    L.append("**June only (= Fold B)**\n")
    L += calibration_table(jun["va"]["is_fraud"].to_numpy(int), jun["p"], predict_uncalibrated(jun["bundle"], jun["X_va"]))
    L.append("")

    # ---- 8.6 Step 5c: May left out of the calibration months (post-hoc) ----
    print("Step 5c ...")
    L.append("### 8.6 Step 5c: May 2026 left out of the calibration months (a post-hoc change)\n")
    L.append("**Honest label: this change was made after seeing the 5b results**, so it is not pre-registered. "
             "Reason: May 2026 is the month the pattern broke. Its calibration scores come from a model trained "
             "before May, which ranks May upside down (ROC-AUC 0.227), and that one month flattened the whole curve. "
             "Every remaining calibration month is still scored by a model trained only on earlier claims. "
             "Everything else (features, 5× post-May weight, model) is unchanged, so ranking (PR-AUC, ROC-AUC) is "
             "identical to 5b; only the probabilities and therefore the check decisions change.\n")
    final_5b = wres[chosen_w]["all_bundle"]
    final = fit_all(chosen_w, CALIBRATION_EXCLUDE)
    bt5c = {}
    for m in BACKTEST_MONTHS:
        b, va, X_va, p = run5b(m, chosen_w, exclude=CALIBRATION_EXCLUDE)
        bt5c[m] = dict(bundle=b, va=va, X_va=X_va, p=p, s=score(va, p), rule=bt[m]["rule"])
    L.append("| Model | Calibration months used | Platt slope before (5b) | Platt slope after (5c) |")
    L.append("|---|---|---|---|")
    for m in BACKTEST_MONTHS:
        used = [f"{(m - pd.DateOffset(months=k)):%b}" for k in range(CALIBRATION_MONTHS, 0, -1)
                if (m - pd.DateOffset(months=k)) not in CALIBRATION_EXCLUDE]
        L.append(f"| Backtest {m:%b %Y} | {', '.join(used)} | {bt[m]['bundle']['members'][0]['platt'][0]:.2f} "
                 f"| {bt5c[m]['bundle']['members'][0]['platt'][0]:.2f} |")
    L.append(f"| **Saved model (all data)** | Apr, Jun | {final_5b['members'][0]['platt'][0]:.2f} "
             f"| **{final['members'][0]['platt'][0]:.2f}** |")
    L.append("\nOnly models whose calibration window contains May change (June's backtest model and the saved model).\n")
    L.append("**Monthly backtest with the 5c calibration**\n")
    L.append("| Month | Claims | Frauds (Rs) | PR-AUC | Checks | Frauds caught (Rs) | Genuine held | Net Rs (95% range) "
             "| 5b net Rs (checks) | Rule (e), frozen labels: net Rs (checks) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for m in BACKTEST_MONTHS:
        r, va = bt5c[m], bt5c[m]["va"]
        L.append(f"| {m:%b %Y} | {len(va):,} | {int(va['is_fraud'].sum())} (Rs "
                 f"{rs(va.loc[va['is_fraud'] == 1, 'claim_amount_inr'].sum())}) | {r['s']['pr_auc']:.3f} "
                 f"| {r['s']['checks']} | {r['s']['fraud_caught']} (Rs {rs(r['s']['fraud_rs_caught'])}) "
                 f"| {r['s']['genuine_held']} | {rs(r['s']['net_rs'])} ({rs(r['s']['net_rs_ci_low'])} to "
                 f"{rs(r['s']['net_rs_ci_high'])}) | {rs(bt[m]['s']['net_rs'])} ({bt[m]['s']['checks']}) "
                 f"| {rs(r['rule']['net_rs'])} ({r['rule']['checks']}) |")
    tot5c = sum(bt5c[m]["s"]["net_rs"] for m in BACKTEST_MONTHS)
    L.append(f"| **Apr-Jun total** | | | | {sum(bt5c[m]['s']['checks'] for m in BACKTEST_MONTHS)} "
             f"| {sum(bt5c[m]['s']['fraud_caught'] for m in BACKTEST_MONTHS)} "
             f"| {sum(bt5c[m]['s']['genuine_held'] for m in BACKTEST_MONTHS)} | **{rs(tot5c)}** | {rs(tot_net)} "
             f"| {rs(tot_rule)} |")
    y5 = np.concatenate([bt5c[m]["va"]["is_fraud"].to_numpy(int) for m in BACKTEST_MONTHS])
    p5 = np.concatenate([bt5c[m]["p"] for m in BACKTEST_MONTHS])
    r5 = np.concatenate([predict_uncalibrated(bt5c[m]["bundle"], bt5c[m]["X_va"]) for m in BACKTEST_MONTHS])
    L.append("\n**Calibration with 5c, Apr-Jun pooled (unseen rows)**\n")
    L += calibration_table(y5, p5, r5)
    L.append("")

    # Out-of-time backtest scores for src/evaluate.py (data/ is gitignored).
    rows = []
    for m in BACKTEST_MONTHS:
        r = bt5c[m]
        part = r["X_va"][F5B].copy()
        part.insert(0, "p", r["p"])
        part.insert(0, "month", f"{m:%Y-%m}")
        part.insert(0, "claim_id", r["va"]["claim_id"].to_numpy())
        rows.append(part)
    pd.concat(rows).to_csv(BACKTEST_PATH, index=False)

    # ---- final model on all data (5c) ----
    print("Final model on all labelled claims ...")
    # Aggregates the API needs to word its reasons (no claim rows, no partner IDs): the average transformed input
    # (contributions are measured against an average claim), typical outlet activity in Apr-Jun 2026, and fraud
    # rates by product family and partner type.
    pipe = final["members"][0]["pipeline"]
    recent_x = X_all.loc[(train["submitted_at"] >= BACKTEST_MONTHS[0]).to_numpy()]
    final["explain"] = {
        "transformed_mean": pipe["prep"].transform(X_all[F5B]).mean(axis=0).tolist(),
        "typical_recent": {c: float(recent_x[c].median()) for c in
                           ["p_claims_30d", "p_claims_90d", "p_small_share_90d", "p_near_threshold_share_90d",
                            "p_no_photo_share_90d"]},
        "overall_fraud_rate": float(train["is_fraud"].mean()),
        "family_fraud_rate": {k: float(v) for k, v in train.groupby("family")["is_fraud"].mean().items()},
        "partner_type_fraud_rate": {k: float(v) for k, v in train.groupby("partner_type")["is_fraud"].mean().items()},
    }
    final.update({
        "version": MODEL_VERSION, "trained_on": str(date.today()),
        "train_rows": len(train), "train_frauds": int(train["is_fraud"].sum()),
        "train_period": (str(train["submitted_at"].min().date()), str(train["submitted_at"].max().date())),
        "label_cutoff_for_scoring": str(TRAIN_END.date()), "post_may_weight": chosen_w, "legacy_weight": 1.0,
        "check_rule": "check if p*amount - (1-p)*380 - 260 > 0; at most 40 per month, highest first",
        "library_versions": {"scikit-learn": sklearn.__version__, "lightgbm": lightgbm.__version__,
                             "pandas": pd.__version__, "numpy": np.__version__},
        "validation": {f"{m:%Y-%m}": {k: bt5c[m]["s"][k] for k in ["net_rs", "net_rs_ci_low", "net_rs_ci_high",
                                                                     "pr_auc", "roc_auc", "checks", "fraud_caught"]}
                       for m in BACKTEST_MONTHS},
    })
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH)

    jun = bt5c[BACKTEST_MONTHS[-1]]
    sJ = jun["s"]
    ruleJ = results[(DECIDE, "rule_e_frozen")]
    lo_r, hi_r = paired_diff(jun["va"], sJ["ev"], ruleJ["ev"])
    a_f = final["members"][0]["platt"][0]
    recent_rows = (train["submitted_at"] >= BACKTEST_MONTHS[0]).to_numpy()
    p_recent = predict_proba(final, X_all.loc[recent_rows])
    ev_recent = expected_rs(p_recent, train.loc[recent_rows, "claim_amount_inr"])
    L.append("## 9. Final choice and why\n")
    L.append(f"- **Model:** logistic regression, out-of-time Platt calibration on Apr and Jun 2026 (May left out, "
             f"Step 5c), post-May weight {chosen_w}×, version {MODEL_VERSION}, saved to `models/model.pkl` with its "
             f"feature list. Trained on all {len(train):,} labelled claims ({int(train['is_fraud'].sum())} frauds, "
             "Apr 2025 - Jun 2026). For test claims use label cutoff 1 Jul 2026.")
    L.append(f"- **Features ({len(F5B)}):** all of `build_features()` except `new_partner`, `partner_age_days` "
             "(fairness), `serial_seen_before`, `p_labelled_claims` (clock risk) and `inspector_note_present` "
             "(largely overlaps with `partner_inspected`).")
    L.append("- **Most influential inputs in the saved model:**\n")
    L += top_features(final, X_all)
    L.append("")
    L.append("### Honest summary\n")
    L.append(f"- **Monthly backtest Apr-Jun (5c):** net Rs {rs(tot5c)} in total vs Rs 0 for doing nothing and "
             f"{rs(tot_rule)} for rule (e) with frozen labels. By month: "
             + ", ".join(f"{m:%b} {rs(bt5c[m]['s']['net_rs'])} ({bt5c[m]['s']['checks']} checks, "
                         f"{bt5c[m]['s']['fraud_caught']} caught)" for m in BACKTEST_MONTHS) + ".")
    L.append(f"- **June (= Fold B), model vs rule (e) with frozen labels:** {rs(sJ['net_rs'])} vs {rs(ruleJ['net_rs'])}; "
             f"difference {rs(sJ['net_rs'] - ruleJ['net_rs'])} (paired 95% range {rs(lo_r)} to {rs(hi_r)}) - "
             + ("within the noise." if within_noise(lo_r, hi_r) else ("better beyond the noise." if lo_r > 0 else "worse beyond the noise.")))
    L.append(f"- **Calibration:** out-of-time, May left out (post-hoc). Saved model slope {a_f:.2f} (5b: "
             f"{final_5b['members'][0]['platt'][0]:.2f}); on Apr-Jun 2026 claims its p reaches {p_recent.max():.1%} "
             f"and {int((ev_recent > 0).sum())} of {int(recent_rows.sum()):,} claims would pass the check rule "
             "(in-sample illustration only). Pooled backtest Σp "
             f"{p5.sum():.1f} vs {int(y5.sum())} actual frauds.")
    L.append("- **Expect test to be weaker than June.** Test labels are frozen at 1 Jul for all of Jul-Sep (0-3 "
             "months old), and Step 5's 30-day-delay ablation showed the model is very sensitive to label age. "
             "Kestrel should feed investigation outcomes back monthly.")
    L.append("- **Behaviour direction only partly fixed by weighting:** with 5×, claims 30d + 90d together and the "
             "near-threshold share point the right way (the pre-written rule), but `p_claims_30d` on its own is "
             "still negative - it overlaps heavily with `p_claims_90d`.")
    L.append("- **Label-history signs:** the label-history features are strongly correlated and can take opposite "
             "signs (see the table above); read them as one group. Plain-English reasons (Step 9) should explain them "
             "together, not one by one.")
    L.append("- **Everything rests on few frauds** (22 in June, 45 in Apr-Jun). Treat every rupee figure as a range.\n")

    L.append("## 10. What I threw away\n")
    L.append("- Accuracy as a target: every model here scores about the same accuracy as checking nothing.")
    L.append("- Ranking by probability alone (always 40 checks): compare the last column of the results tables.")
    L.append("- Isotonic calibration: with ~30 frauds per calibration window it would make a jagged step function.")
    L.append("- Step 5's first calibration (out-of-time with one helper and refit): curve went flat (section 7).")
    L.append("- Step 5's in-sample calibration: replaced in 5b by out-of-time monthly calibration for method "
             "cleanliness, although it scored better on Fold B (section 8.1).")
    L.append("- 5b's calibration including May: too flat (slope "
             f"{final_5b['members'][0]['platt'][0]:.2f}); May left out in 5c (section 8.6, post-hoc).")
    L.append("- A random train/validation split: forbidden (time order matters; the policy changed in May 2026).")
    L.append("- LightGBM: not better beyond the noise on Fold B (section 3), and harder to explain.")
    L.append("- Features: `new_partner`, `partner_age_days`, `serial_seen_before`, `p_labelled_claims` (section 6), "
             "`inspector_note_present` (5b).")
    L.append("- Down-weighting legacy Zoho rows: no clear gain (section 4).")
    L.append(f"- Post-May weights not chosen: {', '.join(f'{w}×' for w in POST_MAY_WEIGHTS if w != chosen_w)} (section 8.2).")
    L.append("- My first Step 5 selection rule, which weighed Fold A and Fold B equally (see DECISIONS.md). Fold B "
             "was used for design choices, so its numbers are somewhat optimistic; the test set was never used.")

    REPORT.write_text(mask_text("\n".join(L)) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT} and {MODEL_PATH}")
    print(f"5c: post-May weight={chosen_w}, features={len(F5B)}, slope {final_5b['members'][0]['platt'][0]:.2f} -> "
          f"{final['members'][0]['platt'][0]:.2f}, backtest total net={tot5c:.0f} (5b {tot_net:.0f})")
    for m in BACKTEST_MONTHS:
        print(f"{m:%Y-%m}", {k: round(float(bt5c[m]['s'][k]), 3) for k in ['net_rs', 'pr_auc', 'checks', 'fraud_caught']})

if __name__ == "__main__":
    main()
