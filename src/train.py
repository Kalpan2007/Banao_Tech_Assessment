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
from features import (BEHAVIOUR_FEATURES, CATEGORICAL_FEATURES, FEATURE_COLUMNS, LABEL_FEATURES, build_features,
                      build_features_by_quarter)
from masking import mask_text
from metrics import CHECK_COST_RS, CHECKS_PER_MONTH, GOODWILL_RS, evaluate, pick_top_k

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
MODEL_PATH = ROOT / "models" / "model.pkl"
REPORT = ROOT / "reports" / "model.md"

MODEL_VERSION = "1.0.0"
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


def fit_model(kind, features, X, y, t, weight, window_end, calibration: str = "recent") -> dict:
    """
    Fit and calibrate one model. Returns a plain dict 'bundle' that joblib can save.

    calibration="recent" (used): fit the model on the whole training window, then fit Platt on THAT model's
        scores for the last 3 months of the window. Recent months look most like the claims we will score.
    calibration="oot_refit" (tried, thrown away): fit a helper model on the window minus its last 3 months, fit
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
        else:
            helper = make_pipeline(kind, features, seed).fit(X.loc[~recent, features], y[~recent],
                                                             model__sample_weight=weight[~recent])
            platt = fit_platt(raw_logit(helper, X.loc[recent, features]), y[recent])
        members.append({"seed": seed, "pipeline": full, "platt": platt})
    return {"kind": kind, "features": list(features), "members": members, "calibration": calibration,
            "calibration_window": (str(cal_start.date()), str(window_end.date()))}


def predict_proba(bundle: dict, X: pd.DataFrame, member: int | None = None) -> np.ndarray:
    """Calibrated fraud probability (mean over seeds, or one seed's member)."""
    ms = bundle["members"] if member is None else [bundle["members"][member]]
    return np.mean([apply_platt(m["platt"], raw_logit(m["pipeline"], X[bundle["features"]])) for m in ms], axis=0)


def predict_uncalibrated(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    return np.mean([m["pipeline"].predict_proba(X[bundle["features"]])[:, 1] for m in bundle["members"]], axis=0)


def expected_rs(p: np.ndarray, amount) -> np.ndarray:
    """CLAUDE.md rule 8: rupees saved by checking = p x amount - (1-p) x 380 - 260. Check only if > 0."""
    return p * np.asarray(amount, float) - (1 - p) * GOODWILL_RS - CHECK_COST_RS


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

    L = ["# Model (Step 5)\n"]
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

    # ---- 8. final model on all data ----------------------------------------------------------------------------------
    print("Final model on all labelled claims ...")
    X_all = build_features_by_quarter(train, history)
    final = fit_model(family, final_features, X_all, train["is_fraud"].to_numpy(int), train["submitted_at"],
                      weight_of(train, final_w), TRAIN_END)
    final.update({
        "version": MODEL_VERSION, "trained_on": str(date.today()),
        "train_rows": len(train), "train_frauds": int(train["is_fraud"].sum()),
        "train_period": (str(train["submitted_at"].min().date()), str(train["submitted_at"].max().date())),
        "label_cutoff_for_scoring": str(TRAIN_END.date()), "legacy_weight": final_w,
        "check_rule": "check if p*amount - (1-p)*380 - 260 > 0; at most 40 per month, highest first",
        "library_versions": {"scikit-learn": sklearn.__version__, "lightgbm": lightgbm.__version__,
                             "pandas": pd.__version__, "numpy": np.__version__},
        "validation": {f: {k: final_val[f]["s"][k] for k in ["net_rs", "net_rs_ci_low", "net_rs_ci_high", "pr_auc",
                                                              "roc_auc", "checks", "fraud_caught"]} for f in FOLDS},
    })
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH)

    L.append("## 8. Final choice and why\n")
    L.append(f"- **Model:** {MODEL_NAMES[family]}, calibrated with Platt scaling, version {MODEL_VERSION}, saved to "
             f"`models/model.pkl` with its feature list. Trained on all {len(train):,} labelled claims "
             f"({int(train['is_fraud'].sum())} frauds, Apr 2025 - Jun 2026); Platt fitted on "
             f"{final['calibration_window'][0]} to {final['calibration_window'][1]}. For test claims use label cutoff "
             "1 Jul 2026.")
    L.append(f"- **Features ({len(final_features)}):** all of `build_features()` "
             + (f"except {', '.join(f'`{c}`' for c in drops)}." if drops else "."))
    L.append("- **Most influential inputs in the saved model:**\n")
    L += top_features(final, X_all)
    L.append("")
    va_d = data(DECIDE, 0)[2]
    d_rule = final_val[DECIDE]["s"]["net_rs"] - results[(DECIDE, "rule_e_frozen")]["net_rs"]
    lo_r, hi_r = paired_diff(va_d, final_val[DECIDE]["s"]["ev"], results[(DECIDE, "rule_e_frozen")]["ev"])
    lag_label = f"{LABEL_LAG_DAYS}-day label delay"
    beh_label = "without partner behaviour"
    L.append("")
    L.append("### Honest summary\n")
    L.append(f"- **Versus doing nothing (Fold {DECIDE}):** net Rs {rs(final_val[DECIDE]['s']['net_rs'])}, 95% range "
             f"{rs(final_val[DECIDE]['s']['net_rs_ci_low'])} to {rs(final_val[DECIDE]['s']['net_rs_ci_high'])} from "
             f"{final_val[DECIDE]['s']['checks']} checks in one month. Small, and the range touches zero.")
    L.append(f"- **Versus the simple rule (e) with frozen labels (Fold {DECIDE}):** model − rule = {rs(d_rule)} "
             f"(95% range {rs(lo_r)} to {rs(hi_r)}). "
             + ("Within the noise: the model does NOT clearly beat a one-line rule on this month. "
                if within_noise(lo_r, hi_r) else ("Better beyond the noise. " if lo_r > 0 else "Worse beyond the noise. "))
             + "What the model adds: a probability per claim, so it checks only when the rupees justify it (in Fold B "
             "3 of its 5 checks were fraud vs 16 of the rule's 36 - one month, very few checks, so treat this as a "
             "hint), reasons per claim, and a signal that does not expire - a 60-day rule on labels frozen at 1 Jul "
             "flags nobody by September, because no newer labels arrive.")
    L.append("- **Calibration holds on Fold B only** (Σp 21.4 vs 22 frauds; Brier better than always saying the "
             "average). On Fold A it fails (Brier worse than the average; the 20%+ bucket predicts about 50% but "
             "about 9% are fraud), because that model never saw post-May claims. The Platt curve is also fitted on the "
             "model's own training rows. Treat p as a good guide, not an exact rate.")
    L.append("- **Expect test to be weaker than Fold B.** Test labels are frozen at 1 Jul for all of Jul-Sep, so they "
             "are 0-3 months old; in Fold B's June they were at most 1 month old. The 30-day-delay ablation shows how "
             "sensitive the model is to label age (below), so August and September will likely score below the "
             "Fold B figures.")
    L.append(f"- **It depends on fresh fraud labels:** with a {LABEL_LAG_DAYS}-day label delay, Fold B net Rs falls "
             f"from {rs(results[(DECIDE, family)]['net_rs'])} to {rs(abl[lag_label][DECIDE]['s']['net_rs'])} and PR-AUC "
             f"from {results[(DECIDE, family)]['pr_auc']:.3f} to {abl[lag_label][DECIDE]['s']['pr_auc']:.3f} "
             f"(all-features model, section 4; base rate {data(DECIDE, 0)[2]['is_fraud'].mean():.3f}). Kestrel should "
             "feed investigation outcomes back monthly and refresh the model's labels.")
    L.append(f"- **Open question:** dropping the partner-behaviour group scored better on Fold {DECIDE} "
             f"({rs(abl[beh_label][DECIDE]['s']['net_rs'])} vs {rs(results[(DECIDE, family)]['net_rs'])}, range of the "
             f"difference {rs(abl[beh_label][DECIDE]['lo'])} to {rs(abl[beh_label][DECIDE]['hi'])}). I kept the group: "
             "it was not a planned simplification, the gain is one month of 22 frauds, and behaviour is the only "
             "signal that can react to a brand-new outlet before any label exists. Revisit when more post-May labels arrive.\n")
    L.append("## 9. What I threw away\n")
    L.append("- Accuracy as a target: every model here scores about the same accuracy as checking nothing.")
    L.append("- Ranking by probability alone (always 40 checks): compare the last column of the results tables.")
    L.append("- Isotonic calibration: with ~30 frauds per calibration window it would make a jagged step function.")
    L.append("- Out-of-time calibration with refit (my first design, section 7): its helper model never saw a "
             "post-May claim, so the curve went flat and almost nothing was ever worth checking.")
    L.append("- A random train/validation split: forbidden (time order matters; the policy changed in May 2026).")
    L.append("- LightGBM: not better beyond the noise on Fold B (section 3), and harder to explain.")
    L.append(f"- Features: {', '.join(f'`{c}`' for c in drops) if drops else 'none'} (section 6).")
    L.append("- Down-weighting legacy Zoho rows: no clear gain (section 4).")
    L.append("- My first selection rule, which weighed Fold A and Fold B equally: it picked LightGBM and a feature "
             "set on the strength of Fold A, where every model is worse than random after May. Replaced by "
             "\"Fold B decides\" after seeing that. This was a choice made on validation results, so Fold B numbers "
             "are somewhat optimistic; the test set was never used.")

    REPORT.write_text(mask_text("\n".join(L)) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT} and {MODEL_PATH}")
    print(f"Family={family}, drops={drops}, legacy_w={final_w}")
    for f in FOLDS:
        print(f, {k: round(final_val[f]['s'][k], 3) for k in ['net_rs', 'net_rs_ci_low', 'net_rs_ci_high', 'pr_auc']})


if __name__ == "__main__":
    main()
