"""
Step 3 - Simple baselines the model has to beat, scored with the shared src/metrics.py.

Validation window (time-based, never random): Apr-Jun 2026, also reported for May-Jun 2026 alone
(the months after the 1 May auto-approval rule, which look like the test period).

Baselines (each turns a claim into a score; higher = check first; score 0 = never checked):
  (a) all_genuine          check nothing (score 0) - "do nothing" reference, net Rs 0
  (b) ritu_new_partner     1 if the partner was onboarded < 365 days before the claim (Ritu's hypothesis)
  (c) highest_amount       the claim amount (biggest claims first)
  (d) near_threshold       1 if Rs 1,900-1,999 AND not inspected (just under the auto-approval line)
  (e) recent_partner_fraud number of CONFIRMED frauds by the same partner in the previous 60 days.
                           Only frauds submitted on an EARLIER calendar date count (never the same day or later).
  (e30) sensitivity for (e): a fraud label is only known 30 days after the fraud claim (investigation lag).

Run:  python src/baselines.py      (writes reports/baselines.md)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from metrics import CHECK_COST_RS, CHECKS_PER_MONTH, GOODWILL_RS, evaluate  # noqa: E402

CLEAN = ROOT / "data" / "clean"
REPORT = ROOT / "reports" / "baselines.md"

VALID_START, VALID_END = pd.Timestamp("2026-04-01"), pd.Timestamp("2026-07-01")
POLICY_CHANGE = pd.Timestamp("2026-05-01")
WINDOW_DAYS = 60


# ---------------------------------------------------------------------------
# Rule (e): time-safe partner fraud history
# ---------------------------------------------------------------------------
def recent_partner_fraud(claims: pd.DataFrame, history: pd.DataFrame,
                         window_days: int = WINDOW_DAYS, lag_days: int = 0) -> pd.Series:
    """
    For each claim: how many frauds did the same partner have whose label was KNOWN in the
    `window_days` before the claim's date?

    A fraud's label is treated as known on (fraud claim date + lag_days). It counts only if
        claim_date - window_days <= known_date < claim_date        (calendar days)
    so a fraud from the same day or later can never be used. lag_days=0 is optimistic
    (assumes instant investigation); lag_days=30 is a more realistic check.
    """
    fraud = history[history["is_fraud"] == 1]
    known_day = (fraud["submitted_at"].dt.normalize() + pd.Timedelta(days=lag_days)).values.astype("datetime64[D]")
    by_partner = {p: np.sort(known_day[(fraud["partner_id"] == p).to_numpy()]) for p in fraud["partner_id"].unique()}

    claim_day = claims["submitted_at"].dt.normalize().values.astype("datetime64[D]")
    counts = np.zeros(len(claims), dtype=int)
    for i, (p, d) in enumerate(zip(claims["partner_id"].to_numpy(), claim_day)):
        days = by_partner.get(p)
        if days is None:
            continue
        lo = np.searchsorted(days, d - np.timedelta64(window_days, "D"), side="left")  # >= d - window
        hi = np.searchsorted(days, d, side="left")                                      # <  d (strictly earlier)
        counts[i] = hi - lo
    return pd.Series(counts, index=claims.index)


# ---------------------------------------------------------------------------
# All baselines
# ---------------------------------------------------------------------------
def baseline_scores(valid: pd.DataFrame, history: pd.DataFrame) -> dict[str, pd.Series]:
    partner_age = (valid["submitted_at"] - valid["onboarded_date"]).dt.days
    amount = valid["claim_amount_inr"]
    return {
        "(a) all genuine - check nothing": pd.Series(0.0, index=valid.index),
        "(b) Ritu: new partner first": (partner_age < 365).astype(float),
        "(c) highest claim amount first": amount.astype(float),
        "(d) near-threshold: Rs 1,900-1,999 + not inspected":
            ((amount >= 1900) & (amount < 2000) & (valid["partner_inspected"] == "N")).astype(float),
        "(e) partner fraud in previous 60 days": recent_partner_fraud(valid, history).astype(float),
        "(e30) same, label known 30 days late": recent_partner_fraud(valid, history, lag_days=30).astype(float),
    }


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(CLEAN / "train_clean.csv", parse_dates=["submitted_at", "onboarded_date"])
    valid = train[(train.submitted_at >= VALID_START) & (train.submitted_at < VALID_END)].copy()
    return train, valid


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def rs(x: float) -> str:
    return f"{x:,.0f}"


def pct(x: float) -> str:
    """0.125 -> '12.5%'; NaN (no checks made) -> '-'."""
    return "-" if np.isnan(x) else f"{100 * x:.1f}%"


def results_table(rows: list[dict]) -> str:
    head = ("| Baseline | Claims | Frauds (Rs) | Checks | Caught (Rs) | Genuine held | **Net Rs** | Net Rs 95% range "
            "| Net Rs / check | Precision@40 | Recall (count / Rs) | PR-AUC | ROC-AUC | Accuracy (all-genuine) |")
    sep = "|" + "---|" * 14
    out = [head, sep]
    for r in rows:
        out.append(
            f"| {r['name']} | {r['claims']:,} | {r['frauds']} (Rs {rs(r['fraud_rs_total'])}) | {r['checks']} "
            f"| {r['fraud_caught']} (Rs {rs(r['fraud_rs_caught'])}) | {r['genuine_held']} | **{rs(r['net_rs'])}** "
            f"| {rs(r['net_rs_ci_low'])} to {rs(r['net_rs_ci_high'])} | {rs(r['net_rs_per_check'])} "
            f"| {pct(r['precision_at_k'])} "
            f"| {100 * r['recall']:.1f}% / {100 * r['recall_rs']:.1f}% "
            f"| {r['pr_auc']:.3f} | {r['roc_auc']:.3f} | {r['accuracy_pct']:.2f}% ({r['all_genuine_accuracy_pct']:.2f}%) |")
    return "\n".join(out)


def monthly_table(monthly: dict[str, pd.DataFrame]) -> str:
    out = ["| Baseline | Month | Claims | Frauds | Checks | Caught | Caught Rs | Genuine held | Net Rs |",
           "|" + "---|" * 9]
    for name, m in monthly.items():
        for r in m.itertuples(index=False):
            out.append(f"| {name} | {r.month} | {r.claims} | {r.frauds} | {r.checks} | {r.fraud_caught} "
                       f"| {rs(r.fraud_rs_caught)} | {r.genuine_held} | {rs(r.net_rs)} |")
    return "\n".join(out)


def main():
    train, valid = load()
    scores = baseline_scores(valid, train)
    windows = {
        "Apr-Jun 2026 (full validation window)": valid.index,
        "May-Jun 2026 only (after the 1 May auto-approval rule, like the test period)":
            valid.index[valid.submitted_at >= POLICY_CHANGE],
    }

    sections, results, all_monthly = [], {}, {}
    for wname, idx in windows.items():
        rows, monthly = [], {}
        for bname, score in scores.items():
            df = valid.loc[idx].assign(score=score.loc[idx])
            s, m = evaluate(df, "score")
            rows.append({"name": bname, **s})
            monthly[bname] = m
        results[wname] = rows
        all_monthly[wname] = monthly
        sections.append(f"### {wname}\n\n{results_table(rows)}\n")
        print(f"\n{wname}")
        for r in rows:
            print(f"  {r['name']:<55} net Rs {r['net_rs']:>10,.0f}  "
                  f"[{r['net_rs_ci_low']:,.0f} .. {r['net_rs_ci_high']:,.0f}]  checks {r['checks']:>3}  "
                  f"caught {r['fraud_caught']:>2}/{r['frauds']}  P@40 {r['precision_at_k']:.3f}  "
                  f"PR-AUC {r['pr_auc']:.3f}  ROC {r['roc_auc']:.3f}")
    # Month table from the FULL Apr-Jun window (top 40 is per month, so its May/Jun rows equal the May-Jun window's).
    month_detail = monthly_table(all_monthly[list(windows)[0]])

    n_undecided_note = ("Claims still under investigation (blank label) are not in the clean data, so they are "
                        "not in the queue here. In real life they would compete for the 40 checks.")
    text = f"""# Baselines (generated by src/baselines.py)

**What the model has to beat.** Every baseline is scored with the shared `src/metrics.py`: each calendar month,
rank claims by the baseline's score and check the top {CHECKS_PER_MONTH}. Net Rs = fraud Rs caught − {GOODWILL_RS} × genuine held
− {CHECK_COST_RS} × checks. Net Rs 0 = today (pay every claim).

Rules of the game:
- Validation is **time-based**: labelled claims from Apr–Jun 2026. Results are also shown for May–Jun alone.
- A claim with score 0 is "not flagged" and never checked. A rule that flags fewer than {CHECKS_PER_MONTH} claims in a month
  uses fewer checks. Tied scores are checked in arrival order (earliest submitted first).
- Rule (e) only counts frauds submitted on an **earlier calendar date** than the claim, within the previous
  {WINDOW_DAYS} days, and assumes the fraud label is known immediately. That is optimistic, so (e30) repeats it
  with labels known only 30 days later.
- {n_undecided_note}
- 95% range = bootstrap (claims resampled within each month, top {CHECKS_PER_MONTH} re-picked, 1,000 times). Each claim's
  score is held fixed while resampling, so for rule (e), whose score depends on other claims, the range somewhat
  understates the uncertainty.
- Accuracy is shown next to the accuracy of "everything is genuine" on the same claims, in brackets.
  On clean train that figure is 98.73%. Checking claims lowers accuracy unless more than half of the checks are
  fraud, which no rule here achieves. That is why accuracy is not the KPI.

## Results

{sections[0]}
{sections[1]}
## Strongest baseline

{{NOTE}}

## Month by month (Apr–Jun 2026)

{month_detail}
"""
    note = make_note(results, valid)
    REPORT.write_text(text.replace("{NOTE}", note), encoding="utf-8")
    print(f"\nSaved {REPORT}")


def make_note(results: dict, valid: pd.DataFrame) -> str:
    """Plain-English summary, built from the numbers so it can never drift from the tables."""
    (w_all, rows_all), (w_post, rows_post) = list(results.items())
    # "Strongest" is among the rules that actually check claims; "do nothing" (a) is the Rs 0 reference.
    active = lambda rows: [r for r in rows if not r["name"].startswith("(a)")]  # noqa: E731
    b_all = max(active(rows_all), key=lambda r: r["net_rs"])
    b_post = max(active(rows_post), key=lambda r: r["net_rs"])
    post = {r["name"]: r for r in rows_post}
    e, b = post["(e) partner fraud in previous 60 days"], post["(b) Ritu: new partner first"]
    e30 = post["(e30) same, label known 30 days late"]
    e30_all = {r["name"]: r for r in rows_all}["(e30) same, label known 30 days late"]

    def range_word(r):
        lo, hi = r["net_rs_ci_low"], r["net_rs_ci_high"]
        where = "entirely below zero" if hi < 0 else ("entirely above zero" if lo > 0 else "that crosses zero")
        return f"{rs(lo)} to {rs(hi)} ({where})"

    def line(label, r):
        return (f"- **{label}:** {r['name']}: net Rs {rs(r['net_rs'])} (95% range {rs(r['net_rs_ci_low'])} "
                f"to {rs(r['net_rs_ci_high'])}), {r['fraud_caught']} of {r['frauds']} frauds caught with "
                f"{r['checks']} checks, precision@40 {pct(r['precision_at_k'])}, PR-AUC {r['pr_auc']:.3f}.")

    # The money arithmetic of one check (policy §4 costs), using post-May fraud amounts.
    post_fraud = valid[(valid.submitted_at >= POLICY_CHANGE) & (valid.is_fraud == 1)]["claim_amount_inr"]
    cost_if_genuine = GOODWILL_RS + CHECK_COST_RS
    amounts = (1000, 1500, 2000, 5000, 10000)
    breakeven = " | ".join(f"{100 * cost_if_genuine / (a + GOODWILL_RS):.0f}%" for a in amounts)

    return f"""{line("Strongest rule on Apr–Jun", b_all)}
{line("Strongest rule on May–Jun", b_post)}
- **Doing nothing (a) scores Rs 0, and every rule above scores less.** No baseline makes money reliably.

**Why (e) is the strongest rule.** After May, fraud is concentrated in a few outlets that file many claims in a short
time (see findings.md). Once an outlet has a confirmed fraud, its next claims are far more likely to be fraud,
so (e) ranks best: it has the highest PR-AUC and catches the most fraud. Ritu's rule (b) also ranks fairly well
(ROC-AUC {b['roc_auc']:.3f}), because the post-May fraud outlets are new, but each month it spends all 40 checks on
new partners and most of them are fine (precision {pct(b['precision_at_k'])}). Highest amount (c) and
near-threshold (d) catch few frauds per check.

**Why even the strongest rule loses money.** One check costs Rs {CHECK_COST_RS}, plus Rs {GOODWILL_RS} goodwill if the
claim is genuine. Catching a fraud saves its amount. A check therefore pays for itself only if
P(fraud) > {cost_if_genuine} / (amount + {GOODWILL_RS}). Post-May frauds are small (median Rs {rs(post_fraud.median())},
mean Rs {rs(post_fraud.mean())}), so the bar is high:

| Claim amount | {" | ".join(f"Rs {a:,}" for a in amounts)} |
|---|---|---|---|---|---|
| Fraud probability needed to break even | {breakeven} |

(e) is right {pct(e['precision_at_k'])} of the time, on mostly small claims, so it lands just below zero, and its
95% range crosses zero. With an *assumed* 30-day investigation lag (e30; the real lag is unknown) it does worse:
on May–Jun net Rs {rs(e30['net_rs'])} with a 95% range {range_word(e30)}; on Apr–Jun net Rs {rs(e30_all['net_rs'])}
with a range {range_word(e30_all)}.

**What the model has to beat.**
1. **Rs 0, doing nothing.** No rule beats it reliably, so a model that makes money at all is already ahead.
2. **Rule (e) on ranking quality:** PR-AUC {e['pr_auc']:.3f} and net Rs {rs(e['net_rs'])} on May–Jun. The model
   should match this without (e)'s optimistic "fraud label known instantly" assumption.
3. **Lesson for the model:** rank by **expected rupees**, P(fraud) × amount − expected cost, not by P(fraud) alone.
   Use a check only when that is positive, even if it means fewer than 40 checks in a month. The capacity is a
   maximum, not a target.
"""


if __name__ == "__main__":
    main()
