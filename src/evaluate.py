"""
Steps 6-7: the evidence reports.

Writes (all partner IDs masked as "Outlet X"):
  reports/evaluation.md      - does the model work, and how often is it wrong (monthly backtest Apr-Jun 2026)
  reports/outlets.md         - per-outlet view of post-May claims
  reports/policy_whatif.md   - money exposed under the Rs 2,000 auto-approval
  reports/expected_score.md  - what we expect predictions.csv to score, and why Aug-Sep should be weaker

Inputs: data/clean/backtest_predictions.csv (out-of-time scores written by src/train.py: each month scored by a model
trained only on claims before that month), train_clean, history_claims, test_clean, predictions.csv, models/model.pkl.
No test label exists or is used. Run after train.py and predict.py:  python src/evaluate.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import train as T
from clean import POLICY_CHANGE_DATE
from features import build_features
from masking import label_map, mask_text
from metrics import ALL_GENUINE_ACCURACY, CHECK_COST_RS, GOODWILL_RS, evaluate, pick_top_k

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
REPORTS = ROOT / "reports"
SMALL = 2000                      # auto-approval limit (policy §5)
N_BOOT = 1000


def rs(x: float) -> str:
    return f"{x:,.0f}"


def pct(x: float) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


def write(name: str, lines: list[str]) -> None:
    (REPORTS / name).write_text(mask_text("\n".join(lines)) + "\n", encoding="utf-8")
    print(f"Wrote reports/{name}")


# ---------------------------------------------------------------------------------------------------------------
def load_backtest() -> pd.DataFrame:
    """Labelled Apr-Jun 2026 claims with their out-of-time probability, expected rupees and check flags."""
    bt = pd.read_csv(CLEAN / "backtest_predictions.csv")
    train = pd.read_csv(CLEAN / "train_clean.csv", parse_dates=["submitted_at", "onboarded_date"])
    bt = bt.drop(columns=[c for c in bt.columns if c in train.columns and c != "claim_id"])  # keep the raw claim fields
    d = train.merge(bt, on="claim_id", how="inner", validate="one_to_one")
    assert len(d) == len(bt)
    d["ev"] = T.expected_rs(d["p"].to_numpy(), d["claim_amount_inr"])
    d["rule"] = pick_top_k(d.assign(score=d["ev"]))        # the check rule (expected rupees > 0, max 40 / month)
    d["top40"] = pick_top_k(d.assign(score=d["p"]))        # always use all 40 checks on the highest p
    d["outlet"] = d["partner_id"].map(label_map())
    d["new_outlet"] = (d["submitted_at"].dt.normalize() - d["onboarded_date"]).dt.days < 365
    d["small"] = d["claim_amount_inr"] < SMALL
    return d


def checks_summary(d: pd.DataFrame, flag: str) -> dict:
    y, c = d["is_fraud"].to_numpy() == 1, d[flag].to_numpy()
    amt = d["claim_amount_inr"].to_numpy()
    caught, held = c & y, c & ~y
    return dict(checks=int(c.sum()), caught=int(caught.sum()), caught_rs=float(amt[caught].sum()),
                held=int(held.sum()), frauds=int(y.sum()), fraud_rs=float(amt[y].sum()),
                precision=caught.sum() / c.sum() if c.sum() else np.nan,
                recall=caught.sum() / y.sum() if y.sum() else np.nan,
                recall_rs=amt[caught].sum() / amt[y].sum() if y.sum() else np.nan,
                net=float(amt[caught].sum() - GOODWILL_RS * held.sum() - CHECK_COST_RS * c.sum()))


def calibration_rows(y: np.ndarray, p: np.ndarray) -> list[str]:
    edges = [0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 1.0]
    labels = ["< 0.5%", "0.5-1%", "1-2%", "2-5%", "5-10%", "10-20%", "20%+"]
    b = pd.cut(p, edges, labels=labels, right=False, include_lowest=True)
    out = ["| Model's fraud chance | Claims | Average predicted | Actually fraud | Frauds | Frauds expected (Σp) |",
           "|---|---|---|---|---|---|"]
    df = pd.DataFrame({"b": b, "y": y, "p": p})
    for lab in labels:
        g = df[df["b"] == lab]
        if len(g):
            out.append(f"| {lab} | {len(g):,} | {g['p'].mean():.1%} | {g['y'].mean():.1%} | {int(g['y'].sum())} "
                       f"| {g['p'].sum():.1f} |")
    out.append(f"| **All** | {len(df):,} | {p.mean():.2%} | {y.mean():.2%} | {int(y.sum())} | {p.sum():.1f} |")
    return out


# ---------------------------------------------------------------------------------------------------------------
def evaluation_report(d: pd.DataFrame) -> None:
    months = sorted(d["month"].unique())
    pooled, _ = evaluate(d.assign(score=d["ev"]), n_boot=N_BOOT)
    r, t40 = checks_summary(d, "rule"), checks_summary(d, "top40")
    by_m = {m: (evaluate(g.assign(score=g["ev"]), n_boot=N_BOOT)[0], g) for m, g in d.groupby("month")}
    for m, (s_m, g) in by_m.items():          # ranking quality is judged on the probability itself
        s_m["pr_auc"] = average_precision_score(g["is_fraud"], g["p"])
    pooled["pr_auc"] = average_precision_score(d["is_fraud"], d["p"])
    apr = by_m[months[0]][0]
    acc = 100 * ((d["rule"] & (d["is_fraud"] == 1)) | (~d["rule"] & (d["is_fraud"] == 0))).mean()
    _miss = d[(d["is_fraud"] == 1) & ~d["rule"]]
    n_norec = int((_miss["p_past_frauds"] == 0).sum())
    _known_hi = _miss[(_miss["p_past_frauds"] > 0) & (_miss["p"] >= 0.05)]
    n_small = len(_known_hi)
    n_small_u2k = int((_known_hi["claim_amount_inr"] < SMALL).sum())

    L = ["# Evidence report: does the fraud model work?\n",
         "*Based on a monthly backtest: for April, May and June 2026, the model was trained only on claims from "
         "before that month and then scored that month's claims, exactly as it would have run live. "
         f"{len(d):,} claims, {int(d['is_fraud'].sum())} confirmed frauds.*\n",
         "## Summary (5 lines)\n",
         "1. **What it does:** gives every claim a chance of being fraud, and recommends a check only when the "
         "expected saving beats the cost of checking (Rs 260 per check plus Rs 380 goodwill if the claim is genuine).",
         f"2. **Money:** over Apr-Jun 2026 it would have saved **Rs {rs(pooled['net_rs'])}** net, after all costs "
         f"(95% range Rs {rs(pooled['net_rs_ci_low'])} to Rs {rs(pooled['net_rs_ci_high'])} - the range includes losing "
         f"money), using {r['checks']} checks out of 120 available.",
         f"3. **How often it is wrong:** {r['held']} of its {r['checks']} checks ({pct(r['held'] / r['checks'])}) "
         f"were genuine claims, and it missed {r['frauds'] - r['caught']} of {r['frauds']} frauds "
         f"({pct(1 - r['recall'])}): {n_norec} were at outlets with no confirmed fraud yet (including all 14 in May, the "
         f"first month of the new pattern) and {n_small} were at known outlets but mostly small claims ({n_small_u2k} "
         "of them under Rs 2,000), where a check would cost more than it was expected to save.",
         f"4. **Compared with today:** doing nothing saves Rs 0; a simple \"outlet had a fraud in the last 60 days\" rule, using "
         f"only labels known at the start of each month, would have lost Rs {rs(-sum(T.evaluate(g.assign(score=T.recent_partner_fraud(g, _labels_before(g)).astype(float)), n_boot=0)[0]['net_rs'] for _, g in d.groupby('month')))}.",
         f"5. **Caution:** this rests on {int(d['is_fraud'].sum())} frauds; April's gain rests on just "
         f"{apr['fraud_caught']} caught claims, and June's calibration was adjusted after looking at June "
         "(see weaknesses).\n"]

    # ---- monthly table ----
    L.append("## 1. Month by month\n")
    L.append("| Month | Claims | Frauds (Rs) | Checks | Frauds caught (Rs) | Genuine held | Net Rs | 95% range | PR-AUC |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for m in months:
        s, g = by_m[m]
        L.append(f"| {pd.Period(m).strftime('%b %Y')} | {len(g):,} | {s['frauds']} (Rs {rs(s['fraud_rs_total'])}) | {s['checks']} "
                 f"| {s['fraud_caught']} (Rs {rs(s['fraud_rs_caught'])}) | {s['genuine_held']} | **{rs(s['net_rs'])}** "
                 f"| {rs(s['net_rs_ci_low'])} to {rs(s['net_rs_ci_high'])} | {s['pr_auc']:.3f} |")
    L.append(f"| **Total** | {len(d):,} | {pooled['frauds']} (Rs {rs(pooled['fraud_rs_total'])}) | {pooled['checks']} "
             f"| {pooled['fraud_caught']} (Rs {rs(pooled['fraud_rs_caught'])}) | {pooled['genuine_held']} "
             f"| **{rs(pooled['net_rs'])}** | {rs(pooled['net_rs_ci_low'])} to {rs(pooled['net_rs_ci_high'])} "
             f"| {pooled['pr_auc']:.3f} |")
    apr_caught = d[(d["month"] == months[0]) & d["rule"] & (d["is_fraud"] == 1)]
    L.append(f"\n- **April's gain rests on {len(apr_caught)} claims:** two caught frauds worth Rs "
             f"{rs(apr_caught['claim_amount_inr'].sum())} together (Rs "
             f"{' and Rs '.join(rs(x) for x in sorted(apr_caught['claim_amount_inr'], reverse=True))}). If the larger one "
             f"had been genuine, April would have been Rs {rs(apr['net_rs'] - apr_caught['claim_amount_inr'].max() - GOODWILL_RS)} "
             "instead.")
    L.append("- **May lost money:** the May model was trained before the 1 May rule change and had never seen the new "
             "kind of fraud, so it ranked May's claims worse than random (PR-AUC near zero) and missed all 14 frauds.")
    L.append("- **June** is the most test-like month (its model has seen post-May claims). Its calibration was "
             "adjusted after seeing June's results (May left out of calibration), so June's money figure is optimistic.\n")

    # ---- rule vs top 40 ----
    L.append("## 2. Check rule vs \"always check the top 40\"\n")
    L.append("| Way of choosing checks | Checks | Frauds caught (Rs) | Genuine held | Precision | Recall (count / Rs) | Net Rs |")
    L.append("|---|---|---|---|---|---|---|")
    for name, x in [("Check rule (expected rupees > 0)", r), ("Top 40 per month by fraud chance", t40)]:
        L.append(f"| {name} | {x['checks']} | {x['caught']} (Rs {rs(x['caught_rs'])}) | {x['held']} | {pct(x['precision'])} "
                 f"| {pct(x['recall'])} / {pct(x['recall_rs'])} | **{rs(x['net'])}** |")
    L.append(f"\nUsing all 40 checks catches {t40['caught'] - r['caught']} more frauds (worth Rs "
             f"{rs(t40['caught_rs'] - r['caught_rs'])} together) but holds {t40['held'] - r['held']} more genuine "
             f"customers at Rs {GOODWILL_RS + CHECK_COST_RS} each (Rs {GOODWILL_RS} goodwill + Rs {CHECK_COST_RS} check), "
             "so it loses money. The check rule spends checks only where the rupees justify it.\n")

    # ---- error analysis ----
    L.append("## 3. Error analysis: what does it miss, and what does it wrongly flag?\n")
    f = d[d["is_fraud"] == 1]
    miss = f[~f["rule"]]
    no_rec = miss[miss["p_past_frauds"] == 0]
    known = miss[miss["p_past_frauds"] > 0]
    known_hi = known[known["p"] >= 0.05]
    may_miss = miss[miss["month"] == months[1]]
    jun_f = f[(f["month"] == months[2]) & f["outlet"].isin(may_miss["outlet"].unique())]
    jun_fr, jun_caught = len(jun_f), int(jun_f["rule"].sum())
    jun_hit = sorted(jun_f.loc[jun_f["rule"], "outlet"].unique())
    jun_missed_all = sorted(set(jun_f["outlet"]) - set(jun_hit))
    jun_none = sorted(set(may_miss["outlet"]) - set(jun_f["outlet"]))
    L.append(f"**Missed frauds ({len(miss)} of {len(f)}, under the check rule)**\n")
    L.append(f"- **No fraud record yet ({len(no_rec)}):** the outlet had no confirmed fraud before the label cutoff, so "
             f"the model had nothing to go on. {len(may_miss)} of these are May's frauds: all from outlets that were new "
             f"(onboarded within a year: {int(may_miss['new_outlet'].sum())} of {len(may_miss)}), all auto-approved "
             f"({int(may_miss['auto_approved'].sum())}), {int((may_miss['claim_amount_inr'] >= 1900).sum())} of them at "
             f"Rs 1,900-1,999. Outlets: {', '.join(sorted(may_miss['outlet'].unique()))}. In June, once their May frauds "
             f"were on record, {len(jun_hit)} of these {may_miss['outlet'].nunique()} outlets "
             f"({', '.join(jun_hit) if jun_hit else 'none'}) had June frauds caught ({jun_caught} of their {jun_fr} June "
             f"frauds); {', '.join(jun_missed_all) if jun_missed_all else 'no outlet'} had June frauds but none caught; "
             f"{', '.join(jun_none) if jun_none else 'none'} filed no fraud in June.")
    L.append(f"- **Known outlet, scored high, but the claim was too small to justify a check ({len(known_hi)}):** "
             f"fraud chance 5% or more, median amount Rs {rs(known_hi['claim_amount_inr'].median()) if len(known_hi) else '-'}. "
             "At that size a check costs more than it is expected to save, so the rule skips it by design. "
             f"{int(known_hi['top40'].sum())} of them would be caught by \"top 40\".")
    L.append(f"- **Known outlet, low score ({len(known) - len(known_hi)}):** outlet had a fraud record but this claim "
             "looked ordinary.")
    one_off = miss[(miss["month"] == months[0]) & (miss["p_past_frauds"] == 0)]
    L.append(f"- In April, {len(one_off)} missed frauds were one-offs at outlets with no fraud record "
             f"({one_off['outlet'].nunique()} different outlets), amounts Rs {rs(one_off['claim_amount_inr'].min())} to "
             f"Rs {rs(one_off['claim_amount_inr'].max())}.\n")
    fa = d[d["rule"] & (d["is_fraud"] == 0)]
    fa_rec, fa_big = fa[fa["p_past_frauds"] > 0], fa[fa["claim_amount_inr"] >= 5000]
    L.append(f"**False alarms ({len(fa)} genuine claims checked under the check rule)**\n")
    L.append(f"- {len(fa_rec)} were at outlets with a confirmed fraud record (outlets: "
             f"{', '.join(sorted(fa_rec['outlet'].unique()))}): the model leans on outlet history, so a genuine claim "
             "from a known offender gets checked.")
    L.append(f"- {len(fa_big)} were large claims (Rs 5,000 or more; mostly "
             f"{fa_big['family'].mode().iat[0] if len(fa_big) else '-'}): a big amount makes even a modest fraud "
             "chance worth checking.")
    L.append(f"- By month: " + ", ".join(f"{pd.Period(m).strftime('%b')} {int((fa['month'] == m).sum())}" for m in months)
             + ". Most false alarms are in April-May, when the model still followed the old pattern.")
    t40fa = d[d["top40"] & (d["is_fraud"] == 0)]
    L.append(f"- Under \"top 40\" there are {len(t40fa)} false alarms; {int((t40fa['p_past_frauds'] > 0).sum())} of "
             f"them at outlets with a fraud record, {int(t40fa['small'].sum())} under Rs 2,000.\n")

    # ---- segments ----
    L.append("## 4. Segments\n")
    clean_outlets = set(d.groupby("partner_id")["is_fraud"].sum().pipe(lambda s: s[s == 0]).index)
    d["clean_outlet"] = d["partner_id"].isin(clean_outlets)
    segs = [("Claim under Rs 2,000", d["small"]), ("Claim Rs 2,000 or more", ~d["small"]),
            ("New outlet (< 1 year)", d["new_outlet"]), ("Old outlet", ~d["new_outlet"])]
    segs += [(f"Partner type: {t}", d["partner_type"] == t) for t in sorted(d["partner_type"].unique())]
    L.append("| Segment | Claims | Frauds | Rule: checks / caught / false alarms | Rule precision | Rule recall "
             "| Top 40: checks / caught / false alarms |")
    L.append("|---|---|---|---|---|---|---|")
    for name, m in segs:
        g = d[m.to_numpy()]
        a, b = checks_summary(g, "rule"), checks_summary(g, "top40")
        L.append(f"| {name} | {len(g):,} | {a['frauds']} | {a['checks']} / {a['caught']} / {a['held']} "
                 f"| {pct(a['precision'])} | {pct(a['recall'])} | {b['checks']} / {b['caught']} / {b['held']} |")
    L.append("")
    L.append("**False alarms on clean outlets** (outlets with no fraud at all in Apr-Jun):\n")
    L.append("| Outlets | Outlets (count) | Claims | Checked by rule | Checked by top 40 |")
    L.append("|---|---|---|---|---|")
    for name, m in [("New and clean", d["new_outlet"] & d["clean_outlet"]), ("Old and clean", ~d["new_outlet"] & d["clean_outlet"])]:
        g = d[m.to_numpy()]
        L.append(f"| {name} | {g['partner_id'].nunique()} | {len(g):,} | {int(g['rule'].sum())} "
                 f"({pct(g['rule'].mean())}) | {int(g['top40'].sum())} ({pct(g['top40'].mean())}) |")
    L.append("\nThe model has no partner-age input, and clean new outlets are not checked more often than clean old "
             "ones - Ritu's worry about new partners is not built into it.\n")

    # ---- calibration & accuracy ----
    L.append("## 5. Are the fraud chances honest? (calibration)\n")
    L.append("If the model says 10%, about 10 in 100 such claims should be fraud.\n")
    L += calibration_rows(d["is_fraud"].to_numpy(int), d["p"].to_numpy())
    L.append(f"\nAcross all 2,136 claims the model expected {d['p'].sum():.1f} frauds and there were "
             f"{int(d['is_fraud'].sum())}: it under-predicts overall, mainly because May's frauds were invisible to it. "
             "Within the higher buckets the rates are rough (few claims each).\n")
    L.append("## 6. Accuracy (shown only because it was asked for)\n")
    L.append(f"Treating \"checked\" as \"predicted fraud\", accuracy is **{acc:.2f}%**. Calling every claim genuine "
             f"scores {100 * (1 - d['is_fraud'].mean()):.2f}% on these months and {ALL_GENUINE_ACCURACY}% on all "
             "training data. Accuracy cannot tell a useful model from doing nothing, which is why we judge it in "
             "rupees.\n")

    # ---- weaknesses ----
    L.append("## 7. Known weaknesses\n")
    L.append(f"- **Few frauds:** {int(d['is_fraud'].sum())} in the backtest (22 in June). Every figure is a range, "
             "not a promise.")
    L.append("- **New fraud patterns are invisible at first:** it missed every May fraud. It learns about an outlet only "
             "after that outlet's frauds are confirmed.")
    L.append("- **Depends on fresh investigation results:** with labels frozen at 1 Jul, August and September will be "
             "weaker than July (see expected_score.md).")
    L.append("- **June's money figure is optimistic:** the calibration change (leave May out) was chosen after looking "
             "at June. Ranking quality (PR-AUC) is not affected by that change.")
    L.append("- **Small frauds are skipped on purpose:** under Rs ~1,500 a check rarely pays at Rs 260 + Rs 380.")
    L.append("- **Labels can be noisy:** old Zoho records stored undecided cases as genuine.")
    write("evaluation.md", L)


def _labels_before(g: pd.DataFrame) -> pd.DataFrame:
    """Labelled train claims submitted before the month of g starts (rule (e) with frozen labels)."""
    start = g["submitted_at"].min().to_period("M").start_time
    train = pd.read_csv(CLEAN / "train_clean.csv", parse_dates=["submitted_at"])
    return train[train["submitted_at"] < start]


# ---------------------------------------------------------------------------------------------------------------
def outlets_report(d: pd.DataFrame, test_scored: pd.DataFrame) -> None:
    train = pd.read_csv(CLEAN / "train_clean.csv", parse_dates=["submitted_at"])
    post = train[train["submitted_at"] >= POLICY_CHANGE_DATE].merge(d[["claim_id", "p"]], on="claim_id", how="left")
    assert post["p"].notna().all()
    post["small"] = post["claim_amount_inr"] < SMALL
    post["near"] = post["claim_amount_inr"].between(1900, 1999.99)
    post["fraud_rs"] = np.where(post["is_fraud"] == 1, post["claim_amount_inr"], 0.0)
    g = post.groupby("partner_id").agg(claims=("claim_id", "size"), small_share=("small", "mean"),
                                       near_share=("near", "mean"), frauds=("is_fraud", "sum"),
                                       fraud_rs=("fraud_rs", "sum"), avg_score=("p", "mean"))
    t = test_scored.groupby("partner_id").agg(test_claims=("claim_id", "size"), test_avg=("score", "mean"),
                                              test_near=("claim_amount_inr", lambda a: a.between(1900, 1999.99).mean()))
    g = g.join(t, how="outer").fillna({"claims": 0, "frauds": 0, "fraud_rs": 0, "test_claims": 0})
    g["outlet"] = g.index.map(label_map())
    total_rs, total_claims = post["fraud_rs"].sum(), len(post)
    top = g.sort_values(["fraud_rs", "claims"], ascending=False).head(10)
    share = top["fraud_rs"].sum() / total_rs
    n_fraud_outlets = int((g["frauds"] > 0).sum())
    pt = train[train["submitted_at"] >= POLICY_CHANGE_DATE].assign(onboarded_date=lambda x: pd.to_datetime(x["onboarded_date"]))
    new_rows = (pt["submitted_at"].dt.normalize() - pt["onboarded_date"]).dt.days < 365
    n_new = pt.loc[new_rows, "partner_id"].nunique()
    n_new_fraud = pt.loc[new_rows & (pt["is_fraud"] == 1), "partner_id"].nunique()
    n_old = pt.loc[~new_rows, "partner_id"].nunique()
    n_old_fraud = pt.loc[~new_rows & (pt["is_fraud"] == 1), "partner_id"].nunique()
    n_fraud_new = n_new_fraud

    L = ["# Outlet view: who is behind post-May fraud? (masked)\n",
         f"Labelled claims from 1 May to 30 Jun 2026: {total_claims:,} claims from {int((g['claims'] > 0).sum())} outlets, "
         f"{int(post['is_fraud'].sum())} confirmed frauds worth Rs {rs(total_rs)}. Outlet names are masked (Outlet A, B ...); "
         "the key is kept privately by the data team.\n",
         f"**{n_fraud_outlets} outlets account for every confirmed post-May fraud. The top 10 by fraud rupees explain "
         f"{pct(share)} of post-May fraud Rs** while filing {pct(top['claims'].sum() / total_claims)} of post-May claims"
         + (" (there are exactly 10 fraud outlets, so the top 10 is all of them).\n" if n_fraud_outlets == 10 else ".\n"),
         "## Top 10 outlets by post-May fraud rupees\n",
         "| Outlet | Claims (May-Jun) | Share under Rs 2,000 | Share at Rs 1,900-1,999 | Confirmed frauds | Fraud Rs "
         "| Avg model score (May-Jun) | Claims Jul-Sep | Avg model score Jul-Sep |",
         "|---|---|---|---|---|---|---|---|---|"]
    for _, r in top.iterrows():
        L.append(f"| {r['outlet']} | {int(r['claims'])} | {pct(r['small_share'])} | {pct(r['near_share'])} | {int(r['frauds'])} "
                 f"| {rs(r['fraud_rs'])} | {pct(r['avg_score'])} | {int(r['test_claims'])} | {pct(r['test_avg'])} |")
    rest = g[(g["claims"] > 0) & ~g.index.isin(top.index)]
    L.append(f"| All other outlets ({len(rest)}) | {int(rest['claims'].sum()):,} | "
             f"{pct((post[~post['partner_id'].isin(top.index)]['small']).mean())} | "
             f"{pct((post[~post['partner_id'].isin(top.index)]['near']).mean())} | {int(rest['frauds'].sum())} "
             f"| {rs(rest['fraud_rs'].sum())} | {pct(post[~post['partner_id'].isin(top.index)]['p'].mean())} | "
             f"{int(rest['test_claims'].sum()):,} | {pct(test_scored[~test_scored['partner_id'].isin(top.index)]['score'].mean())} |")
    L.append("\n*Model score for May-Jun = out-of-time backtest score (May was scored by a model that had never seen "
             "the new pattern, which is why the May-Jun average is low even for outlets with many frauds). Jul-Sep score "
             "= predictions.csv.*\n")
    fraud_out = g[g["frauds"] > 0]
    L.append("## What it tells us\n")
    L.append(f"- **Concentrated:** {n_fraud_outlets} outlets out of {int((g['claims'] > 0).sum())} active after May. "
             "Among confirmed frauds, this is a small, named list (in the private key), not a problem spread across the "
             "network. (Undetected fraud elsewhere cannot be ruled out.)")
    L.append(f"- **New outlets: a real risk marker, but a blanket rule would mostly hit honest partners.** "
             f"{n_fraud_new} of the {n_fraud_outlets} fraud outlets were new (onboarded within a year): {n_new_fraud} of "
             f"{n_new} new outlets ({pct(n_new_fraud / n_new)}) had a confirmed fraud after May, vs {n_old_fraud} of "
             f"{n_old} older outlets ({pct(n_old_fraud / n_old)}). So Ritu is right that newness matters after May - but "
             f"{n_new - n_new_fraud} of the {n_new} new outlets had no fraud, so checking all new partners would mostly "
             "hold honest ones. Targeting the outlets with a fraud record and the near-Rs-2,000 pattern is sharper.")
    L.append(f"- **Same fingerprint:** the fraud outlets file mostly small claims (median share under Rs 2,000: "
             f"{pct(fraud_out['small_share'].median())} vs {pct(g.loc[(g['frauds'] == 0) & (g['claims'] > 0), 'small_share'].median())} "
             f"for outlets with no fraud) and many at Rs 1,900-1,999 (median {pct(fraud_out['near_share'].median())} vs "
             f"{pct(g.loc[(g['frauds'] == 0) & (g['claims'] > 0), 'near_share'].median())}).")
    L.append(f"- **Still active:** the top-10 outlets filed {int(top['test_claims'].sum())} claims in Jul-Sep 2026, "
             f"with an average model score of {pct((top['test_avg'] * top['test_claims']).sum() / max(top['test_claims'].sum(), 1))} "
             f"vs {pct(test_scored['score'].mean())} for all test claims.")
    repeat = fraud_out[fraud_out["frauds"] >= 2]
    single = fraud_out[fraud_out["frauds"] == 1]
    L.append(f"- **Suggested action for Ritu:** review by name (key held by the data team) the {len(repeat)} outlets "
             f"with 2 or more confirmed post-May frauds ({', '.join(sorted(repeat['outlet']))}), and put their claims "
             "through an independent check (not the outlet's own inspection), rather than a blanket rule on all new "
             f"partners. The evidence is weaker for the {len(single)} outlets with a single fraud "
             f"({', '.join(sorted(single['outlet']))}); watch them rather than act.")
    write("outlets.md", L)


# ---------------------------------------------------------------------------------------------------------------
def policy_report(test: pd.DataFrame) -> None:
    train = pd.read_csv(CLEAN / "train_clean.csv", parse_dates=["submitted_at"])
    train["period"] = np.where(train["submitted_at"] >= POLICY_CHANGE_DATE, "post", "pre")
    post = train[train["period"] == "post"].copy()
    post["month"] = post["submitted_at"].dt.to_period("M")
    post["auto"] = post["claim_amount_inr"] < SMALL
    post["fraud_rs"] = np.where(post["is_fraud"] == 1, post["claim_amount_inr"], 0.0)
    pre_f = train[(train["period"] == "pre") & (train["is_fraud"] == 1)]
    pre_fr, pre_insp = len(pre_f), int((pre_f["partner_inspected"] == "Y").sum())

    L = ["# Policy what-if: money exposed under the Rs 2,000 auto-approval\n",
         "Since 1 May 2026, claims under Rs 2,000 are approved without inspection (policy §5). This page measures "
         "**exposure**: how many claims and how much confirmed fraud sit in the auto-approved zone. It does **not** "
         "claim that inspection would have caught them: before May the inspection was signed off by the same partner "
         "who files the claim, so a dishonest outlet could pass its own inspection (before May, "
         f"{pre_insp} of {pre_fr} confirmed frauds were marked as partner-inspected). Any fix needs an independent check.\n",
         "## Post-May fraud by month\n",
         "| Month | Claims | Auto-approved claims (< Rs 2,000) | Confirmed frauds | Fraud Rs | Frauds auto-approved "
         "| Fraud Rs auto-approved |",
         "|---|---|---|---|---|---|---|"]
    for m, g in post.groupby("month"):
        fa = g[(g["is_fraud"] == 1) & g["auto"]]
        L.append(f"| {m.strftime('%b %Y')} | {len(g):,} | {int(g['auto'].sum()):,} ({pct(g['auto'].mean())}) | {int(g['is_fraud'].sum())} "
                 f"| {rs(g['fraud_rs'].sum())} | {len(fa)} | {rs(fa['claim_amount_inr'].sum())} "
                 f"({pct(fa['claim_amount_inr'].sum() / g['fraud_rs'].sum())}) |")
    fa = post[(post["is_fraud"] == 1) & post["auto"]]
    L.append(f"| **May-Jun** | {len(post):,} | {int(post['auto'].sum()):,} ({pct(post['auto'].mean())}) "
             f"| {int(post['is_fraud'].sum())} | {rs(post['fraud_rs'].sum())} | {len(fa)} | {rs(fa['claim_amount_inr'].sum())} "
             f"({pct(fa['claim_amount_inr'].sum() / post['fraud_rs'].sum())}) |")
    L.append("\n## Claims just under the limit\n")
    L.append("| Amount band | Period | Claims | Share of claims | Confirmed frauds | Fraud rate | Fraud Rs | Rs claimed |")
    L.append("|---|---|---|---|---|---|---|---|")
    for lo, hi in [(1900, 2000), (1500, 2000)]:
        for per, g in [("Before 1 May 2026 (inspection required)", train[train["period"] == "pre"]), ("May-Jun 2026", post)]:
            b = g[(g["claim_amount_inr"] >= lo) & (g["claim_amount_inr"] < hi)]
            L.append(f"| Rs {lo:,}-{hi - 1:,} | {per} | {len(b):,} | {pct(len(b) / len(g))} | {int(b['is_fraud'].sum())} "
                     f"| {pct(b['is_fraud'].mean())} | {rs(b.loc[b['is_fraud'] == 1, 'claim_amount_inr'].sum())} "
                     f"| {rs(b['claim_amount_inr'].sum())} |")
        bt = test[(test["claim_amount_inr"] >= lo) & (test["claim_amount_inr"] < hi)]
        L.append(f"| Rs {lo:,}-{hi - 1:,} | Jul-Sep 2026 (no labels yet) | {len(bt):,} | {pct(len(bt) / len(test))} | - | - "
                 f"| - | {rs(bt['claim_amount_inr'].sum())} |")
    near = post[(post["claim_amount_inr"] >= 1900) & (post["claim_amount_inr"] < 2000)]
    L.append("\n## Reading it carefully\n")
    L.append(f"- In May-Jun, {pct(fa['claim_amount_inr'].sum() / post['fraud_rs'].sum())} of confirmed fraud rupees "
             f"were in auto-approved claims. The Rs 1,900-1,999 band alone held {int(near['is_fraud'].sum())} frauds "
             f"(fraud rate {pct(near['is_fraud'].mean())} vs {pct(post['is_fraud'].mean())} for all post-May claims).")
    L.append("- The amounts are small per claim. The exposure is a pattern (outlets steering claims just under the "
             "limit), not a large rupee figure: the whole post-May confirmed fraud is Rs "
             f"{rs(post['fraud_rs'].sum())} over two months.")
    L.append("- Options to discuss, without assuming they work: lower the limit or add a random independent audit of "
             "auto-approved claims at outlets with a high share near Rs 2,000. Raising inspection alone does not help "
             "if the outlet inspects itself.")
    write("policy_whatif.md", L)


# ---------------------------------------------------------------------------------------------------------------
def expected_score_report(d: pd.DataFrame, test_scored: pd.DataFrame, bundle: dict) -> None:
    rng = np.random.default_rng(42)
    rows = []
    for m, g in d.groupby("month"):
        y, p = g["is_fraud"].to_numpy(), g["p"].to_numpy()
        boots_pr, boots_roc = [], []
        for _ in range(N_BOOT):
            j = rng.integers(0, len(g), len(g))
            if 0 < y[j].sum() < len(j):
                boots_pr.append(average_precision_score(y[j], p[j]))
                boots_roc.append(roc_auc_score(y[j], p[j]))
        rows.append((m, len(g), int(y.sum()), average_precision_score(y, p), np.percentile(boots_pr, [2.5, 97.5]),
                     roc_auc_score(y, p), np.percentile(boots_roc, [2.5, 97.5])))

    # Label staleness on June: same June model, label features built with older cutoffs (as in Aug / Sep).
    train, history = T.load()
    jun = pd.Timestamp("2026-06-01")
    tr, X_tr, va, _ = T.fold_data(train, history, jun, jun + pd.DateOffset(months=1))
    b = T.fit_model("lr", bundle["features"], X_tr, tr["is_fraud"].to_numpy(int), tr["submitted_at"],
                    T.post_may_weight(tr, bundle["post_may_weight"]), jun, "oot_monthly", T.CALIBRATION_EXCLUDE)
    stale, pooled_p = [], []
    for lag in [0, 30, 60]:
        Xs = build_features(va, history, jun - pd.Timedelta(days=lag))
        ps = T.predict_proba(b, Xs)
        pooled_p.append(ps)
        stale.append((lag, average_precision_score(va["is_fraud"], ps), roc_auc_score(va["is_fraud"], ps)))
    # Stand-in for a whole Jul-Sep test set: June's claims three times, at 0 / 30 / 60 days label age, pooled.
    yv = va["is_fraud"].to_numpy()
    yy, pp = np.tile(yv, 3), np.concatenate(pooled_p)
    pool_pr, pool_roc = average_precision_score(yy, pp), roc_auc_score(yy, pp)
    bp, br = [], []
    for _ in range(N_BOOT):
        j = rng.integers(0, len(yv), len(yv))          # resample June claims, keep all three ages of each
        jj = np.concatenate([j, j + len(yv), j + 2 * len(yv)])
        if 0 < yy[jj].sum() < len(jj):
            bp.append(average_precision_score(yy[jj], pp[jj]))
            br.append(roc_auc_score(yy[jj], pp[jj]))
    pool_pr_r, pool_roc_r = np.percentile(bp, [2.5, 97.5]), np.percentile(br, [2.5, 97.5])

    month = pd.to_datetime(test_scored["submitted_at"]).dt.to_period("M")
    post_rate = train.loc[train["submitted_at"] >= POLICY_CHANGE_DATE, "is_fraud"].mean()
    L = ["# What we expect predictions.csv to score\n",
         "`predictions.csv` holds a calibrated fraud probability for each of the 2,252 test claims (Jul-Sep 2026). "
         "There are no test labels, so this is an estimate from the monthly backtest.\n",
         "## Backtest ranking quality (each month scored by a model trained only on earlier claims)\n",
         "| Month | Claims | Frauds | PR-AUC (95% range) | ROC-AUC (95% range) |", "|---|---|---|---|---|"]
    for m, n, f, pr, prr, roc, rocr in rows:
        L.append(f"| {pd.Period(m).strftime('%b %Y')} | {n} | {f} | {pr:.3f} ({prr[0]:.3f} to {prr[1]:.3f}) | {roc:.3f} "
                 f"({rocr[0]:.3f} to {rocr[1]:.3f}) |")
    L.append(f"\nFraud base rate (what a random ranking scores on PR-AUC): about {post_rate:.3f} after May.\n")
    L.append("## Labels frozen at 1 Jul: why August and September should score lower\n")
    L.append("Test claims can only use fraud labels up to 30 Jun 2026. A July claim's label information is 0-1 month "
             "old; a September claim's is 2-3 months old. We replayed June with its label information made older:\n")
    L.append("| Label information age (June claims) | Similar to | PR-AUC | ROC-AUC |")
    L.append("|---|---|---|---|")
    for lag, pr, roc in stale:
        L.append(f"| {'fresh (cutoff 1 Jun)' if lag == 0 else f'{lag} days older'} | "
                 f"{['July', 'August', 'September'][lag // 30]} | {pr:.3f} | {roc:.3f} |")
    L.append("\nThe model's strongest signal is \"this outlet had confirmed fraud recently\". As labels age, outlets "
             "that start cheating after June are invisible to it, so the ranking weakens month by month. Caveat: "
             "ageing June's labels by 30-60 days moves the cutoff back across the start of the new pattern (May), so "
             "this replay may exaggerate the drop; the real Aug-Sep decline depends on whether new outlets start "
             "cheating after June.\n")
    L.append("## Expected frauds in the test set\n")
    L.append(f"Sum of calibrated probabilities = **{test_scored['score'].sum():.1f} expected frauds** out of 2,252 "
             f"({pct(test_scored['score'].mean())}); by month: "
             + ", ".join(f"{k.strftime('%b')} {v:.1f}" for k, v in test_scored.groupby(month)["score"].sum().items())
             + f". For comparison, the May-Jun fraud rate ({post_rate:.2%}) would give about {post_rate * len(test_scored):.0f}. "
             "So the saved model expects about 60% more fraud than the recent rate implies: its calibration curve "
             "(chosen after looking at June, May left out) may be over-confident on test, or test fraud may really be "
             "higher. Treat it as a rough level, not a count. (In the Apr-Jun backtest the models expected fewer frauds "
             "than happened, mainly because May's new outlets were invisible to them.)\n")
    L.append("## What to write as the expected score\n")
    L.append(f"A stand-in for the whole test set - June's claims scored three times, with label information 0, 30 and "
             f"60 days old, pooled - gives **PR-AUC {pool_pr:.2f}** (95% range {pool_pr_r[0]:.2f}-{pool_pr_r[1]:.2f}) and "
             f"**ROC-AUC {pool_roc:.2f}** ({pool_roc_r[0]:.2f}-{pool_roc_r[1]:.2f}).\n")
    L.append(f"- **PR-AUC:** expect about **{pool_pr:.2f}** overall (month by month from about {stale[0][1]:.2f} for "
             f"July down to about {stale[2][1]:.2f} for September), provided fraud keeps coming from outlets already "
             "on record. If new outlets start the fraud, as in May, it can fall toward the base rate (~0.03).")
    L.append(f"- **ROC-AUC:** expect about **{pool_roc:.2f}**.")
    L.append("- **Why:** June's backtest (the most test-like month) scored PR-AUC "
             f"{rows[-1][3]:.3f}; older labels lower it as shown above; and the whole estimate rests on 22 June frauds.")
    write("expected_score.md", L)


def main() -> None:
    d = load_backtest()
    bundle = joblib.load(ROOT / "models" / "model.pkl")
    test = pd.read_csv(CLEAN / "test_clean.csv")
    pred = pd.read_csv(ROOT / "predictions.csv")
    test_scored = test.merge(pred, on="claim_id", validate="one_to_one")
    assert len(test_scored) == 2252
    evaluation_report(d)
    outlets_report(d, test_scored)
    policy_report(test)
    expected_score_report(d, test_scored, bundle)


if __name__ == "__main__":
    main()
