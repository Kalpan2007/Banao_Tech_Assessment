"""
Make the SYNTHETIC demo outlet history used by the screen's "Load example" claims.

Everything written here is made up (seeded random numbers). No Kestrel claim, partner or ID is used.
  demo_partners.csv  - 3 demo outlets (DEMO-01/02/03) + 200 background outlets (DEMO-BG001..200)
  demo_history.csv   - their claims, Apr 2025 - Aug 2026; is_fraud is filled only before 1 Jul 2026
                       (the model's label cutoff), blank after, like the real data

Why a background: without the real data pack, build_features() compares an outlet with "all outlets" (market share
of small claims, overall fraud rate). The background makes those comparisons realistic (~1.3% fraud, ~70% of claims
under Rs 2,000). When the real pack IS present the API ignores the background and uses the real network.

Run:  python app/demo/make_demo_history.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
rng = np.random.default_rng(2026)
LABEL_CUTOFF = pd.Timestamp("2026-07-01")
END = pd.Timestamp("2026-08-13 18:00")          # demo claims are dated 14 Aug 2026; history stops the day before


def claims(partner, start, end, n, near_share, small_share, photo_share, fraud_dates=()):
    """n claims spread over [start, end]; amounts mixed between near-limit, small and large."""
    times = pd.to_datetime(np.sort(rng.uniform(pd.Timestamp(start).value, pd.Timestamp(end).value, n)).astype("int64"))
    kind = rng.choice(["near", "small", "large"], size=n, p=[near_share, small_share - near_share, 1 - small_share])
    amount = np.where(kind == "near", rng.integers(1900, 2000, n),
                      np.where(kind == "small", rng.integers(400, 1900, n), rng.integers(2000, 15000, n)))
    rows = pd.DataFrame({"partner_id": partner, "submitted_at": times.floor("min"), "claim_amount_inr": amount.astype(float),
                         "photo_attached": np.where(rng.random(n) < photo_share, "Y", "N"), "is_fraud": 0.0})
    for d in fraud_dates:                        # mark the claim nearest each given date as a confirmed fraud
        i = (rows["submitted_at"] - pd.Timestamp(d)).abs().idxmin()
        rows.loc[i, ["is_fraud", "claim_amount_inr", "photo_attached"]] = [1.0, float(rng.integers(1950, 2000)), "N"]
    return rows


parts = [
    # DEMO-01: new franchise outlet, floods near-limit claims, 8 confirmed frauds in Apr-Jun 2026.
    claims("DEMO-01", "2026-03-05", END, 44, near_share=0.70, small_share=0.95, photo_share=0.30,
           fraud_dates=["2026-04-10", "2026-04-22", "2026-05-03", "2026-05-15", "2026-05-28", "2026-06-06",
                        "2026-06-17", "2026-06-26"]),
    # DEMO-02: established service centre, steady and clean, photos almost always.
    claims("DEMO-02", "2025-04-03", END, 34, near_share=0.0, small_share=0.65, photo_share=0.95),
    # DEMO-03: franchise, a little busier lately, some near-limit claims, one fraud in Feb 2026.
    claims("DEMO-03", "2025-04-05", END, 26, near_share=0.18, small_share=0.80, photo_share=0.65,
           fraud_dates=["2026-02-12"]),
]
N_BG = 200
for k in range(1, N_BG + 1):
    # Background network. Dense in the 90 days before the demo date (where outlet mixes are compared with
    # "all outlets", so the three demo outlets must be a small part of it, as in the real network), lighter before
    # (it only sets the overall fraud rate, ~1.3%).
    bg = pd.concat([claims(f"DEMO-BG{k:03d}", "2025-04-01", "2026-05-15", 5, near_share=0.012, small_share=0.70,
                           photo_share=0.80),
                    claims(f"DEMO-BG{k:03d}", "2026-05-16", END, 10, near_share=0.012, small_share=0.70,
                           photo_share=0.80)], ignore_index=True)
    bg["is_fraud"] = (rng.random(len(bg)) < 0.013).astype(float)
    parts.append(bg)

hist = pd.concat(parts, ignore_index=True).sort_values("submitted_at").reset_index(drop=True)
hist.loc[hist["submitted_at"] >= LABEL_CUTOFF, "is_fraud"] = np.nan          # not decided yet, as in real data
hist.insert(0, "claim_id", [f"DEMO-H{i:05d}" for i in range(len(hist))])
hist["product_serial"] = [f"DM{rng.integers(10**8, 10**9)}" for _ in range(len(hist))]
hist["is_background"] = hist["partner_id"].str.startswith("DEMO-BG").astype(int)
hist.to_csv(OUT / "demo_history.csv", index=False)

partners = pd.DataFrame([
    {"partner_id": "DEMO-01", "city": "Demo City", "onboarded_date": "2026-02-01", "partner_type": "franchise"},
    {"partner_id": "DEMO-02", "city": "Demo City", "onboarded_date": "2022-06-01",
     "partner_type": "authorised_service_centre"},
    {"partner_id": "DEMO-03", "city": "Demo City", "onboarded_date": "2025-03-01", "partner_type": "franchise"},
] + [{"partner_id": f"DEMO-BG{k:03d}", "city": "Demo City", "onboarded_date": "2023-01-01",
      "partner_type": ["authorised_service_centre", "franchise", "freelance_technician"][k % 3]}
     for k in range(1, N_BG + 1)])
partners.to_csv(OUT / "demo_partners.csv", index=False)
print(f"Wrote {len(hist)} synthetic claims ({int(hist['is_fraud'].sum())} labelled frauds) and {len(partners)} outlets")
