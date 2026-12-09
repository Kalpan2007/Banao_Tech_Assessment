"""
Mask real partner IDs (format 'SP' + 4 digits) as stable labels ('Outlet A') in anything we publish.

Why: policy §10 says Kestrel's operational data must not be published, and this repo is public.
Aggregates are fine; real partner IDs are not. The mapping lives ONLY in data/partner_labels.csv
(gitignored), so the team can still look up who "Outlet A" is.

Stable: the mapping is built once (outlets ordered by fraud count in clean train, ties by partner_id,
so Outlet A = most fraud) and then re-used from the saved file on every later run.
"""

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from clean import find_data_file

ROOT = Path(__file__).resolve().parents[1]
MAP_PATH = ROOT / "data" / "partner_labels.csv"
PARTNER_ID = re.compile(r"\bSP\d{4}\b")


def letters(i: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA, 27 -> AB ... (spreadsheet-column style)."""
    out = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        out = chr(65 + r) + out
    return out


def build_map() -> pd.DataFrame:
    """Create the mapping from data/ (all partners in partners.csv), ordered by train fraud count."""
    partners = pd.read_csv(find_data_file("partners.csv"), dtype=str)  # hash-checked, read-only
    train = pd.read_csv(ROOT / "data" / "clean" / "train_clean.csv", usecols=["partner_id", "is_fraud"])
    frauds = train.groupby("partner_id")["is_fraud"].sum()
    df = partners[["partner_id"]].assign(frauds=lambda d: d.partner_id.map(frauds).fillna(0).astype(int))
    df = df.sort_values(["frauds", "partner_id"], ascending=[False, True]).reset_index(drop=True)
    df["label"] = [f"Outlet {letters(i)}" for i in range(len(df))]
    return df[["partner_id", "label"]]


@lru_cache(maxsize=1)
def label_map() -> dict[str, str]:
    """partner_id -> 'Outlet X'. Loads the saved mapping, or builds and saves it the first time."""
    if MAP_PATH.exists():
        df = pd.read_csv(MAP_PATH, dtype=str)
    else:
        df = build_map()
        df.to_csv(MAP_PATH, index=False)
    return dict(zip(df.partner_id, df.label))


def mask_text(text: str) -> str:
    """Replace every partner ID in a piece of text with its stable label."""
    m = label_map()

    def swap(hit):
        if hit.group() not in m:  # fail loudly rather than publish an unmapped ID
            raise KeyError(f"No Outlet label for partner {hit.group()}")
        return m[hit.group()]

    return PARTNER_ID.sub(swap, text)
