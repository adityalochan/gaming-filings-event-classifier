"""Prepare the labelled press releases for modelling and split them by time.

The keyword rule's word lists also live here.
"""

from __future__ import annotations

import re

import pandas as pd

from filings.config import resolve

# Keyword rule: checked in this order, the first match wins, otherwise "other".
KEYWORD_RULES = {
    "earnings": ["revenue", "quarter", "results", "eps", "earnings"],
    "leadership": ["appoint", "chief", "director", "ceo", "cfo", "board"],
    "m_and_a": ["acqui", "merger"],
    "partnership_contract": ["agreement", "contract", "partner"],
}

# Service text from the SEC filing index at the start of a press release:
# "2 ex991q22026earningsrelease.htm Document ...", "EX-99 2 file.htm EXHIBIT 99 ...".
# The file name often gives the label away (q1..q4 -> earnings), so it must go.
FILE_PREFIX_RE = re.compile(
    r"^(?:.{0,40}?\S+\.html?\s+)+"
    r"(?:(?:Document|Exhibit|EXHIBIT\s+99[\d.]*|EX-?99[\w.\-]*|\w+_Ex99_\w*)\s+)*",
    re.IGNORECASE,
)

COLUMNS = ["accession", "date", "company", "text", "label"]


def strip_file_prefix(text: str) -> str:
    """Remove the document number and file name that start a press release."""
    return FILE_PREFIX_RE.sub("", text, count=1)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the processed dataset for modelling.

    - remove the file-name prefix (answer leakage)
    - parse the filing date
    - drop texts that appear more than once (after cleaning, one pair has two
      different labels, so neither row can be trusted)
    - keep only the columns the models and the reports need; ``items`` is
      dropped because the label is derived from it
    """
    out = df.copy()
    out["text"] = out["text"].map(strip_file_prefix)
    out["date"] = pd.to_datetime(out["filing_date"])
    out = out[~out["text"].duplicated(keep=False)]
    return out[COLUMNS].sort_values(["date", "accession"], ignore_index=True)


def load_dataset(config: dict) -> pd.DataFrame:
    """Read data/processed/filings.csv and prepare it."""
    df = prepare(pd.read_csv(resolve(config["paths"]["processed_csv"])))
    unknown = set(df["label"]) - set(config["labels"])
    if unknown:
        raise ValueError(f"Labels not listed in configs/base.yaml: {sorted(unknown)}")
    return df


def _date_at(df_sorted: pd.DataFrame, fraction: float) -> pd.Timestamp:
    return df_sorted["date"].iloc[int(len(df_sorted) * fraction)]


def time_split(
    df: pd.DataFrame, config: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Oldest rows -> train, next block -> validation, newest -> test.

    The cuts are the dates found at the (1 - val - test) and (1 - test)
    positions. Every row with the same date goes to the same part, so the
    sizes can differ slightly from the requested fractions.
    """
    val_frac = config["split"]["validation"]
    test_frac = config["split"]["test"]
    df_sorted = df.sort_values(["date", "accession"], ignore_index=True)

    cut1 = _date_at(df_sorted, 1 - val_frac - test_frac)
    cut2 = _date_at(df_sorted, 1 - test_frac)

    train = df_sorted[df_sorted["date"] < cut1].reset_index(drop=True)
    val = df_sorted[(df_sorted["date"] >= cut1) & (df_sorted["date"] < cut2)]
    test = df_sorted[df_sorted["date"] >= cut2].reset_index(drop=True)
    val = val.reset_index(drop=True)

    if not (len(train) and len(val) and len(test)):
        raise ValueError("A part of the split is empty; check split sizes in config")
    return train, val, test


def time_folds(
    df: pd.DataFrame, n_folds: int
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Rolling-origin folds: fold k trains on blocks 0..k, is scored on block k+1.

    The data is cut into n_folds + 1 consecutive blocks by date.
    """
    df_sorted = df.sort_values(["date", "accession"], ignore_index=True)
    n_blocks = n_folds + 1
    cuts = [_date_at(df_sorted, k / n_blocks) for k in range(1, n_blocks)]

    folds = []
    for k in range(n_folds):
        start = cuts[k]
        end = cuts[k + 1] if k + 1 < len(cuts) else None
        train = df_sorted[df_sorted["date"] < start]
        val = df_sorted[df_sorted["date"] >= start]
        if end is not None:
            val = val[val["date"] < end]
        folds.append((train.reset_index(drop=True), val.reset_index(drop=True)))
    return folds


def split_table(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per press release: accession and the part it belongs to."""
    return pd.concat(
        [p[["accession"]].assign(split=name) for name, p in parts.items()],
        ignore_index=True,
    )
