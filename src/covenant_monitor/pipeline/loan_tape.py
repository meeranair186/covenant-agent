"""Load and clean a monthly loan tape.

Real tapes arrive messy: header names change between servicers, amounts come
as "$1,234.50", dates use three formats, rows get duplicated, and fields go
missing. This module maps everything onto one canonical schema and returns a
data-quality report alongside the cleaned frame, so nothing is dropped silently.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

CANONICAL = [
    "loan_id",
    "obligor_id",
    "obligor_name",
    "state",
    "industry",
    "original_amount",
    "outstanding_balance",
    "interest_rate",
    "origination_date",
    "maturity_date",
    "days_past_due",
    "fico",
    "status",
]

ALIASES = {
    "loan_id": ["loan_id", "loan_number", "loan_no", "account_id", "receivable_id", "id"],
    "obligor_id": ["obligor_id", "borrower_id", "customer_id", "debtor_id"],
    "obligor_name": ["obligor_name", "borrower_name", "customer_name", "debtor", "obligor"],
    "state": ["state", "borrower_state", "st", "state_code"],
    "industry": ["industry", "sector", "naics_sector"],
    "original_amount": ["original_amount", "orig_amount", "original_balance", "orig_bal"],
    "outstanding_balance": [
        "outstanding_balance", "current_balance", "principal_balance", "upb", "balance",
    ],
    "interest_rate": ["interest_rate", "rate", "coupon", "apr", "note_rate"],
    "origination_date": ["origination_date", "orig_date", "funded_date", "start_date"],
    "maturity_date": ["maturity_date", "mat_date", "maturity", "end_date"],
    "days_past_due": ["days_past_due", "dpd", "days_delinquent", "delinquency_days"],
    "fico": ["fico", "fico_score", "credit_score"],
    "status": ["status", "loan_status", "account_status"],
}

REQUIRED = ["loan_id", "obligor_id", "outstanding_balance"]


def _snake(name: str) -> str:
    name = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip()).strip("_")
    return re.sub(r"([a-z])([A-Z])", r"\1_\2", name).lower()


def map_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    lookup = {alias: canon for canon, aliases in ALIASES.items() for alias in aliases}
    rename: dict[str, str] = {}
    for col in df.columns:
        canon = lookup.get(_snake(col))
        if canon and canon not in rename.values():
            rename[col] = canon
    return df.rename(columns=rename), rename


def _to_number(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype("string")
        .str.replace(r"[\$,\s]", "", regex=True)
        .str.replace(r"^\((.*)\)$", r"-\1", regex=True)  # (123) -> -123
        .replace({"": pd.NA, "nan": pd.NA, "NA": pd.NA, "N/A": pd.NA, "None": pd.NA})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _to_rate(series: pd.Series) -> pd.Series:
    s = series.astype("string")
    had_pct = s.str.contains("%", na=False)
    num = _to_number(s.str.replace("%", "", regex=False))
    # Treat values > 1 (e.g. 12.5) or ones written with % as percentages.
    return np.where(had_pct | (num > 1), num / 100.0, num).astype(float)


def clean_loan_tape(raw: pd.DataFrame, as_of: pd.Timestamp | None = None) -> tuple[pd.DataFrame, dict]:
    df, renamed = map_columns(raw.copy())
    report: dict = {"rows_in": int(len(raw)), "renamed_columns": renamed, "issues": []}

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Loan tape is missing required columns: {missing}")
    for col in CANONICAL:
        if col not in df.columns:
            df[col] = pd.NA
            report["issues"].append(f"column '{col}' absent; filled with nulls")

    df = df[CANONICAL].copy()
    for col in ["loan_id", "obligor_id", "obligor_name", "state", "industry", "status"]:
        df[col] = df[col].astype("string").str.strip()
    df["state"] = df["state"].str.upper()
    df["industry"] = df["industry"].str.title()
    df["status"] = df["status"].str.lower().fillna("current")

    for col in ["original_amount", "outstanding_balance"]:
        df[col] = _to_number(df[col])
    df["interest_rate"] = _to_rate(df["interest_rate"])
    df["days_past_due"] = _to_number(df["days_past_due"]).fillna(0).clip(lower=0)
    df["fico"] = _to_number(df["fico"])
    for col in ["origination_date", "maturity_date"]:
        df[col] = pd.to_datetime(df[col], errors="coerce", format="mixed")

    # Duplicates: the same loan reported twice -> keep the last row.
    dupes = int(df.duplicated("loan_id", keep="last").sum())
    if dupes:
        report["issues"].append(f"{dupes} duplicate loan_id rows removed (kept last)")
        df = df.drop_duplicates("loan_id", keep="last")

    bad_bal = df["outstanding_balance"].isna() | (df["outstanding_balance"] < 0)
    if bad_bal.any():
        report["issues"].append(f"{int(bad_bal.sum())} rows with missing/negative balance dropped")
        report["dropped_loan_ids"] = df.loc[bad_bal, "loan_id"].tolist()[:50]
        df = df[~bad_bal]

    for col, label in [("fico", "FICO"), ("maturity_date", "maturity date"), ("state", "state")]:
        n = int(df[col].isna().sum())
        if n:
            report["issues"].append(f"{n} rows missing {label}")

    as_of = as_of or pd.Timestamp.today().normalize()
    df["remaining_term_months"] = ((df["maturity_date"] - as_of).dt.days / 30.4375).round(1)

    report["rows_out"] = int(len(df))
    report["total_balance"] = float(df["outstanding_balance"].sum())
    report["null_counts"] = {k: int(v) for k, v in df.isna().sum().items() if v}
    return df.reset_index(drop=True), report


def load_loan_tape(path: str | Path, as_of: pd.Timestamp | None = None) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    return clean_loan_tape(raw, as_of=as_of)
