"""Loan-by-loan eligibility, driven by the extracted eligibility covenants."""

from __future__ import annotations

import pandas as pd

from covenant_monitor.models import Covenant, CovenantType

DEFAULTED_STATUSES = {"charged_off", "charged-off", "chargeoff", "defaulted", "default", "written_off"}


def apply_eligibility(df: pd.DataFrame, covenants: list[Covenant]) -> pd.DataFrame:
    """Return a copy of ``df`` with ``eligible`` and ``ineligible_reason`` columns.

    Each loan is tagged with the *first* failing criterion so ineligible balances
    can be broken down by reason in the borrowing-base report.
    """
    out = df.copy()
    reason = pd.Series(pd.NA, index=out.index, dtype="string")

    def flag(mask: pd.Series, label: str) -> None:
        nonlocal reason
        mask = mask.fillna(False).astype(bool)
        reason = reason.mask(reason.isna() & mask, label)

    # Baseline criteria present in essentially every receivables facility.
    flag(out["outstanding_balance"] <= 0, "zero balance")
    flag(out["status"].isin(DEFAULTED_STATUSES), "charged off / defaulted")
    flag(out["remaining_term_months"] < 0, "past maturity")

    by_type = {c.type: c for c in covenants}
    if (c := by_type.get(CovenantType.ELIGIBILITY_MAX_DPD)) is not None:
        flag(out["days_past_due"] > c.threshold, f"> {c.threshold:g} days past due")
    if (c := by_type.get(CovenantType.ELIGIBILITY_MIN_FICO)) is not None:
        flag(out["fico"].isna(), "missing FICO")
        flag(out["fico"] < c.threshold, f"FICO < {c.threshold:g}")
    if (c := by_type.get(CovenantType.ELIGIBILITY_MAX_REMAINING_TERM)) is not None:
        flag(out["remaining_term_months"].isna(), "missing maturity date")
        flag(out["remaining_term_months"] > c.threshold, f"remaining term > {c.threshold:g}m")

    out["ineligible_reason"] = reason
    out["eligible"] = reason.isna()
    return out
