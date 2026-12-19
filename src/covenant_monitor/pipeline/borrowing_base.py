"""Borrowing-base calculation.

    Total pool
  - Ineligible receivables (by reason)
  = Eligible pool
  - Excess concentration amounts (obligor / state / industry above limit)
  = Adjusted eligible pool
  x Advance rate
  = Borrowing base
    Availability = min(borrowing base, facility limit) - facility outstanding

Excess concentrations are computed per dimension against the eligible pool and
summed (capped at the eligible pool). Summing is conservative when one loan
breaches two dimensions; agreements that apply them sequentially would give a
slightly higher number. See docs/methodology.md.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from covenant_monitor.models import BorrowingBase, Covenant, CovenantType

CONCENTRATION_DIMENSIONS = {
    CovenantType.CONCENTRATION_OBLIGOR: "obligor_id",
    CovenantType.CONCENTRATION_STATE: "state",
    CovenantType.CONCENTRATION_INDUSTRY: "industry",
}


def concentration_table(eligible: pd.DataFrame, column: str) -> pd.DataFrame:
    total = eligible["outstanding_balance"].sum()
    grp = (
        eligible.groupby(column, dropna=False)["outstanding_balance"]
        .sum()
        .sort_values(ascending=False)
        .rename("balance")
        .to_frame()
    )
    grp["share"] = grp["balance"] / total if total else 0.0
    return grp


def excess_concentrations(eligible: pd.DataFrame, covenants: list[Covenant]) -> dict[str, float]:
    total = eligible["outstanding_balance"].sum()
    out: dict[str, float] = {}
    for cov in covenants:
        col = CONCENTRATION_DIMENSIONS.get(cov.type)
        if col is None or total == 0:
            continue
        table = concentration_table(eligible, col)
        excess = (table["balance"] - cov.threshold * total).clip(lower=0).sum()
        out[cov.type.value] = float(excess)
    return out


def compute_borrowing_base(
    loans: pd.DataFrame,
    covenants: list[Covenant],
    facility_outstanding: float,
    as_of: date,
) -> BorrowingBase:
    """``loans`` must already carry the ``eligible`` / ``ineligible_reason`` columns."""
    by_type = {c.type: c for c in covenants}
    total = float(loans["outstanding_balance"].sum())
    eligible = loans[loans["eligible"]]
    eligible_bal = float(eligible["outstanding_balance"].sum())
    inelig = loans[~loans["eligible"]]
    by_reason = (
        inelig.groupby("ineligible_reason")["outstanding_balance"].sum().sort_values(ascending=False)
    )

    excess = min(sum(excess_concentrations(eligible, covenants).values()), eligible_bal)
    adjusted = eligible_bal - excess
    adv = by_type.get(CovenantType.ADVANCE_RATE)
    advance_rate = adv.threshold if adv else 0.0
    bb = adjusted * advance_rate
    limit_cov = by_type.get(CovenantType.FACILITY_LIMIT)
    limit = limit_cov.threshold if limit_cov else None
    cap = min(bb, limit) if limit is not None else bb

    return BorrowingBase(
        as_of=as_of,
        total_pool_balance=total,
        ineligible_balance=total - eligible_bal,
        eligible_balance=eligible_bal,
        excess_concentration=float(excess),
        adjusted_eligible_balance=float(adjusted),
        advance_rate=advance_rate,
        borrowing_base=float(bb),
        facility_limit=limit,
        availability_cap=float(cap),
        facility_outstanding=float(facility_outstanding),
        availability=float(cap - facility_outstanding),
        ineligible_by_reason={str(k): float(v) for k, v in by_reason.items()},
        loan_count=int(len(loans)),
        eligible_count=int(len(eligible)),
    )
