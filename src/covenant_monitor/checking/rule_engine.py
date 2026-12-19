"""Deterministic covenant checks.

Every covenant type maps to one metric computed with pandas. Status is
PASS / NEAR_MISS / BREACH, where NEAR_MISS means the metric is inside
``near_miss_buffer`` (relative) of the threshold on the wrong side of comfortable.
"""

from __future__ import annotations

import pandas as pd

from covenant_monitor.config import get_settings
from covenant_monitor.models import (
    ELIGIBILITY_TYPES,
    BorrowingBase,
    CheckResult,
    CheckStatus,
    Covenant,
    CovenantType,
)
from covenant_monitor.pipeline.borrowing_base import CONCENTRATION_DIMENSIONS, concentration_table


def classify(actual: float, cov: Covenant, buffer: float) -> tuple[CheckStatus, float]:
    t = cov.threshold
    if cov.direction == "max":
        headroom = t - actual
        if actual > t + 1e-12:
            return CheckStatus.BREACH, headroom
        if actual >= t * (1 - buffer):
            return CheckStatus.NEAR_MISS, headroom
        return CheckStatus.PASS, headroom
    headroom = actual - t
    if actual < t - 1e-12:
        return CheckStatus.BREACH, headroom
    if actual <= t * (1 + buffer):
        return CheckStatus.NEAR_MISS, headroom
    return CheckStatus.PASS, headroom


def _fmt(v: float, unit: str) -> str:
    return {"pct": f"{v:.2%}", "usd": f"${v:,.0f}"}.get(unit, f"{v:,.1f}")


def check_covenants(
    loans: pd.DataFrame,
    covenants: list[Covenant],
    bb: BorrowingBase,
    near_miss_buffer: float | None = None,
) -> list[CheckResult]:
    buffer = get_settings().near_miss_buffer if near_miss_buffer is None else near_miss_buffer
    eligible = loans[loans["eligible"]]
    pool = float(loans["outstanding_balance"].sum())
    results: list[CheckResult] = []

    for cov in covenants:
        actual: float | None = None
        detail = ""
        offenders: list[dict] = []

        if cov.type == CovenantType.ADVANCE_RATE:
            if bb.adjusted_eligible_balance > 0:
                actual = bb.facility_outstanding / bb.adjusted_eligible_balance
                detail = (
                    f"Outstanding {_fmt(bb.facility_outstanding, 'usd')} vs borrowing base "
                    f"{_fmt(bb.borrowing_base, 'usd')} (effective advance rate {actual:.2%})."
                )
        elif cov.type == CovenantType.FACILITY_LIMIT:
            actual = bb.facility_outstanding
            detail = f"Outstanding {_fmt(actual, 'usd')} vs commitment {_fmt(cov.threshold, 'usd')}."
        elif cov.type in ELIGIBILITY_TYPES:
            # Eligibility criteria exclude loans rather than trigger breaches.
            label_map = {
                CovenantType.ELIGIBILITY_MAX_DPD: r"days past due",
                CovenantType.ELIGIBILITY_MIN_FICO: r"FICO",
                CovenantType.ELIGIBILITY_MAX_REMAINING_TERM: r"remaining term|maturity date",
            }
            hit = loans[loans["ineligible_reason"].fillna("").str.contains(
                label_map[cov.type], case=False, regex=True)]
            amt = float(hit["outstanding_balance"].sum())
            results.append(
                CheckResult(
                    covenant=cov,
                    status=CheckStatus.PASS,
                    actual=amt,
                    detail=f"Eligibility criterion applied: {len(hit)} loans "
                    f"({_fmt(amt, 'usd')}) excluded from the borrowing base.",
                    offenders=hit.nlargest(5, "outstanding_balance")[
                        ["loan_id", "obligor_name", "outstanding_balance"]
                    ].astype(object).to_dict("records"),
                )
            )
            continue
        elif cov.type in CONCENTRATION_DIMENSIONS:
            col = CONCENTRATION_DIMENSIONS[cov.type]
            table = concentration_table(eligible, col)
            if len(table):
                actual = float(table["share"].iloc[0])
                watch = table[table["share"] >= cov.threshold * (1 - buffer)].head(10)
                name_map = (
                    eligible.drop_duplicates("obligor_id").set_index("obligor_id")["obligor_name"]
                    if col == "obligor_id" else None
                )
                for key, row in watch.iterrows():
                    offenders.append({
                        col: str(key),
                        **({"obligor_name": str(name_map.get(key, ""))} if name_map is not None else {}),
                        "balance": round(float(row["balance"]), 2),
                        "share": round(float(row["share"]), 4),
                    })
                over = int((table["share"] > cov.threshold).sum())
                label = {"obligor_id": "obligor", "state": "state", "industry": "industry"}[col]
                detail = (f"Largest single-{label} share {actual:.2%}; {over} {label}(s) above "
                          f"the {cov.threshold:.2%} limit.")
                if over:
                    detail += " Excess amounts are deducted from the borrowing base."
        elif cov.type == CovenantType.MAX_DELINQUENCY_RATIO:
            if pool:
                delinquent = loans.loc[loans["days_past_due"] >= 30, "outstanding_balance"].sum()
                actual = float(delinquent / pool)
                detail = f"30+ DPD balance {_fmt(delinquent, 'usd')} of pool {_fmt(pool, 'usd')}."
        elif cov.type == CovenantType.MAX_DEFAULT_RATIO:
            if pool:
                mask = (loans["days_past_due"] >= 90) | loans["status"].str.contains(
                    "charge|default|written", na=False)
                defaulted = loans.loc[mask, "outstanding_balance"].sum()
                actual = float(defaulted / pool)
                detail = f"Defaulted balance {_fmt(defaulted, 'usd')} of pool {_fmt(pool, 'usd')}."
        elif cov.type == CovenantType.MIN_WA_INTEREST_RATE:
            w = eligible.dropna(subset=["interest_rate"])
            if w["outstanding_balance"].sum() > 0:
                actual = float(
                    (w["interest_rate"] * w["outstanding_balance"]).sum() / w["outstanding_balance"].sum()
                )
                detail = f"Weighted-average rate on eligible pool {actual:.2%}."

        if actual is None:
            results.append(CheckResult(covenant=cov, status=CheckStatus.NOT_EVALUATED,
                                       detail=detail or "Insufficient data to evaluate."))
            continue
        status, headroom = classify(actual, cov, buffer)
        results.append(CheckResult(covenant=cov, status=status, actual=actual, headroom=headroom,
                                   detail=detail, offenders=offenders))
    return results
