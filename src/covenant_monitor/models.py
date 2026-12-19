"""Core domain models shared by every layer (extraction, pipeline, checks, API)."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class CovenantType(StrEnum):
    """The covenant families the system understands.

    Each type maps to one deterministic check in ``checking.rule_engine`` and,
    for eligibility types, to one filter in ``pipeline.eligibility``.
    """

    # Borrowing-base mechanics
    ADVANCE_RATE = "advance_rate"  # % of eligible pool that can be borrowed
    FACILITY_LIMIT = "facility_limit"  # maximum commitment in USD

    # Eligibility criteria (applied loan-by-loan)
    ELIGIBILITY_MAX_DPD = "eligibility_max_dpd"  # receivable ineligible if DPD > X
    ELIGIBILITY_MIN_FICO = "eligibility_min_fico"  # receivable ineligible if FICO < X
    ELIGIBILITY_MAX_REMAINING_TERM = "eligibility_max_remaining_term"  # months

    # Portfolio / concentration tests
    CONCENTRATION_OBLIGOR = "concentration_obligor"  # max % of eligible pool per obligor
    CONCENTRATION_STATE = "concentration_state"  # max % per state
    CONCENTRATION_INDUSTRY = "concentration_industry"  # max % per industry

    # Performance triggers
    MAX_DELINQUENCY_RATIO = "max_delinquency_ratio"  # 30+ DPD balance / total pool
    MAX_DEFAULT_RATIO = "max_default_ratio"  # 90+ DPD or charged-off / total pool
    MIN_WA_INTEREST_RATE = "min_wa_interest_rate"  # weighted-average coupon floor


ELIGIBILITY_TYPES = {
    CovenantType.ELIGIBILITY_MAX_DPD,
    CovenantType.ELIGIBILITY_MIN_FICO,
    CovenantType.ELIGIBILITY_MAX_REMAINING_TERM,
}

# Default direction and unit for each type. The extractor may override, but in
# practice these are fixed by the semantics of the covenant.
TYPE_DEFAULTS: dict[CovenantType, tuple[str, str]] = {
    CovenantType.ADVANCE_RATE: ("max", "pct"),
    CovenantType.FACILITY_LIMIT: ("max", "usd"),
    CovenantType.ELIGIBILITY_MAX_DPD: ("max", "days"),
    CovenantType.ELIGIBILITY_MIN_FICO: ("min", "score"),
    CovenantType.ELIGIBILITY_MAX_REMAINING_TERM: ("max", "months"),
    CovenantType.CONCENTRATION_OBLIGOR: ("max", "pct"),
    CovenantType.CONCENTRATION_STATE: ("max", "pct"),
    CovenantType.CONCENTRATION_INDUSTRY: ("max", "pct"),
    CovenantType.MAX_DELINQUENCY_RATIO: ("max", "pct"),
    CovenantType.MAX_DEFAULT_RATIO: ("max", "pct"),
    CovenantType.MIN_WA_INTEREST_RATE: ("min", "pct"),
}


class Covenant(BaseModel):
    """A single covenant extracted from a credit agreement as a structured rule.

    Percentages are stored as fractions (0.85 == 85%).
    """

    type: CovenantType
    threshold: float = Field(..., description="Fractions for pct, raw numbers otherwise")
    direction: Literal["max", "min"] = "max"
    unit: Literal["pct", "usd", "days", "score", "months"] = "pct"
    clause_ref: str = Field("", description="e.g. 'Section 6.2(a)'")
    clause_text: str = Field("", description="Verbatim supporting text from the agreement")
    page: int | None = None
    confidence: float | None = Field(None, ge=0, le=1)
    extracted_by: Literal["rule", "llm", "human"] = "rule"

    @classmethod
    def make(cls, type_: CovenantType, threshold: float, **kw) -> Covenant:
        direction, unit = TYPE_DEFAULTS[type_]
        kw.setdefault("direction", direction)
        kw.setdefault("unit", unit)
        return cls(type=type_, threshold=threshold, **kw)

    def describe(self) -> str:
        v = self.threshold
        shown = {
            "pct": f"{v:.2%}",
            "usd": f"${v:,.0f}",
            "days": f"{v:g} days",
            "score": f"{v:g}",
            "months": f"{v:g} months",
        }[self.unit]
        op = "≤" if self.direction == "max" else "≥"
        return f"{self.type.value} {op} {shown}"


class Section(BaseModel):
    """A numbered section of the agreement, as segmented from the PDF text."""

    ref: str  # "Section 6.2"
    title: str
    text: str
    page: int


class Agreement(BaseModel):
    name: str
    sections: list[Section]
    full_text: str


class CheckStatus(StrEnum):
    PASS = "pass"
    NEAR_MISS = "near_miss"
    BREACH = "breach"
    NOT_EVALUATED = "not_evaluated"


class CheckResult(BaseModel):
    covenant: Covenant
    status: CheckStatus
    actual: float | None = None
    headroom: float | None = Field(
        None, description="Distance to threshold in the covenant's unit; negative = breach"
    )
    detail: str = ""
    offenders: list[dict] = Field(default_factory=list)


class BorrowingBase(BaseModel):
    as_of: date
    total_pool_balance: float
    ineligible_balance: float
    eligible_balance: float
    excess_concentration: float
    adjusted_eligible_balance: float
    advance_rate: float
    borrowing_base: float
    facility_limit: float | None
    availability_cap: float  # min(borrowing base, facility limit)
    facility_outstanding: float
    availability: float  # cap - outstanding (negative = borrowing-base deficiency)
    ineligible_by_reason: dict[str, float] = Field(default_factory=dict)
    loan_count: int = 0
    eligible_count: int = 0


class MonitoringRun(BaseModel):
    agreement_name: str
    as_of: date
    covenants: list[Covenant]
    borrowing_base: BorrowingBase
    checks: list[CheckResult]
    data_quality: dict
    summary_markdown: str = ""
