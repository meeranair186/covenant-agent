from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from covenant_monitor.models import Covenant
from covenant_monitor.models import CovenantType as T

ROOT = Path(__file__).resolve().parents[1]
AS_OF = date(2026, 11, 30)


@pytest.fixture(autouse=True)
def _no_llm(monkeypatch):
    """Tests never call a real LLM."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture
def small_tape() -> pd.DataFrame:
    """Five loans with numbers small enough to check by hand (see test_borrowing_base)."""
    rows = [
        # loan, obligor, name, state, industry, bal, rate, dpd, fico, status
        ("L1", "A", "Alpha", "CA", "Retail", 100, 0.10, 0, 700, "current"),
        ("L2", "A", "Alpha", "CA", "Retail", 300, 0.12, 0, 700, "current"),
        ("L3", "B", "Beta", "TX", "Healthcare", 400, 0.08, 0, 650, "current"),
        ("L4", "C", "Gamma", "NY", "Retail", 200, 0.15, 90, 610, "delinquent"),
        ("L5", "D", "Delta", "FL", "Construction", 200, 0.11, 0, 720, "current"),
    ]
    df = pd.DataFrame(rows, columns=["loan_id", "obligor_id", "obligor_name", "state", "industry",
                                     "outstanding_balance", "interest_rate", "days_past_due", "fico",
                                     "status"])
    df["original_amount"] = df["outstanding_balance"] * 1.2
    df["origination_date"] = "2025-01-01"
    df["maturity_date"] = "2029-01-01"
    return df.astype(str)


@pytest.fixture
def small_covenants() -> list[Covenant]:
    return [
        Covenant.make(T.ADVANCE_RATE, 0.80, clause_ref="Section 2.2"),
        Covenant.make(T.FACILITY_LIMIT, 1000, clause_ref="Section 2.1"),
        Covenant.make(T.ELIGIBILITY_MAX_DPD, 60, clause_ref="Section 5.1(a)"),
        Covenant.make(T.CONCENTRATION_OBLIGOR, 0.35, clause_ref="Section 6.2(a)"),
        Covenant.make(T.MAX_DELINQUENCY_RATIO, 0.10, clause_ref="Section 7.1(a)"),
    ]


AGREEMENT_TEXT = """LOAN AND SECURITY AGREEMENT
Section 1.1 Definitions.
"Delinquent Receivable" means any Receivable on which any payment is more than sixty (60) days past due.
Section 2.1 The Commitments.
The aggregate Commitments shall not exceed $100,000,000.
Section 2.2 Advances.
The Advance Rate shall be 85%.
Section 2.5 Interest and Fees.
Upon an Event of Default, interest shall accrue at 2.00% per annum above the rate otherwise applicable.
Section 5.1 Eligibility Criteria.
A Receivable shall be an Eligible Receivable only if: (a) it is not a Delinquent Receivable; (b) the related Obligor had a FICO score of at least 620 at origination;
Section 6.2 Concentration Limits.
The following limits apply: (a) no single Obligor (together with its Affiliates) may at any time account for more than one-tenth of the Eligible Pool Balance; (b) the aggregate Outstanding Balance of Eligible Receivables owing by Obligors located in any one State shall not exceed 25% of the Eligible Pool Balance;
Section 7.1 Amortization Events.
Each of the following shall constitute an Amortization Event: (a) the Delinquency Ratio for any Determination Date exceeds 6%;
"""
