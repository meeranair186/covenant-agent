from __future__ import annotations

import pandas as pd
import pytest
from conftest import AS_OF

from covenant_monitor.checking.rule_engine import check_covenants, classify
from covenant_monitor.models import CheckStatus, Covenant
from covenant_monitor.models import CovenantType as T
from covenant_monitor.pipeline.borrowing_base import compute_borrowing_base
from covenant_monitor.pipeline.eligibility import apply_eligibility
from covenant_monitor.pipeline.loan_tape import clean_loan_tape
from covenant_monitor.synthetic.loan_tapes import generate_loan_tape

TS = pd.Timestamp(AS_OF)


def test_cleaning_handles_messy_formats():
    raw = pd.DataFrame({
        "Loan Number": ["1", "2", "2", "3"],
        "Borrower ID": ["A", "B", "B", "C"],
        "Current Balance": ["$1,000.50", "2000", "2500", ""],
        "Note Rate": ["12.5%", "0.10", "0.10", "9"],
        "Maturity Date": ["2028-01-31", "01/31/2028", "01/31/2028", "31-Jan-2028"],
        "DPD": ["0", "", "", "45"],
        "state": [" ca", "TX", "TX", "NY"],
    })
    df, report = clean_loan_tape(raw, as_of=TS)
    assert list(df["loan_id"]) == ["1", "2"]  # duplicate kept last, blank balance dropped
    assert df.loc[0, "outstanding_balance"] == pytest.approx(1000.50)
    assert df.loc[1, "outstanding_balance"] == 2500  # last duplicate wins
    assert df.loc[0, "interest_rate"] == pytest.approx(0.125)
    assert df.loc[1, "interest_rate"] == pytest.approx(0.10)
    assert df.loc[0, "state"] == "CA"
    assert df["maturity_date"].notna().all()
    assert df.loc[1, "days_past_due"] == 0
    assert any("duplicate" in i for i in report["issues"])
    assert report["renamed_columns"]["Loan Number"] == "loan_id"


def test_missing_required_column_raises():
    with pytest.raises(ValueError, match="obligor_id"):
        clean_loan_tape(pd.DataFrame({"loan_id": ["1"], "balance": ["5"]}), as_of=TS)


def _run(small_tape, covs, outstanding):
    loans, _ = clean_loan_tape(small_tape, as_of=TS)
    loans = apply_eligibility(loans, covs)
    bb = compute_borrowing_base(loans, covs, outstanding, AS_OF)
    return loans, bb


def test_borrowing_base_by_hand(small_tape, small_covenants):
    loans, bb = _run(small_tape, small_covenants, 700)
    # L4 is 90 DPD > 60 -> ineligible (200). Eligible = 1000.
    assert bb.total_pool_balance == 1200
    assert bb.eligible_balance == 1000
    assert bb.ineligible_by_reason == {"> 60 days past due": 200}
    # Obligor limit 35% of 1000 = 350. A=400 and B=400 -> 50 excess each.
    assert bb.excess_concentration == pytest.approx(100)
    assert bb.adjusted_eligible_balance == pytest.approx(900)
    assert bb.borrowing_base == pytest.approx(720)
    assert bb.availability_cap == pytest.approx(720)  # below the 1,000 facility limit
    assert bb.availability == pytest.approx(20)


def test_checks_by_hand(small_tape, small_covenants):
    loans, bb = _run(small_tape, small_covenants, 700)
    res = {c.covenant.type: c for c in check_covenants(loans, small_covenants, bb, near_miss_buffer=0.10)}
    adv = res[T.ADVANCE_RATE]
    assert adv.actual == pytest.approx(700 / 900)
    assert adv.status == CheckStatus.NEAR_MISS  # 77.8% vs 80%, inside 10% buffer
    conc = res[T.CONCENTRATION_OBLIGOR]
    assert conc.actual == pytest.approx(0.40)
    assert conc.status == CheckStatus.BREACH
    assert {o["obligor_id"] for o in conc.offenders} == {"A", "B"}
    dq = res[T.MAX_DELINQUENCY_RATIO]
    assert dq.actual == pytest.approx(200 / 1200)
    assert dq.status == CheckStatus.BREACH
    assert res[T.FACILITY_LIMIT].status == CheckStatus.PASS


def test_borrowing_base_deficiency(small_tape, small_covenants):
    loans, bb = _run(small_tape, small_covenants, 800)
    assert bb.availability == pytest.approx(-80)
    res = {c.covenant.type: c for c in check_covenants(loans, small_covenants, bb)}
    assert res[T.ADVANCE_RATE].status == CheckStatus.BREACH


@pytest.mark.parametrize("actual,direction,expected", [
    (0.50, "max", CheckStatus.PASS), (0.95, "max", CheckStatus.NEAR_MISS),
    (1.01, "max", CheckStatus.BREACH), (1.00, "max", CheckStatus.NEAR_MISS),
    (1.50, "min", CheckStatus.PASS), (1.05, "min", CheckStatus.NEAR_MISS),
    (0.99, "min", CheckStatus.BREACH),
])
def test_classify(actual, direction, expected):
    cov = Covenant(type=T.MAX_DEFAULT_RATIO, threshold=1.0, direction=direction)
    assert classify(actual, cov, 0.10)[0] == expected


def test_fico_eligibility_and_missing(small_tape, small_covenants):
    tape = small_tape.copy()
    tape.loc[4, "fico"] = ""
    covs = small_covenants + [Covenant.make(T.ELIGIBILITY_MIN_FICO, 660)]
    loans, _ = clean_loan_tape(tape, as_of=TS)
    loans = apply_eligibility(loans, covs)
    reasons = dict(zip(loans["loan_id"], loans["ineligible_reason"], strict=True))
    assert reasons["L3"] == "FICO < 660"
    assert reasons["L5"] == "missing FICO"
    assert pd.isna(reasons["L1"])


def test_synthetic_tape_round_trip():
    raw = generate_loan_tape(500, AS_OF, "stressed", seed=3)
    df, report = clean_loan_tape(raw.astype(str), as_of=TS)
    assert 480 <= len(df) <= 500
    assert df["outstanding_balance"].gt(0).all()
    assert df["interest_rate"].between(0, 0.35).all()
    assert report["issues"]
