"""End-to-end orchestration: agreement + loan tape -> monitoring run."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from covenant_monitor.checking.rule_engine import check_covenants
from covenant_monitor.config import get_settings
from covenant_monitor.extraction import extract_covenants
from covenant_monitor.extraction.pdf_reader import load_agreement
from covenant_monitor.models import Covenant, MonitoringRun
from covenant_monitor.pipeline.borrowing_base import compute_borrowing_base
from covenant_monitor.pipeline.eligibility import apply_eligibility
from covenant_monitor.pipeline.loan_tape import clean_loan_tape, load_loan_tape
from covenant_monitor.reporting.summary import build_summary


def monitor(
    covenants: list[Covenant],
    tape: str | Path | pd.DataFrame,
    facility_outstanding: float,
    as_of: date | None = None,
    agreement_name: str = "facility",
    llm_summary: bool | None = None,
) -> tuple[MonitoringRun, pd.DataFrame]:
    """Run the pipeline, checks and summary for already-extracted covenants."""
    as_of = as_of or date.today()
    ts = pd.Timestamp(as_of)
    if isinstance(tape, pd.DataFrame):
        loans, dq = clean_loan_tape(tape.astype(str), as_of=ts)
    else:
        loans, dq = load_loan_tape(tape, as_of=ts)

    loans = apply_eligibility(loans, covenants)
    bb = compute_borrowing_base(loans, covenants, facility_outstanding, as_of)
    checks = check_covenants(loans, covenants, bb)

    llm = None
    settings = get_settings()
    if llm_summary is None:
        llm_summary = settings.llm_available
    if llm_summary and settings.llm_available:
        from covenant_monitor.extraction.llm_client import get_llm_client

        llm = get_llm_client(settings)

    summary = build_summary(agreement_name, bb, checks, dq, llm=llm)
    run = MonitoringRun(
        agreement_name=agreement_name,
        as_of=as_of,
        covenants=covenants,
        borrowing_base=bb,
        checks=checks,
        data_quality=dq,
        summary_markdown=summary,
    )
    return run, loans


def monitor_from_files(
    agreement_pdf: str | Path,
    tape_csv: str | Path,
    facility_outstanding: float,
    as_of: date | None = None,
    extraction: str = "auto",
) -> tuple[MonitoringRun, pd.DataFrame]:
    agreement = load_agreement(agreement_pdf)
    covenants = extract_covenants(agreement, method=extraction)
    return monitor(covenants, tape_csv, facility_outstanding, as_of, agreement.name)
