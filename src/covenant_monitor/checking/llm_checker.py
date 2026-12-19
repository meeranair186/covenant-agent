"""LLM-based covenant checking, used only as a comparison against the rule engine.

The LLM receives the covenants and the raw (cleaned) loan tape as CSV and is
asked to compute each metric and a status. This is the "just ask the model"
approach. ``evals/compare_checkers.py`` measures how it degrades with tape size
versus the deterministic engine, which is the point: the LLM earns its keep
reading prose, not doing arithmetic over thousands of rows.
"""

from __future__ import annotations

import json
import re
import time

import pandas as pd

from covenant_monitor.extraction.llm_client import LLMClient
from covenant_monitor.models import Covenant

SYSTEM = """You are a credit analyst testing covenants on a loan tape. Compute each \
metric exactly from the data provided and return ONLY a JSON object, no prose."""

INSTRUCTIONS = """Definitions:
- Eligible loans: status not charged_off/defaulted, outstanding_balance > 0, \
remaining_term_months >= 0, and meeting every eligibility_* covenant below.
- advance_rate: actual = facility_outstanding / (eligible balance - excess concentrations).
- facility_limit: actual = facility_outstanding.
- concentration_*: actual = largest single group's share of the eligible balance.
- max_delinquency_ratio: balance with days_past_due >= 30 / total balance (all loans).
- max_default_ratio: balance with days_past_due >= 90 or charged off / total balance.
- min_wa_interest_rate: balance-weighted interest_rate over eligible loans.
- eligibility_*: actual = total balance excluded by that criterion.
Status: "breach" if the limit is violated, "near_miss" if within {buffer:.0%} of it, else "pass". \
Eligibility covenants are always "pass".

facility_outstanding = {outstanding}

Covenants (percentages as fractions):
{covenants}

Loan tape ({n} rows, CSV):
{csv}

Return: {{"<covenant type>": {{"actual": <number>, "status": "pass|near_miss|breach"}}, ...}}"""

TAPE_COLS = [
    "loan_id", "obligor_id", "state", "industry", "outstanding_balance", "interest_rate",
    "days_past_due", "fico", "status", "remaining_term_months",
]


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


def check_with_llm(
    loans: pd.DataFrame,
    covenants: list[Covenant],
    facility_outstanding: float,
    llm: LLMClient,
    near_miss_buffer: float = 0.10,
) -> tuple[dict, dict]:
    """Returns (results_by_type, telemetry)."""
    cov_lines = "\n".join(
        f"- {c.type.value}: {c.direction} {c.threshold:g} ({c.unit})" for c in covenants
    )
    csv = loans[TAPE_COLS].round(4).to_csv(index=False)
    prompt = INSTRUCTIONS.format(
        buffer=near_miss_buffer, outstanding=facility_outstanding, covenants=cov_lines,
        n=len(loans), csv=csv,
    )
    t0 = time.perf_counter()
    resp = llm.chat(SYSTEM, [{"role": "user", "content": prompt}], [])
    latency = time.perf_counter() - t0
    return _parse_json(resp.text), {
        "latency_s": round(latency, 2),
        "input_tokens": resp.input_tokens,
        "output_tokens": resp.output_tokens,
        "prompt_chars": len(prompt),
    }
