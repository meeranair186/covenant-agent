"""One-page compliance summary.

Numbers and clause citations are always rendered by code from the check
results, so they cannot be hallucinated. If an LLM is available it writes only
the short narrative at the top, and that narrative is rejected (template used
instead) if it cites a section that is not in the results.
"""

from __future__ import annotations

import json
import logging
import re

from covenant_monitor.extraction.llm_client import LLMClient
from covenant_monitor.models import BorrowingBase, CheckResult, CheckStatus

log = logging.getLogger(__name__)

ICON = {
    CheckStatus.BREACH: "🔴 BREACH",
    CheckStatus.NEAR_MISS: "🟠 NEAR MISS",
    CheckStatus.PASS: "🟢 PASS",
    CheckStatus.NOT_EVALUATED: "⚪ N/A",
}
ORDER = [CheckStatus.BREACH, CheckStatus.NEAR_MISS, CheckStatus.PASS, CheckStatus.NOT_EVALUATED]


def _usd(v: float | None) -> str:
    if v is None:
        return "—"
    return f"-${-v:,.0f}" if v < 0 else f"${v:,.0f}"


def _val(v: float | None, unit: str) -> str:
    if v is None:
        return "—"
    return {"pct": f"{v:.2%}", "usd": _usd(v), "days": f"{v:g}d", "months": f"{v:g}m"}.get(
        unit, f"{v:,.0f}"
    )


def template_narrative(name: str, bb: BorrowingBase, checks: list[CheckResult]) -> str:
    breaches = [c for c in checks if c.status == CheckStatus.BREACH]
    near = [c for c in checks if c.status == CheckStatus.NEAR_MISS]
    parts = []
    if bb.availability < 0:
        parts.append(
            f"The facility has a **borrowing-base deficiency of {_usd(-bb.availability)}**: "
            f"outstanding advances of {_usd(bb.facility_outstanding)} exceed the "
            f"availability cap of {_usd(bb.availability_cap)}."
        )
    else:
        parts.append(
            f"Availability is {_usd(bb.availability)} against a cap of {_usd(bb.availability_cap)}."
        )
    if breaches:
        parts.append(
            f"{len(breaches)} covenant(s) are in breach: "
            + "; ".join(f"{c.covenant.type.value} ({c.covenant.clause_ref})" for c in breaches)
            + "."
        )
    if near:
        parts.append(
            f"{len(near)} near-miss(es) need watching: "
            + "; ".join(f"{c.covenant.type.value} ({c.covenant.clause_ref})" for c in near)
            + "."
        )
    if not breaches and not near:
        parts.append("All tested covenants pass with comfortable headroom.")
    return " ".join(parts)


def llm_narrative(llm: LLMClient, name: str, bb: BorrowingBase, checks: list[CheckResult]) -> str | None:
    payload = {
        "borrowing_base": bb.model_dump(mode="json"),
        "checks": [
            {
                "type": c.covenant.type.value,
                "status": c.status.value,
                "threshold": c.covenant.threshold,
                "actual": c.actual,
                "clause_ref": c.covenant.clause_ref,
                "detail": c.detail,
            }
            for c in checks
        ],
    }
    text = llm.complete(
        "You write concise credit-monitoring summaries for a fund's portfolio manager.",
        "Write 3-5 sentences summarising this month's covenant results for the facility "
        f"'{name}'. Lead with breaches and the borrowing-base position, then near-misses and "
        "what is driving them. Cite clauses exactly as given in clause_ref. Use only numbers "
        "present in the data. No headings or bullet points.\n\n" + json.dumps(payload, default=str),
    ).strip()
    allowed = {c.covenant.clause_ref.lower() for c in checks}
    allowed |= {re.sub(r"\(.*\)$", "", a) for a in allowed}
    cited = {m.lower() for m in re.findall(r"Section \d+(?:\.\d+)*(?:\([a-z]+\))?", text)}
    if not text or any(c not in allowed and re.sub(r"\(.*\)$", "", c) not in allowed for c in cited):
        log.warning("LLM narrative cited unknown clauses; falling back to template")
        return None
    return text


def build_summary(
    name: str,
    bb: BorrowingBase,
    checks: list[CheckResult],
    data_quality: dict,
    llm: LLMClient | None = None,
) -> str:
    narrative = None
    if llm is not None:
        try:
            narrative = llm_narrative(llm, name, bb, checks)
        except Exception as exc:  # network errors should not break the report
            log.warning("LLM narrative failed: %s", exc)
    narrative = narrative or template_narrative(name, bb, checks)

    lines = [
        f"# Covenant Compliance Summary — {name}",
        f"*As of {bb.as_of.isoformat()} · {bb.loan_count:,} loans · "
        f"{bb.eligible_count:,} eligible*",
        "",
        "## Overview",
        narrative,
        "",
        "## Borrowing base",
        "| Line | Amount |",
        "|---|---:|",
        f"| Total pool | {_usd(bb.total_pool_balance)} |",
        f"| Less: ineligible | ({_usd(bb.ineligible_balance)}) |",
        f"| Eligible pool | {_usd(bb.eligible_balance)} |",
        f"| Less: excess concentrations | ({_usd(bb.excess_concentration)}) |",
        f"| Adjusted eligible | {_usd(bb.adjusted_eligible_balance)} |",
        f"| × Advance rate | {bb.advance_rate:.1%} |",
        f"| **Borrowing base** | **{_usd(bb.borrowing_base)}** |",
        f"| Facility limit | {_usd(bb.facility_limit)} |",
        f"| Outstanding advances | {_usd(bb.facility_outstanding)} |",
        f"| **Availability** | **{_usd(bb.availability)}** |",
        "",
        "## Covenant results",
        "| Status | Covenant | Limit | Actual | Clause |",
        "|---|---|---:|---:|---|",
    ]
    for c in sorted(checks, key=lambda c: ORDER.index(c.status)):
        cov = c.covenant
        op = "≤" if cov.direction == "max" else "≥"
        actual = _usd(c.actual) if cov.type.value.startswith("eligibility") else _val(c.actual, cov.unit)
        lines.append(
            f"| {ICON[c.status]} | {cov.type.value} | {op} {_val(cov.threshold, cov.unit)} | "
            f"{actual} | {cov.clause_ref} |"
        )

    flagged = [c for c in checks if c.status in (CheckStatus.BREACH, CheckStatus.NEAR_MISS)]
    if flagged:
        lines += ["", "## Flagged items and governing clauses"]
        for c in flagged:
            lines.append(f"**{c.covenant.type.value} — {ICON[c.status]}.** {c.detail}")
            if c.offenders:
                top = ", ".join(
                    f"{o.get('obligor_name') or next(iter(o.values()))} ({o.get('share', 0):.1%})"
                    for o in c.offenders[:3]
                )
                lines.append(f"Largest exposures: {top}.")
            if c.covenant.clause_text:
                lines.append(f"> *{c.covenant.clause_ref}:* \"{c.covenant.clause_text[:300]}\"")
            lines.append("")

    issues = data_quality.get("issues", [])
    if issues:
        lines += ["## Data quality", *[f"- {i}" for i in issues[:6]]]
    return "\n".join(lines).strip() + "\n"
