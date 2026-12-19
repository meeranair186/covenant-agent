"""Regex baseline extractor.

This is deliberately the kind of extractor a team writes first: keyword +
number patterns, sentence by sentence. It is fast, free and deterministic, and
it works well on agreements that state thresholds as numerals ("85%"). It fails
on drafting variety: numbers written as words ("eighty-five percent"),
fractions ("one-tenth"), thresholds split across sentences, or distractor
numbers in the same sentence. The evaluation harness measures exactly that gap.
"""

from __future__ import annotations

import re

from covenant_monitor.models import Agreement, Covenant, CovenantType

PCT = r"(\d{1,3}(?:\.\d+)?)\s*(?:%|percent|per cent)"
SENT_SPLIT = re.compile(r"(?<=[.;:])\s+(?=[A-Z(])")
SUBCLAUSE = re.compile(r"\(([a-z]{1,3})\)\s")

# (type, required keywords (all must match, regex), value pattern, value kind)
PATTERNS: list[tuple[CovenantType, list[str], str, str]] = [
    (CovenantType.ADVANCE_RATE, [r"advance rate"], PCT, "pct"),
    (
        CovenantType.FACILITY_LIMIT,
        [r"(maximum|aggregate|total)\s+(facility amount|commitments?)"],
        r"\$\s?([\d,]+(?:\.\d+)?)\s*(million|billion)?",
        "usd",
    ),
    (
        CovenantType.ELIGIBILITY_MAX_DPD,
        [r"eligib", r"past due|delinquen"],
        r"(?:more than|in excess of|greater than|exceeding)\s+(\d{1,3})\s+days",
        "num",
    ),
    (CovenantType.ELIGIBILITY_MIN_FICO, [r"eligib", r"FICO"], r"\b([3-8]\d{2})\b", "num"),
    (
        CovenantType.ELIGIBILITY_MAX_REMAINING_TERM,
        [r"eligib", r"remaining term"],
        r"\(?(\d{1,3})\)?\s+months",
        "num",
    ),
    (CovenantType.CONCENTRATION_OBLIGOR, [r"obligor", r"exceed|concentration"], PCT, "pct"),
    (CovenantType.CONCENTRATION_STATE, [r"\bstate\b", r"exceed|concentration"], PCT, "pct"),
    (CovenantType.CONCENTRATION_INDUSTRY, [r"industry", r"exceed|concentration"], PCT, "pct"),
    (CovenantType.MAX_DELINQUENCY_RATIO, [r"delinquency ratio"], PCT, "pct"),
    (CovenantType.MAX_DEFAULT_RATIO, [r"default ratio"], PCT, "pct"),
    (CovenantType.MIN_WA_INTEREST_RATE, [r"weighted average (interest rate|coupon)"], PCT, "pct"),
]


def _parse_value(match: re.Match, kind: str) -> float:
    raw = match.group(1).replace(",", "")
    value = float(raw)
    if kind == "pct":
        return value / 100.0
    if kind == "usd":
        scale = (match.group(2) or "").lower() if match.lastindex and match.lastindex >= 2 else ""
        return value * {"million": 1e6, "billion": 1e9}.get(scale, 1)
    return value


def extract_rule_based(agreement: Agreement) -> list[Covenant]:
    found: dict[CovenantType, Covenant] = {}
    for section in agreement.sections:
        sentences = SENT_SPLIT.split(section.text)
        current_sub = ""
        for sent in sentences:
            sub = SUBCLAUSE.match(sent)
            if sub:
                current_sub = f"({sub.group(1)})"
            for ctype, keywords, value_pat, kind in PATTERNS:
                if ctype in found:
                    continue
                # Section titles count as context ("Eligibility Criteria" covers its list items).
                context = f"{section.title}. {sent}"
                if not all(re.search(k, context, re.IGNORECASE) for k in keywords):
                    continue
                m = re.search(value_pat, sent, re.IGNORECASE)
                if not m:
                    continue
                found[ctype] = Covenant.make(
                    ctype,
                    _parse_value(m, kind),
                    clause_ref=f"{section.ref}{current_sub}",
                    clause_text=sent.strip()[:600],
                    page=section.page,
                    confidence=0.6,
                    extracted_by="rule",
                )
    return list(found.values())
