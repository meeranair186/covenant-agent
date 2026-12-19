"""Synthetic credit-agreement generator with ground-truth covenant labels.

Each agreement is rendered to PDF from clause templates at three difficulty
levels, mirroring the drafting variety seen in real warehouse facilities:

* easy   - numerals in the operative sentence ("shall not exceed 10%")
* medium - words with numerals, defined terms, "$150 million"
* hard   - words or fractions only ("one-tenth"), thresholds moved to a
           definition or schedule by cross-reference, synonyms that avoid the
           obvious keyword

Distractor sentences (fees, default interest, reporting triggers) add numbers
that are *not* covenants. Labels are written next to each PDF as JSON.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from covenant_monitor.models import CovenantType as T

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen " \
       "fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
FRACTIONS = {0.05: "one-twentieth", 0.10: "one-tenth", 0.20: "one-fifth", 0.25: "one-quarter",
             0.50: "one-half", 0.125: "one-eighth"}


def words(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else "-" + ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + words(rest))
    raise ValueError(n)


def pct_num(v: float) -> str:
    p = round(v * 100, 3)
    return f"{p:g}%"


def pct_words(v: float) -> str:
    p = round(v * 100, 3)
    whole = int(p)
    frac = round(p - whole, 3)
    w = words(whole)
    if frac == 0.5:
        w += " and one-half"
    return f"{w} percent"


def pct_frac(v: float) -> str:
    return FRACTIONS.get(round(v, 3), pct_words(v))


THRESHOLDS = {
    T.ADVANCE_RATE: [0.75, 0.80, 0.82, 0.85, 0.875, 0.90],
    T.FACILITY_LIMIT: [50e6, 75e6, 100e6, 125e6, 150e6, 200e6, 250e6],
    T.ELIGIBILITY_MAX_DPD: [30, 60, 90],
    T.ELIGIBILITY_MIN_FICO: [580, 600, 620, 640, 660],
    T.ELIGIBILITY_MAX_REMAINING_TERM: [36, 48, 60, 72, 84],
    T.CONCENTRATION_OBLIGOR: [0.05, 0.08, 0.10, 0.15],
    T.CONCENTRATION_STATE: [0.20, 0.25, 0.30, 0.35],
    T.CONCENTRATION_INDUSTRY: [0.25, 0.30, 0.40],
    T.MAX_DELINQUENCY_RATIO: [0.05, 0.06, 0.08, 0.10],
    T.MAX_DEFAULT_RATIO: [0.03, 0.04, 0.05],
    T.MIN_WA_INTEREST_RATE: [0.08, 0.10, 0.12, 0.14],
}

ALWAYS = [T.ADVANCE_RATE, T.FACILITY_LIMIT, T.ELIGIBILITY_MAX_DPD, T.CONCENTRATION_OBLIGOR]


@dataclass
class Draft:
    """Accumulates clause text per section plus labels."""

    defs: list[str] = field(default_factory=list)
    commitments: list[str] = field(default_factory=list)
    advances: list[str] = field(default_factory=list)
    eligibility: list[str] = field(default_factory=list)
    concentration: list[str] = field(default_factory=list)
    triggers: list[str] = field(default_factory=list)
    schedule: list[str] = field(default_factory=list)
    reporting: list[str] = field(default_factory=list)
    labels: list[dict] = field(default_factory=list)


SEC = {
    "defs": "Section 1.1",
    "commitments": "Section 2.1",
    "advances": "Section 2.2",
    "eligibility": "Section 5.1",
    "concentration": "Section 6.2",
    "triggers": "Section 7.1",
    "schedule": "Section 10.1",
}


def _sub(items: list[str]) -> str:
    return f"({'abcdefghijk'[len(items)]})"


def _add(d: Draft, bucket: str, text: str, ctype: T, value: float, difficulty: str,
         alt_refs: list[str] | None = None, label_bucket: str | None = None,
         sub_override: str | None = None) -> None:
    items = getattr(d, bucket)
    sub = sub_override if sub_override is not None else (
        _sub(items) if bucket in {"eligibility", "concentration", "triggers"} else "")
    items.append(f"{sub} {text}".strip())
    lb = label_bucket or bucket
    d.labels.append({
        "type": ctype.value,
        "threshold": value,
        "clause_ref": SEC[lb] + (sub if lb == bucket else ""),
        "alt_refs": alt_refs or [],
        "difficulty": difficulty,
    })


def draft_covenant(d: Draft, ctype: T, v: float, diff: str, rng: random.Random) -> None:
    if ctype == T.ADVANCE_RATE:
        if diff == "easy":
            _add(d, "advances", f"The Advance Rate shall be {pct_num(v)}.", ctype, v, diff)
        elif diff == "medium":
            _add(d, "advances", f"For purposes of this Agreement, the Advance Rate means "
                 f"{pct_words(v)} ({pct_num(v)}).", ctype, v, diff)
        elif rng.random() < 0.5:
            _add(d, "advances", f"The Lenders will fund Advances against Eligible Receivables "
                 f"up to {pct_words(v)} of the Adjusted Eligible Pool Balance.", ctype, v, diff)
        else:
            d.advances.append("The Advance Rate shall be the Applicable Percentage specified "
                              "in Schedule 1.")
            d.schedule.append(f"Applicable Percentage: {pct_words(v)}.")
            d.labels.append({"type": ctype.value, "threshold": v, "clause_ref": SEC["schedule"],
                             "alt_refs": [SEC["advances"]], "difficulty": diff})
    elif ctype == T.FACILITY_LIMIT:
        m = int(v / 1e6)
        if diff == "easy":
            t = f"The aggregate Commitments shall not exceed ${v:,.0f}."
        elif diff == "medium":
            t = f"The Maximum Facility Amount is ${m} million."
        else:
            t = (f"The Lenders' obligation to fund shall be capped at {words(m)} million dollars "
                 f"(the \"Facility Cap\").")
        _add(d, "commitments", t, ctype, v, diff)
    elif ctype == T.ELIGIBILITY_MAX_DPD:
        n = int(v)
        if diff == "easy":
            _add(d, "eligibility", f"no payment thereon is more than {n} days past due;", ctype, v, diff)
        elif diff == "medium":
            sub = _sub(d.eligibility)
            d.eligibility.append(f"{sub} it is not a Delinquent Receivable;")
            d.defs.append(f"\"Delinquent Receivable\" means any Receivable on which any payment "
                          f"is more than {words(n)} ({n}) days past due.")
            d.labels.append({"type": ctype.value, "threshold": v, "clause_ref": SEC["defs"],
                             "alt_refs": [SEC["eligibility"] + sub], "difficulty": diff})
        else:
            _add(d, "eligibility", f"no scheduled payment thereon has remained unpaid for longer "
                 f"than {words(n)} days;", ctype, v, diff)
    elif ctype == T.ELIGIBILITY_MIN_FICO:
        n = int(v)
        if diff == "easy":
            _add(d, "eligibility", f"the related Obligor had a FICO score of at least {n} at "
                 "origination;", ctype, v, diff)
        elif diff == "medium":
            _add(d, "eligibility", f"the related Obligor's FICO score at origination was "
                 f"{words(n)} or higher;", ctype, v, diff)
        else:
            sub = _sub(d.eligibility)
            d.eligibility.append(f"{sub} the related Obligor satisfies the Minimum Credit Score;")
            d.defs.append(f"\"Minimum Credit Score\" means a FICO score of {n}.")
            d.labels.append({"type": ctype.value, "threshold": v, "clause_ref": SEC["defs"],
                             "alt_refs": [SEC["eligibility"] + sub], "difficulty": diff})
    elif ctype == T.ELIGIBILITY_MAX_REMAINING_TERM:
        n = int(v)
        if diff == "easy":
            t = f"its remaining term to maturity does not exceed {n} months;"
        elif diff == "medium":
            t = f"it has a remaining term of no more than {words(n)} ({n}) months;"
        else:
            t = f"it matures no later than {words(n // 12)} years after the applicable " \
                "Determination Date;"
        _add(d, "eligibility", t, ctype, v, diff)
    elif ctype in (T.CONCENTRATION_OBLIGOR, T.CONCENTRATION_STATE, T.CONCENTRATION_INDUSTRY):
        who = {T.CONCENTRATION_OBLIGOR: ("any single Obligor", "Obligor"),
               T.CONCENTRATION_STATE: ("Obligors located in any one State", "State"),
               T.CONCENTRATION_INDUSTRY: ("Obligors in any one industry", "Industry")}[ctype]
        if diff == "easy":
            t = (f"the aggregate Outstanding Balance of Eligible Receivables owing by {who[0]} "
                 f"shall not exceed {pct_num(v)} of the Eligible Pool Balance;")
        elif diff == "medium":
            t = (f"{who[1]} Concentration Limit: {pct_words(v)} ({pct_num(v)}) of the Eligible "
                 "Pool Balance;")
        else:
            subject = {T.CONCENTRATION_OBLIGOR: "no single Obligor (together with its Affiliates)",
                       T.CONCENTRATION_STATE: "Receivables originated in any one State",
                       T.CONCENTRATION_INDUSTRY: "Receivables of Obligors in a single industry"}[ctype]
            t = f"{subject} may account for more than {pct_frac(v)} of the Eligible Pool Balance;"
            if ctype == T.CONCENTRATION_OBLIGOR:
                t = t.replace("may account", "may at any time account")
            else:
                t = t.replace("may account for more than", "may not represent more than")
        _add(d, "concentration", t, ctype, v, diff)
    elif ctype == T.MAX_DELINQUENCY_RATIO:
        if diff == "easy":
            t = f"the Delinquency Ratio for any Determination Date exceeds {pct_num(v)};"
        elif diff == "medium":
            t = f"the Delinquency Ratio exceeds {pct_words(v)} ({pct_num(v)}) as of any Determination Date;"
        else:
            t = (f"Receivables that are thirty (30) or more days past due represent more than "
                 f"{pct_frac(v)} of the Pool Balance;")
        _add(d, "triggers", t, ctype, v, diff)
    elif ctype == T.MAX_DEFAULT_RATIO:
        if diff in ("easy", "medium"):
            t = f"the Default Ratio exceeds {pct_num(v)};"
        else:
            t = f"Defaulted Receivables exceed {pct_words(v)} of the Pool Balance;"
        _add(d, "triggers", t, ctype, v, diff)
    elif ctype == T.MIN_WA_INTEREST_RATE:
        if diff in ("easy", "medium"):
            t = f"the weighted average interest rate of the Eligible Receivables is less than {pct_num(v)};"
        else:
            t = f"the balance-weighted coupon of the Eligible Receivables falls below {pct_words(v)};"
        _add(d, "triggers", t, ctype, v, diff)


def build_agreement(
    seed: int,
    difficulty_mix: tuple[float, float, float] = (0.45, 0.30, 0.25),
    include_all: bool = False,
    trap: bool | None = None,
):
    rng = random.Random(seed)
    borrower = rng.choice(["Northwind", "Harbor", "Bluestone", "Cedar Point", "Summit", "Ironclad",
                           "Meridian", "Lakeshore", "Redwood", "Granite"]) + " " + rng.choice(
        ["Receivables Funding", "Credit Trust", "Finance SPV", "Asset Funding"]) + " LLC"
    lender = rng.choice(["Atlas Bank, N.A.", "Pinnacle Capital Partners", "Keystone Credit Fund LP"])
    d = Draft()
    types = ALWAYS + [t for t in T if t not in ALWAYS and (include_all or rng.random() < 0.65)]
    for ctype in types:
        diff = rng.choices(["easy", "medium", "hard"], weights=difficulty_mix)[0]
        draft_covenant(d, ctype, rng.choice(THRESHOLDS[ctype]), diff, rng)

    trap = (rng.random() < 0.5) if trap is None else trap
    if trap:
        d.reporting.append("The Servicer shall promptly report any Obligor whose Outstanding "
                           "Balance has increased by more than 25% since the prior Determination "
                           "Date; such report shall not by itself constitute a concentration test.")
    meta = {"name": f"agreement_{seed:03d}", "borrower": borrower, "lender": lender,
            "has_trap": trap, "covenants": d.labels}
    return d, meta


def _sections(d: Draft, borrower: str, lender: str) -> list[tuple[str, str, list[str]]]:
    defs = [
        "\"Business Day\" means any day other than a Saturday, Sunday or day on which banks in "
        "New York are authorized to close.",
        "\"Eligible Pool Balance\" means the aggregate Outstanding Balance of all Eligible "
        "Receivables.",
        "\"Determination Date\" means the last calendar day of each month.",
        *d.defs,
    ]
    return [
        ("Section 1.1", "Definitions", defs),
        ("Section 1.2", "Interpretation", [
            "Headings are for convenience only. References to any agreement include amendments "
            "made in accordance with its terms. Unless otherwise stated, amounts are in U.S. dollars."]),
        ("Section 2.1", "The Commitments", [
            f"Subject to the terms hereof, {lender} agrees to make Advances to the Borrower from "
            "time to time during the Revolving Period.", *d.commitments]),
        ("Section 2.2", "Advances", [
            "The aggregate principal amount of Advances outstanding shall not at any time exceed "
            "the lesser of the Borrowing Base and the aggregate Commitments.", *d.advances]),
        ("Section 2.5", "Interest and Fees", [
            "Advances shall bear interest at Term SOFR plus 3.25% per annum. Upon an Event of "
            "Default, interest shall accrue at 2.00% per annum above the rate otherwise applicable. "
            "The Borrower shall pay an unused fee of 0.50% per annum on the undrawn Commitments."]),
        ("Section 4.1", "Reporting", [
            "On or before the fifteenth (15th) day of each month, the Servicer shall deliver a "
            "Monthly Report including a loan-level data tape as of the Determination Date.",
            *d.reporting]),
        ("Section 5.1", "Eligibility Criteria", [
            "A Receivable shall be an Eligible Receivable only if, as of the date of determination:",
            *d.eligibility]),
        ("Section 6.1", "Borrowing Base", [
            "The Borrowing Base equals the Advance Rate multiplied by the Eligible Pool Balance "
            "less any Excess Concentration Amounts."]),
        ("Section 6.2", "Concentration Limits", [
            "The following limits apply, and any amount in excess thereof shall be an Excess "
            "Concentration Amount:", *d.concentration] if d.concentration else [
            "No concentration limits apply other than those set forth in Schedule 1."]),
        ("Section 7.1", "Amortization Events", [
            "Each of the following shall constitute an Amortization Event:", *d.triggers]
            if d.triggers else ["No performance-based Amortization Events are specified."]),
        ("Section 8.1", "Events of Default", [
            "An Event of Default occurs if the Borrower fails to pay any amount within five (5) "
            "Business Days of its due date, or if a Borrowing Base Deficiency is not cured within "
            "two (2) Business Days."]),
        ("Section 9.4", "Governing Law", [
            "This Agreement shall be governed by the laws of the State of New York."]),
        ("Section 10.1", "Schedule 1 Applicable Percentages",
         d.schedule or ["Intentionally omitted."]),
    ]


def render_pdf(d: Draft, meta: dict, path: Path) -> None:
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontName="Times-Roman", fontSize=10.5,
                          leading=14, spaceAfter=6)
    head = ParagraphStyle("head", parent=body, fontName="Times-Bold", spaceBefore=10)
    title = ParagraphStyle("title", parent=ss["Title"], fontName="Times-Bold", fontSize=15)

    story = [
        Paragraph("LOAN AND SECURITY AGREEMENT", title),
        Paragraph(f"among {meta['borrower']}, as Borrower, and {meta['lender']}, as Lender and "
                  "Administrative Agent", body),
        Spacer(1, 0.2 * inch),
    ]
    for ref, sec_title, paras in _sections(d, meta["borrower"], meta["lender"]):
        story.append(Paragraph(f"{ref} {sec_title}.", head))
        for p in paras:
            story.append(Paragraph(p.replace("&", "&amp;"), body))

    def footer(canvas, doc):
        canvas.setFont("Times-Roman", 8)
        canvas.drawString(inch, 0.5 * inch, f"{meta['name']} - Page {doc.page}")

    SimpleDocTemplate(str(path), pagesize=LETTER, leftMargin=inch, rightMargin=inch,
                      topMargin=inch, bottomMargin=inch).build(
        story, onFirstPage=footer, onLaterPages=footer)


def generate_eval_set(out_dir: Path, n: int = 15, start_seed: int = 1) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    metas = []
    for seed in range(start_seed, start_seed + n):
        d, meta = build_agreement(seed)
        render_pdf(d, meta, out_dir / f"{meta['name']}.pdf")
        (out_dir / f"{meta['name']}.labels.json").write_text(json.dumps(meta, indent=2))
        metas.append(meta)
    return metas
