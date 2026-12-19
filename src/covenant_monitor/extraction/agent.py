"""LLM agent that reads a credit agreement and records covenants as structured rules.

The agent never sees the whole agreement at once. It navigates with tools
(list sections, search, read a section) and writes each covenant through
``record_covenant``, which *validates* it: the supporting quote must appear
verbatim in the cited section, and the threshold must be in range for its
type. Invalid records come back as tool errors, so the model corrects itself
instead of silently hallucinating a clause.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from covenant_monitor.config import get_settings
from covenant_monitor.extraction.llm_client import LLMClient, ToolCall, ToolSpec, get_llm_client
from covenant_monitor.models import TYPE_DEFAULTS, Agreement, Covenant, CovenantType

SYSTEM_PROMPT = """You are a structured-credit analyst. You read asset-based credit \
agreements (warehouse / receivables facilities) and extract every covenant that can be \
tested against a monthly loan tape.

Covenant types you may record:
{type_list}

Rules:
- Use the tools to navigate. Start with list_sections, then read the sections that \
define eligibility, the borrowing base, concentration limits and performance triggers.
- Record each covenant once with record_covenant. Cite the section (e.g. "Section 6.2(b)") \
and copy a short supporting quote *verbatim* from that section.
- Percentages are fractions: 85% -> 0.85, "one-tenth" -> 0.10. USD amounts are plain \
numbers: "$150 million" -> 150000000. Days, months and FICO scores are plain numbers.
- Ignore numbers that are not thresholds (default interest rates, fees, notice periods).
- If a threshold is defined by cross-reference (e.g. "the percentage set forth in \
Schedule 1"), follow the reference and record the actual number.
- When you have recorded everything, call finish.
"""

TYPE_HINTS = {
    CovenantType.ADVANCE_RATE: "share of the eligible pool that can be advanced",
    CovenantType.FACILITY_LIMIT: "maximum facility amount / aggregate commitments (USD)",
    CovenantType.ELIGIBILITY_MAX_DPD: "a receivable is ineligible if more than N days past due",
    CovenantType.ELIGIBILITY_MIN_FICO: "a receivable is ineligible if obligor FICO is below N",
    CovenantType.ELIGIBILITY_MAX_REMAINING_TERM: "ineligible if remaining term exceeds N months",
    CovenantType.CONCENTRATION_OBLIGOR: "max share of the eligible pool owed by one obligor",
    CovenantType.CONCENTRATION_STATE: "max share of the eligible pool in one US state",
    CovenantType.CONCENTRATION_INDUSTRY: "max share of the eligible pool in one industry",
    CovenantType.MAX_DELINQUENCY_RATIO: "30+ days past due balance / pool balance, maximum",
    CovenantType.MAX_DEFAULT_RATIO: "defaulted (90+ DPD or charged-off) balance / pool, maximum",
    CovenantType.MIN_WA_INTEREST_RATE: "weighted-average interest rate of the pool, minimum",
}

THRESHOLD_RANGES = {
    "pct": (0.0, 1.0),
    "usd": (1e4, 1e11),
    "days": (1, 365),
    "score": (300, 850),
    "months": (1, 600),
}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


@dataclass
class AgentResult:
    covenants: list[Covenant]
    trace: list[dict] = field(default_factory=list)
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    finished: bool = False


class CovenantExtractionAgent:
    def __init__(self, llm: LLMClient | None = None, max_steps: int | None = None):
        self.llm = llm or get_llm_client()
        self.max_steps = max_steps or get_settings().max_agent_steps

    # ---------------------------------------------------------------- tools
    @staticmethod
    def tool_specs() -> list[ToolSpec]:
        return [
            ToolSpec(
                "list_sections",
                "List every section of the agreement with its reference, title and a preview.",
                {"type": "object", "properties": {}},
            ),
            ToolSpec(
                "read_section",
                "Return the full text of one section, e.g. 'Section 6.2'.",
                {
                    "type": "object",
                    "properties": {"ref": {"type": "string"}},
                    "required": ["ref"],
                },
            ),
            ToolSpec(
                "search_agreement",
                "Keyword search across the agreement. Returns matching sections with snippets.",
                {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            ),
            ToolSpec(
                "record_covenant",
                "Record one covenant as a structured rule. Validated against the agreement.",
                {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": [t.value for t in CovenantType]},
                        "threshold": {"type": "number"},
                        "clause_ref": {"type": "string", "description": "e.g. Section 6.2(b)"},
                        "supporting_quote": {
                            "type": "string",
                            "description": "Verbatim text from the cited section, 5-60 words",
                        },
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    },
                    "required": ["type", "threshold", "clause_ref", "supporting_quote"],
                },
            ),
            ToolSpec(
                "finish",
                "Call when every testable covenant has been recorded.",
                {"type": "object", "properties": {"notes": {"type": "string"}}},
            ),
        ]

    def _find_section(self, agreement: Agreement, ref: str):
        base = re.sub(r"\([a-z]+\)$", "", ref.strip()).strip()
        for s in agreement.sections:
            if _norm(s.ref) == _norm(base) or _norm(s.title) == _norm(base):
                return s
        # tolerate "6.2" without the word Section
        for s in agreement.sections:
            if s.ref.endswith(" " + base):
                return s
        return None

    def _execute(
        self, call: ToolCall, agreement: Agreement, recorded: dict[CovenantType, Covenant]
    ) -> str:
        args = call.arguments or {}
        if call.name == "list_sections":
            return json.dumps(
                [{"ref": s.ref, "title": s.title, "preview": s.text[:140]} for s in agreement.sections]
            )
        if call.name == "read_section":
            s = self._find_section(agreement, args.get("ref", ""))
            if not s:
                return f"ERROR: no section '{args.get('ref')}'. Call list_sections."
            return f"{s.ref} {s.title} (page {s.page})\n{s.text}"
        if call.name == "search_agreement":
            terms = [t for t in _norm(args.get("query", "")).split() if len(t) > 2]
            hits = []
            for s in agreement.sections:
                body = _norm(s.text)
                score = sum(body.count(t) for t in terms)
                if score:
                    i = min((body.find(t) for t in terms if t in body), default=0)
                    hits.append((score, s.ref, s.title, s.text[max(0, i - 80) : i + 220]))
            hits.sort(reverse=True)
            return json.dumps([{"ref": r, "title": t, "snippet": sn} for _, r, t, sn in hits[:6]])
        if call.name == "record_covenant":
            return self._record(args, agreement, recorded)
        if call.name == "finish":
            return "OK"
        return f"ERROR: unknown tool {call.name}"

    def _record(
        self, args: dict, agreement: Agreement, recorded: dict[CovenantType, Covenant]
    ) -> str:
        try:
            ctype = CovenantType(args["type"])
        except (KeyError, ValueError):
            return f"ERROR: invalid type {args.get('type')!r}."
        section = self._find_section(agreement, str(args.get("clause_ref", "")))
        if section is None:
            return f"ERROR: clause_ref {args.get('clause_ref')!r} does not match any section."
        quote = str(args.get("supporting_quote", ""))
        if len(_norm(quote)) < 10 or _norm(quote) not in _norm(section.text):
            return (
                f"ERROR: supporting_quote not found verbatim in {section.ref}. "
                "Re-read the section and copy the exact words."
            )
        _, unit = TYPE_DEFAULTS[ctype]
        try:
            threshold = float(args["threshold"])
        except (KeyError, TypeError, ValueError):
            return "ERROR: threshold must be a number."
        note = ""
        if unit == "pct" and 1 < threshold <= 100:
            threshold /= 100.0
            note = " (converted percentage to fraction)"
        lo, hi = THRESHOLD_RANGES[unit]
        if not lo <= threshold <= hi:
            return f"ERROR: threshold {threshold} out of range for unit {unit} [{lo}, {hi}]."
        recorded[ctype] = Covenant.make(
            ctype,
            threshold,
            clause_ref=str(args["clause_ref"]).strip(),
            clause_text=quote.strip(),
            page=section.page,
            confidence=args.get("confidence"),
            extracted_by="llm",
        )
        return f"Recorded {ctype.value} = {threshold}{note}."

    # ----------------------------------------------------------------- loop
    def run(self, agreement: Agreement) -> AgentResult:
        type_list = "\n".join(f"- {t.value}: {TYPE_HINTS[t]}" for t in CovenantType)
        system = SYSTEM_PROMPT.format(type_list=type_list)
        history: list[dict] = [
            {
                "role": "user",
                "content": f"Extract all testable covenants from the agreement '{agreement.name}'. "
                f"It has {len(agreement.sections)} sections.",
            }
        ]
        recorded: dict[CovenantType, Covenant] = {}
        result = AgentResult(covenants=[])
        tools = self.tool_specs()

        for step in range(1, self.max_steps + 1):
            resp = self.llm.chat(system, history, tools)
            result.steps = step
            result.input_tokens += resp.input_tokens
            result.output_tokens += resp.output_tokens
            history.append({"role": "assistant", "text": resp.text, "tool_calls": resp.tool_calls})
            if not resp.tool_calls:
                # Model answered in prose; nudge once, then stop.
                if step > 1 and recorded:
                    break
                history.append(
                    {"role": "user", "content": "Use the tools: record covenants, then finish."}
                )
                continue
            outputs = []
            done = False
            for call in resp.tool_calls:
                out = self._execute(call, agreement, recorded)
                result.trace.append({"step": step, "tool": call.name, "args": call.arguments,
                                     "result": out[:300]})
                outputs.append((call.id, out))
                done = done or call.name == "finish"
            history.append({"role": "tool", "results": outputs})
            if done:
                result.finished = True
                break

        result.covenants = list(recorded.values())
        return result


def extract_with_llm(agreement: Agreement, llm: LLMClient | None = None) -> AgentResult:
    return CovenantExtractionAgent(llm=llm).run(agreement)
