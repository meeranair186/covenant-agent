from __future__ import annotations

import json

import pytest
from conftest import AGREEMENT_TEXT, ROOT

from covenant_monitor.evaluation import aggregate, score_agreement
from covenant_monitor.extraction.agent import CovenantExtractionAgent
from covenant_monitor.extraction.llm_client import LLMResponse, ScriptedLLM, ToolCall
from covenant_monitor.extraction.pdf_reader import agreement_from_text, load_agreement
from covenant_monitor.extraction.rule_extractor import extract_rule_based
from covenant_monitor.models import CovenantType as T
from covenant_monitor.reporting.summary import llm_narrative
from covenant_monitor.synthetic.agreements import build_agreement, pct_frac, pct_words, render_pdf, words


@pytest.fixture
def agreement():
    return agreement_from_text("test", AGREEMENT_TEXT)


def test_sections_segmented(agreement):
    refs = [s.ref for s in agreement.sections]
    assert refs[:3] == ["Preamble", "Section 1.1", "Section 2.1"]
    assert "Section 7.1" in refs


def test_rule_extractor_easy_and_misses(agreement):
    found = {c.type: c for c in extract_rule_based(agreement)}
    assert found[T.ADVANCE_RATE].threshold == pytest.approx(0.85)
    assert found[T.FACILITY_LIMIT].threshold == 100_000_000
    assert found[T.ELIGIBILITY_MIN_FICO].threshold == 620
    assert found[T.ELIGIBILITY_MIN_FICO].clause_ref == "Section 5.1(b)"
    assert found[T.CONCENTRATION_STATE].threshold == pytest.approx(0.25)
    assert found[T.MAX_DELINQUENCY_RATIO].threshold == pytest.approx(0.06)
    # The baseline cannot read "one-tenth" or follow the defined term. Worse, it grabs the
    # state limit sentence ("...owing by Obligors located in any one State...25%") as the obligor
    # limit: a confidently wrong value, which is exactly what the eval's "wrong value" row counts.
    assert found[T.CONCENTRATION_OBLIGOR].threshold == pytest.approx(0.25)
    assert T.ELIGIBILITY_MAX_DPD not in found


def _call(i, name, **args):
    return ToolCall(id=f"c{i}", name=name, arguments=args)


def test_agent_loop_records_validates_and_finishes(agreement):
    script = [
        LLMResponse(tool_calls=[_call(1, "list_sections")]),
        LLMResponse(tool_calls=[_call(2, "read_section", ref="Section 6.2")]),
        # Hallucinated quote -> must be rejected.
        LLMResponse(tool_calls=[_call(3, "record_covenant", type="concentration_obligor", threshold=0.1,
                                      clause_ref="Section 6.2(a)",
                                      supporting_quote="no Obligor may exceed ten percent")]),
        # Corrected, and a percentage given as 10 instead of 0.10 gets normalised.
        LLMResponse(tool_calls=[
            _call(4, "record_covenant", type="concentration_obligor", threshold=10,
                  clause_ref="Section 6.2(a)",
                  supporting_quote="may at any time account for more than one-tenth of the Eligible Pool Balance"),
            _call(5, "record_covenant", type="eligibility_max_dpd", threshold=60, clause_ref="Section 1.1",
                  supporting_quote="any payment is more than sixty (60) days past due"),
        ]),
        LLMResponse(tool_calls=[_call(6, "finish", notes="done")]),
    ]
    llm = ScriptedLLM(script)
    result = CovenantExtractionAgent(llm=llm, max_steps=10).run(agreement)
    assert result.finished
    found = {c.type: c for c in result.covenants}
    assert found[T.CONCENTRATION_OBLIGOR].threshold == pytest.approx(0.10)
    assert found[T.ELIGIBILITY_MAX_DPD].threshold == 60
    assert found[T.ELIGIBILITY_MAX_DPD].extracted_by == "llm"
    rejected = [t for t in result.trace if t["step"] == 3][0]
    assert rejected["result"].startswith("ERROR: supporting_quote not found")
    # Tool results are fed back to the model.
    assert any(m["role"] == "tool" for m in llm.calls[-1])


def test_agent_rejects_out_of_range(agreement):
    agent = CovenantExtractionAgent(llm=ScriptedLLM([]), max_steps=1)
    msg = agent._record({"type": "eligibility_min_fico", "threshold": 9000, "clause_ref": "Section 5.1",
                         "supporting_quote": "had a FICO score of at least 620"}, agreement, {})
    assert "out of range" in msg


def test_number_words():
    assert words(87) == "eighty-seven"
    assert words(640) == "six hundred forty"
    assert pct_words(0.875) == "eighty-seven and one-half percent"
    assert pct_frac(0.10) == "one-tenth"


def test_pdf_round_trip_matches_labels(tmp_path):
    d, meta = build_agreement(5, difficulty_mix=(1, 0, 0), trap=False)  # all easy
    pdf = tmp_path / "a.pdf"
    render_pdf(d, meta, pdf)
    agreement = load_agreement(pdf)
    scored = score_agreement(extract_rule_based(agreement), meta["covenants"])
    summary = aggregate([scored])
    assert summary["exact_match_recall"] == 1.0
    assert summary["clause_accuracy_when_found"] == 1.0


def test_eval_set_labels_exist():
    labels = sorted((ROOT / "data/eval_set").glob("*.labels.json"))
    assert len(labels) >= 10
    meta = json.loads(labels[0].read_text())
    assert {"type", "threshold", "clause_ref"} <= set(meta["covenants"][0])


def test_llm_narrative_rejects_unknown_citation(small_tape, small_covenants):
    from datetime import date

    from covenant_monitor.service import monitor

    run, _ = monitor(small_covenants, small_tape, 700, date(2026, 11, 30), llm_summary=False)
    bad = ScriptedLLM([LLMResponse(text="Breach under Section 9.9(z).")])
    assert llm_narrative(bad, "x", run.borrowing_base, run.checks) is None
    good = ScriptedLLM([LLMResponse(text="The obligor limit in Section 6.2(a) is breached.")])
    assert llm_narrative(good, "x", run.borrowing_base, run.checks).startswith("The obligor")
