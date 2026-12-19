"""Extraction accuracy: regex baseline vs LLM agent on the labelled eval set.

    python evals/run_extraction_eval.py                 # rule (+ llm if an API key is set)
    python evals/run_extraction_eval.py --methods rule
    python evals/run_extraction_eval.py --methods rule llm --limit 5

Writes evals/results/extraction_<method>.json and evals/results/extraction_report.md.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from covenant_monitor.config import get_settings
from covenant_monitor.evaluation import aggregate, score_agreement
from covenant_monitor.extraction.pdf_reader import load_agreement
from covenant_monitor.extraction.rule_extractor import extract_rule_based

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "eval_set"
OUT = ROOT / "evals" / "results"


def run_method(method: str, pdfs: list[Path]) -> dict:
    per_doc = []
    tokens_in = tokens_out = 0
    t0 = time.perf_counter()
    agent = None
    if method == "llm":
        from covenant_monitor.extraction.agent import CovenantExtractionAgent

        agent = CovenantExtractionAgent()
    for pdf in pdfs:
        labels = json.loads(pdf.with_suffix("").with_suffix(".labels.json").read_text())["covenants"]
        agreement = load_agreement(pdf)
        if method == "rule":
            covs = extract_rule_based(agreement)
            steps = 0
        else:
            res = agent.run(agreement)  # type: ignore[union-attr]
            covs, steps = res.covenants, res.steps
            tokens_in += res.input_tokens
            tokens_out += res.output_tokens
        scored = score_agreement(covs, labels)
        scored["agreement"] = pdf.stem
        scored["agent_steps"] = steps
        per_doc.append(scored)
        ok = sum(r["value_correct"] for r in scored["rows"])
        print(f"  [{method}] {pdf.stem}: {ok}/{len(scored['rows'])} exact"
              + (f", {len(scored['false_positive_types'])} FP" if scored["false_positive_types"] else ""))
    summary = aggregate(per_doc)
    summary.update({
        "method": method,
        "agreements": len(pdfs),
        "seconds": round(time.perf_counter() - t0, 1),
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
    })
    return {"summary": summary, "per_agreement": per_doc}


def write_report(results: dict[str, dict]) -> str:
    methods = list(results)
    s = {m: results[m]["summary"] for m in methods}
    head = "| Metric | " + " | ".join(methods) + " |\n|---|" + "---:|" * len(methods)
    rows = [
        ("Labelled covenants", "labels"),
        ("Exact-match precision", "exact_match_precision"),
        ("Exact-match recall", "exact_match_recall"),
        ("Exact-match F1", "exact_match_f1"),
        ("Covenant type found (recall)", "type_recall"),
        ("Found but wrong value", "wrong_value"),
        ("False-positive types", "false_positive_types"),
        ("Clause citation accuracy", "clause_accuracy_when_found"),
        ("Wall time (s)", "seconds"),
        ("Input tokens", "input_tokens"),
        ("Output tokens", "output_tokens"),
    ]
    lines = ["# Extraction evaluation", "",
             f"Eval set: {s[methods[0]]['agreements']} synthetic agreements in `data/eval_set/`.", "",
             head]
    lines += [f"| {label} | " + " | ".join(str(s[m][k]) for m in methods) + " |" for label, k in rows]
    lines += ["", "## Accuracy by drafting difficulty", "",
              "| Difficulty | " + " | ".join(methods) + " |", "|---|" + "---:|" * len(methods)]
    for d in ["easy", "medium", "hard"]:
        lines.append(f"| {d} | " + " | ".join(
            f"{s[m]['accuracy_by_difficulty'].get(d, 0):.0%}" for m in methods) + " |")
    lines += ["", "## Accuracy by covenant type", "",
              "| Type | " + " | ".join(methods) + " |", "|---|" + "---:|" * len(methods)]
    for t in s[methods[0]]["accuracy_by_type"]:
        lines.append(f"| {t} | " + " | ".join(
            f"{s[m]['accuracy_by_type'].get(t, 0):.0%}" for m in methods) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    methods = args.methods or (["rule", "llm"] if get_settings().llm_available else ["rule"])
    if "llm" in methods and not get_settings().llm_available:
        raise SystemExit("LLM method requested but no API key set. See .env.example.")

    pdfs = sorted(EVAL_DIR.glob("*.pdf"))[: args.limit]
    if not pdfs:
        raise SystemExit("No eval PDFs found. Run: python scripts/generate_data.py")
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for m in methods:
        results[m] = run_method(m, pdfs)
        (OUT / f"extraction_{m}.json").write_text(json.dumps(results[m], indent=2, default=str))
    report = write_report(results)
    (OUT / "extraction_report.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
