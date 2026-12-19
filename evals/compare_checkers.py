"""Rule-based vs LLM covenant *checking*: when does the complex model earn its keep?

Part A (always runs): deterministic engine latency from 1k to 100k loans.
Part B (needs an API key): the LLM is handed the same tape as CSV and asked to
compute every covenant metric. Its answers are scored against the rule engine,
whose arithmetic is pinned by hand-computed unit tests.

    python evals/compare_checkers.py
    python evals/compare_checkers.py --llm-sizes 50 200 500
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

from covenant_monitor.checking.llm_checker import check_with_llm
from covenant_monitor.checking.rule_engine import check_covenants
from covenant_monitor.config import get_settings
from covenant_monitor.models import Covenant, CovenantType
from covenant_monitor.pipeline.borrowing_base import compute_borrowing_base
from covenant_monitor.pipeline.eligibility import apply_eligibility
from covenant_monitor.pipeline.loan_tape import clean_loan_tape
from covenant_monitor.synthetic.loan_tapes import generate_loan_tape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evals" / "results"
AS_OF = date(2026, 11, 30)


def sample_covenants() -> list[Covenant]:
    meta = json.loads((ROOT / "data/samples/sample_agreement.labels.json").read_text())
    return [Covenant.make(CovenantType(c["type"]), c["threshold"], clause_ref=c["clause_ref"])
            for c in meta["covenants"]]


def rule_pipeline(raw: pd.DataFrame, covs: list[Covenant], outstanding_util: float = 0.95):
    t0 = time.perf_counter()
    loans, _ = clean_loan_tape(raw.astype(str), as_of=pd.Timestamp(AS_OF))
    loans = apply_eligibility(loans, covs)
    bb0 = compute_borrowing_base(loans, covs, 0.0, AS_OF)
    outstanding = round(bb0.availability_cap * outstanding_util, 2)
    bb = compute_borrowing_base(loans, covs, outstanding, AS_OF)
    checks = check_covenants(loans, covs, bb)
    return loans, outstanding, checks, time.perf_counter() - t0


def part_a(covs: list[Covenant], sizes: list[int]) -> list[dict]:
    rows = []
    for n in sizes:
        raw = generate_loan_tape(n, AS_OF, "watch", seed=n)
        _, _, checks, secs = rule_pipeline(raw, covs)
        rows.append({"loans": n, "seconds": round(secs, 3), "covenants_checked": len(checks)})
        print(f"  rule engine, {n:>7,} loans: {secs:.3f}s")
    return rows


def part_b(covs: list[Covenant], sizes: list[int]) -> list[dict]:
    from covenant_monitor.extraction.llm_client import get_llm_client

    llm = get_llm_client()
    rows = []
    for n in sizes:
        raw = generate_loan_tape(n, AS_OF, "watch", seed=1000 + n, messy=False)
        loans, outstanding, checks, rule_secs = rule_pipeline(raw, covs)
        llm_out, tel = check_with_llm(loans, covs, outstanding, llm)
        agree = errs = scored = 0
        detail = []
        for c in checks:
            t = c.covenant.type.value
            got = llm_out.get(t, {})
            if c.actual is None:
                continue
            scored += 1
            same = got.get("status") == c.status.value
            agree += same
            rel = None
            if isinstance(got.get("actual"), (int, float)) and c.actual:
                rel = abs(got["actual"] - c.actual) / abs(c.actual)
                errs += rel > 0.01
            else:
                errs += 1
            detail.append({"type": t, "rule_actual": c.actual, "llm_actual": got.get("actual"),
                           "rule_status": c.status.value, "llm_status": got.get("status"),
                           "rel_error": rel})
        rows.append({
            "loans": n,
            "status_agreement": round(agree / scored, 3) if scored else None,
            "metrics_off_by_more_than_1pct": errs,
            "covenants": scored,
            "llm_latency_s": tel["latency_s"],
            "rule_latency_s": round(rule_secs, 3),
            "input_tokens": tel["input_tokens"],
            "output_tokens": tel["output_tokens"],
            "detail": detail,
        })
        print(f"  LLM checker, {n:>5} loans: status agreement {agree}/{scored}, "
              f"{errs} metrics >1% off, {tel['input_tokens']:,} input tokens, {tel['latency_s']}s")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule-sizes", nargs="+", type=int, default=[1_000, 10_000, 100_000])
    ap.add_argument("--llm-sizes", nargs="+", type=int, default=[50, 200, 500])
    args = ap.parse_args()
    covs = sample_covenants()
    OUT.mkdir(parents=True, exist_ok=True)

    print("Part A: deterministic engine scalability")
    result = {"rule_scalability": part_a(covs, args.rule_sizes), "llm_vs_rule": None}
    if get_settings().llm_available:
        print("Part B: LLM checking vs rule engine")
        result["llm_vs_rule"] = part_b(covs, args.llm_sizes)
    else:
        print("Part B skipped: set ANTHROPIC_API_KEY or OPENAI_API_KEY to run the LLM comparison.",
              file=sys.stderr)

    (OUT / "checker_comparison.json").write_text(json.dumps(result, indent=2, default=str))
    lines = ["# Rule engine vs LLM checking", "", "## Deterministic engine scalability", "",
             "| Loans | Seconds (clean + eligibility + BB + checks) |", "|---:|---:|"]
    lines += [f"| {r['loans']:,} | {r['seconds']} |" for r in result["rule_scalability"]]
    if result["llm_vs_rule"]:
        lines += ["", "## LLM checking accuracy (rule engine = ground truth)", "",
                  "| Loans | Status agreement | Metrics >1% off | LLM latency (s) | Input tokens |",
                  "|---:|---:|---:|---:|---:|"]
        lines += [f"| {r['loans']} | {r['status_agreement']:.0%} | {r['metrics_off_by_more_than_1pct']}"
                  f"/{r['covenants']} | {r['llm_latency_s']} | {r['input_tokens']:,} |"
                  for r in result["llm_vs_rule"]]
    (OUT / "checker_comparison.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
