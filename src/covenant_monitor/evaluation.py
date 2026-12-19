"""Scoring extracted covenants against hand-labelled ground truth."""

from __future__ import annotations

import re
from collections import defaultdict

from covenant_monitor.models import Covenant


def _section(ref: str) -> str:
    return re.sub(r"\s*\([a-z]+\)$", "", (ref or "").strip()).lower()


def threshold_match(pred: float, gold: float) -> bool:
    return abs(pred - gold) <= max(1e-6, 1e-4 * abs(gold))


def score_agreement(pred: list[Covenant], labels: list[dict]) -> dict:
    gold = {lab["type"]: lab for lab in labels}
    predicted = {c.type.value: c for c in pred}
    rows = []
    for t, lab in gold.items():
        c = predicted.get(t)
        ok_val = c is not None and threshold_match(c.threshold, lab["threshold"])
        refs = {_section(lab["clause_ref"]), *(_section(r) for r in lab.get("alt_refs", []))}
        ok_clause = c is not None and _section(c.clause_ref) in refs
        rows.append({
            "type": t, "difficulty": lab.get("difficulty", "?"), "gold": lab["threshold"],
            "pred": c.threshold if c else None, "found": c is not None,
            "value_correct": ok_val, "clause_correct": ok_clause,
        })
    false_pos = [t for t in predicted if t not in gold]
    return {"rows": rows, "false_positive_types": false_pos}


def aggregate(results: list[dict]) -> dict:
    rows = [r for res in results for r in res["rows"]]
    fp_types = sum(len(res["false_positive_types"]) for res in results)
    n_gold = len(rows)
    found = sum(r["found"] for r in rows)
    exact = sum(r["value_correct"] for r in rows)
    wrong_value = found - exact
    n_pred = found + fp_types
    precision = exact / n_pred if n_pred else 0.0
    recall = exact / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    by_diff: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_diff[r["difficulty"]].append(r)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)

    return {
        "labels": n_gold,
        "predictions": n_pred,
        "exact_match_precision": round(precision, 3),
        "exact_match_recall": round(recall, 3),
        "exact_match_f1": round(f1, 3),
        "type_recall": round(found / n_gold, 3) if n_gold else 0.0,
        "wrong_value": wrong_value,
        "false_positive_types": fp_types,
        "clause_accuracy_when_found": round(
            sum(r["clause_correct"] for r in rows if r["found"]) / found, 3) if found else 0.0,
        "accuracy_by_difficulty": {
            k: round(sum(r["value_correct"] for r in v) / len(v), 3) for k, v in sorted(by_diff.items())
        },
        "accuracy_by_type": {
            k: round(sum(r["value_correct"] for r in v) / len(v), 3) for k, v in sorted(by_type.items())
        },
    }
