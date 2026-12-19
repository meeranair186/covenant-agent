"""Command-line interface.

    covmon extract data/samples/sample_agreement.pdf [--method rule|llm|auto]
    covmon run data/samples/sample_agreement.pdf data/samples/loan_tape_watch.csv \
        --outstanding 86201000 --as-of 2026-11-30 [--covenants reviewed.json] [--out report.md]
    covmon serve
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date
from pathlib import Path

from covenant_monitor.models import Covenant


def _load_covenants(path: str) -> list[Covenant]:
    data = json.loads(Path(path).read_text())
    items = data["covenants"] if isinstance(data, dict) else data
    return [Covenant.make(i["type"], i["threshold"], **{k: v for k, v in i.items()
                                                       if k in Covenant.model_fields and k not in ("type", "threshold")})
            for i in items]


def cmd_extract(args: argparse.Namespace) -> None:
    from covenant_monitor.extraction import extract_covenants
    from covenant_monitor.extraction.pdf_reader import load_agreement

    agreement = load_agreement(args.pdf)
    covs = extract_covenants(agreement, method=args.method)
    payload = [c.model_dump(mode="json") for c in covs]
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2))
        print(f"Wrote {len(covs)} covenants to {args.out}")
    for c in covs:
        print(f"  {c.describe():45s} {c.clause_ref}")


def cmd_run(args: argparse.Namespace) -> None:
    from covenant_monitor.extraction import extract_covenants
    from covenant_monitor.extraction.pdf_reader import load_agreement
    from covenant_monitor.service import monitor

    as_of = date.fromisoformat(args.as_of) if args.as_of else None
    agreement = load_agreement(args.pdf)
    covs = _load_covenants(args.covenants) if args.covenants else extract_covenants(agreement, args.method)
    run, _ = monitor(covs, args.tape, args.outstanding, as_of, agreement.name)
    if args.out:
        Path(args.out).write_text(run.summary_markdown)
        Path(args.out).with_suffix(".json").write_text(run.model_dump_json(indent=2))
        print(f"Wrote {args.out} and {Path(args.out).with_suffix('.json')}")
    print(run.summary_markdown)


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("covenant_monitor.api.main:app", host=args.host, port=args.port, reload=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="covmon", description="Covenant Monitoring Agent")
    sub = p.add_subparsers(required=True)

    e = sub.add_parser("extract", help="extract covenants from a credit agreement PDF")
    e.add_argument("pdf")
    e.add_argument("--method", default="auto", choices=["auto", "rule", "llm"])
    e.add_argument("--out", help="write covenants JSON here (edit it, then pass to `run --covenants`)")
    e.set_defaults(func=cmd_extract)

    r = sub.add_parser("run", help="borrowing base + covenant checks + summary")
    r.add_argument("pdf")
    r.add_argument("tape")
    r.add_argument("--outstanding", type=float, required=True, help="facility advances outstanding")
    r.add_argument("--as-of", help="YYYY-MM-DD (default today)")
    r.add_argument("--method", default="auto", choices=["auto", "rule", "llm"])
    r.add_argument("--covenants", help="reviewed covenants JSON (skips extraction)")
    r.add_argument("--out", help="write markdown summary (and .json) here")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("serve", help="start the FastAPI server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
