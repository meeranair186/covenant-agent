"""Generate the evaluation set and the demo sample data.

    python scripts/generate_data.py            # 15-agreement eval set + samples
    python scripts/generate_data.py --n 30     # bigger eval set
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd

from covenant_monitor.models import Covenant, CovenantType
from covenant_monitor.pipeline.borrowing_base import compute_borrowing_base
from covenant_monitor.pipeline.eligibility import apply_eligibility
from covenant_monitor.pipeline.loan_tape import clean_loan_tape
from covenant_monitor.synthetic.agreements import build_agreement, generate_eval_set, render_pdf
from covenant_monitor.synthetic.loan_tapes import generate_loan_tape

ROOT = Path(__file__).resolve().parents[1]
AS_OF = date(2026, 11, 30)
SAMPLE_SEED = 101
UTILISATION = {"healthy": 0.70, "watch": 0.96, "stressed": 1.04}


def gold_covenants(meta: dict) -> list[Covenant]:
    return [Covenant.make(CovenantType(c["type"]), c["threshold"], clause_ref=c["clause_ref"],
                          extracted_by="human") for c in meta["covenants"]]


def make_samples(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    # Pick a seed whose agreement has every covenant family, for a rich demo.
    d, meta = build_agreement(SAMPLE_SEED, difficulty_mix=(0.55, 0.30, 0.15),
                              include_all=True, trap=False)
    meta["name"] = "sample_agreement"
    render_pdf(d, meta, out / "sample_agreement.pdf")
    (out / "sample_agreement.labels.json").write_text(json.dumps(meta, indent=2))
    covs = gold_covenants(meta)
    limit = next(c.threshold for c in covs if c.type == CovenantType.FACILITY_LIMIT)

    manifest = {"as_of": AS_OF.isoformat(), "agreement": "sample_agreement.pdf", "tapes": {}}
    for i, (scenario, util) in enumerate(UTILISATION.items()):
        raw = generate_loan_tape(1500, AS_OF, scenario, seed=7 + i, target_pool=limit * 1.15)
        path = out / f"loan_tape_{scenario}.csv"
        raw.to_csv(path, index=False)
        loans, _ = clean_loan_tape(raw.astype(str), as_of=pd.Timestamp(AS_OF))
        loans = apply_eligibility(loans, covs)
        bb = compute_borrowing_base(loans, covs, 0.0, AS_OF)
        outstanding = round(bb.availability_cap * util, -3)
        manifest["tapes"][scenario] = {"file": path.name, "facility_outstanding": outstanding,
                                       "rows": len(raw)}
        print(f"  {path.name}: {len(raw)} rows, outstanding ${outstanding:,.0f}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15, help="agreements in the eval set")
    args = ap.parse_args()
    print("Eval set ->", ROOT / "data/eval_set")
    metas = generate_eval_set(ROOT / "data/eval_set", n=args.n)
    n_cov = sum(len(m["covenants"]) for m in metas)
    print(f"  {len(metas)} agreements, {n_cov} labelled covenants")
    print("Samples ->", ROOT / "data/samples")
    make_samples(ROOT / "data/samples")


if __name__ == "__main__":
    main()
