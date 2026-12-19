"""Synthetic monthly loan-tape generator.

Produces a realistic receivables pool (heavy-tailed obligor sizes, state and
industry skew, a delinquency curve, FICO distribution) and then *dirties* it
the way servicer files arrive: renamed headers, currency strings, percentage
strings, mixed date formats, duplicate rows, missing fields.

``scenario`` shifts the pool's risk: ``healthy``, ``watch`` or ``stressed``.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

STATES = ["CA", "TX", "FL", "NY", "IL", "GA", "OH", "PA", "NC", "AZ", "WA", "CO", "NJ", "MI", "TN"]
STATE_W = np.array([18, 14, 11, 9, 6, 5, 5, 5, 5, 4, 4, 4, 4, 3, 3], dtype=float)
INDUSTRIES = ["Healthcare", "Construction", "Retail", "Transportation", "Professional Services",
              "Manufacturing", "Hospitality", "Technology", "Agriculture", "Wholesale"]
IND_W = np.array([16, 14, 13, 12, 11, 10, 8, 7, 5, 4], dtype=float)
NAME_A = ["Acme", "Apex", "Blue Ridge", "Cobalt", "Delta", "Evergreen", "Falcon", "Golden", "Hudson",
          "Ivory", "Juniper", "Keystone", "Liberty", "Maple", "Nova", "Orion", "Pioneer", "Quarry",
          "Riverside", "Sterling", "Titan", "Union", "Vertex", "Willow", "Zenith"]
NAME_B = ["Logistics", "Medical Group", "Builders", "Foods", "Holdings", "Partners", "Supply",
          "Dental", "Freight", "Clinics", "Outfitters", "Systems", "Farms", "Hotels", "Motors"]

SCENARIOS = {
    #            p30   p60   p90  p_co  fico_mu  top_obligor_share
    "healthy":  (0.025, 0.010, 0.006, 0.004, 700, 0.04),
    "watch":    (0.045, 0.020, 0.012, 0.008, 680, 0.085),
    "stressed": (0.055, 0.030, 0.022, 0.012, 665, 0.14),
}

HEADER_VARIANTS = [
    {},  # canonical
    {"loan_id": "Loan Number", "obligor_id": "Borrower ID", "obligor_name": "Borrower Name",
     "outstanding_balance": "Current Balance", "interest_rate": "Note Rate",
     "days_past_due": "DPD", "fico": "FICO Score", "origination_date": "Orig Date",
     "maturity_date": "Maturity Date", "status": "Loan Status"},
    {"loan_id": "ReceivableID", "obligor_id": "DebtorID", "obligor_name": "Debtor",
     "outstanding_balance": "UPB", "interest_rate": "APR", "days_past_due": "Days Delinquent",
     "fico": "credit_score", "state": "State Code", "industry": "Sector"},
]


def generate_loan_tape(
    n_loans: int = 1000,
    as_of: date = date(2026, 11, 30),
    scenario: str = "watch",
    seed: int = 0,
    messy: bool = True,
    target_pool: float | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    p30, p60, p90, pco, fico_mu, top_share = SCENARIOS[scenario]

    n_obligors = max(5, int(n_loans * 0.55))
    obligor_ids = [f"OB{100000 + i}" for i in range(n_obligors)]
    names = [f"{NAME_A[i % len(NAME_A)]} {NAME_B[(i // len(NAME_A)) % len(NAME_B)]}"
             + (f" {i // (len(NAME_A) * len(NAME_B)) + 1}" if i >= len(NAME_A) * len(NAME_B) else "")
             for i in range(n_obligors)]
    ob_state = rng.choice(STATES, size=n_obligors, p=STATE_W / STATE_W.sum())
    ob_ind = rng.choice(INDUSTRIES, size=n_obligors, p=IND_W / IND_W.sum())

    # Heavy-tailed obligor assignment: a few obligors get many loans.
    weights = rng.pareto(1.6, n_obligors) + 1
    weights /= weights.sum()
    ob_idx = rng.choice(n_obligors, size=n_loans, p=weights)

    bal = rng.lognormal(mean=11.0, sigma=0.9, size=n_loans)  # median ~ $60k
    # Force one obligor to the scenario's target concentration.
    top = int(ob_idx[0])
    top_mask = ob_idx == top
    other = bal[~top_mask].sum()
    if top_mask.any():
        bal[top_mask] *= (top_share * other / (1 - top_share)) / bal[top_mask].sum()
    if target_pool:
        bal *= target_pool / bal.sum()
    orig = bal * rng.uniform(1.05, 1.6, n_loans)

    term_m = rng.choice([24, 36, 48, 60, 72, 84, 96], size=n_loans, p=[.1, .2, .2, .25, .12, .08, .05])
    age_m = (rng.uniform(0.05, 0.9, n_loans) * term_m).astype(int)
    as_of_ts = pd.Timestamp(as_of)
    orig_date = as_of_ts - pd.to_timedelta(age_m * 30.4, unit="D")
    mat_date = orig_date + pd.to_timedelta(term_m * 30.4, unit="D")

    u = rng.uniform(size=n_loans)
    dpd = np.zeros(n_loans, dtype=int)
    dpd[u < p30 + p60 + p90 + 0.05] = rng.integers(1, 29, (u < p30 + p60 + p90 + 0.05).sum())
    dpd[u < p30 + p60 + p90] = rng.integers(30, 59, (u < p30 + p60 + p90).sum())
    dpd[u < p60 + p90] = rng.integers(60, 89, (u < p60 + p90).sum())
    dpd[u < p90] = rng.integers(90, 180, (u < p90).sum())
    status = np.where(rng.uniform(size=n_loans) < pco, "charged_off", "current")
    status = np.where((dpd > 0) & (status == "current"), "delinquent", status)

    fico = np.clip(rng.normal(fico_mu, 55, n_loans), 480, 850).round()
    rate = np.clip(0.06 + (760 - fico) / 1000 * 0.9 + rng.normal(0, 0.015, n_loans), 0.045, 0.29)

    df = pd.DataFrame({
        "loan_id": [f"LN{as_of:%y%m}{i:06d}" for i in range(n_loans)],
        "obligor_id": [obligor_ids[i] for i in ob_idx],
        "obligor_name": [names[i] for i in ob_idx],
        "state": ob_state[ob_idx],
        "industry": ob_ind[ob_idx],
        "original_amount": orig.round(2),
        "outstanding_balance": bal.round(2),
        "interest_rate": rate.round(4),
        "origination_date": orig_date.strftime("%Y-%m-%d"),
        "maturity_date": mat_date.strftime("%Y-%m-%d"),
        "days_past_due": dpd,
        "fico": fico.astype(int),
        "status": status,
    })
    return dirty(df, rng) if messy else df


def dirty(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Inject the kinds of problems real servicer tapes have."""
    df = df.astype(object).copy()
    n = len(df)

    def pick(frac: float) -> np.ndarray:
        return rng.choice(n, size=max(1, int(n * frac)), replace=False)

    idx = pick(0.30)
    df.loc[idx, "outstanding_balance"] = [f"${float(v):,.2f}" for v in df.loc[idx, "outstanding_balance"]]
    idx = pick(0.25)
    df.loc[idx, "interest_rate"] = [f"{float(v) * 100:.2f}%" for v in df.loc[idx, "interest_rate"]]
    idx = pick(0.20)
    df.loc[idx, "origination_date"] = [pd.Timestamp(v).strftime("%m/%d/%Y") for v in df.loc[idx, "origination_date"]]
    idx = pick(0.10)
    df.loc[idx, "maturity_date"] = [pd.Timestamp(v).strftime("%d-%b-%Y") for v in df.loc[idx, "maturity_date"]]
    df.loc[pick(0.02), "fico"] = ""
    idx = pick(0.03)
    df.loc[idx, "state"] = [str(s).lower() for s in df.loc[idx, "state"]]
    df.loc[pick(0.01), "days_past_due"] = ""
    df.loc[pick(0.005), "outstanding_balance"] = ""

    dupes = df.iloc[pick(0.01)]
    df = pd.concat([df, dupes], ignore_index=True).sample(frac=1, random_state=int(rng.integers(1e6)))

    variant = HEADER_VARIANTS[int(rng.integers(len(HEADER_VARIANTS)))]
    return df.rename(columns=variant).reset_index(drop=True)
