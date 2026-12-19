# Methodology and design decisions

## Borrowing base

```
Total pool balance                      all loans after cleaning
- Ineligible balance                    each loan tagged with its first failing criterion
= Eligible pool
- Excess concentration amounts          per dimension: Σ max(0, group balance − limit × eligible pool)
= Adjusted eligible pool
× Advance rate
= Borrowing base
Availability cap = min(borrowing base, facility limit)
Availability     = cap − advances outstanding     (negative = borrowing-base deficiency)
```

**Baseline eligibility** (applied in every facility, before covenant criteria): positive balance, not charged off or defaulted, not past maturity. Covenant criteria then add: days past due, minimum FICO (missing FICO is ineligible), maximum remaining term (missing maturity is ineligible).

**Excess concentrations** are computed for each dimension (obligor, state, industry) against the eligible pool and summed, capped at the eligible pool. If one loan breaches two dimensions it is deducted twice, which is conservative. Agreements that apply limits sequentially (deduct obligor excess, recompute the pool, then test state) produce a slightly higher borrowing base. Swap `excess_concentrations` in `pipeline/borrowing_base.py` if a facility specifies the sequential method.

## Covenant metrics

| Covenant | Metric | Denominator |
|---|---|---|
| advance_rate | outstanding ÷ adjusted eligible pool (effective advance rate) | adjusted eligible |
| facility_limit | outstanding | n/a |
| concentration_* | largest group's share | eligible pool |
| max_delinquency_ratio | balance with DPD ≥ 30 | total pool |
| max_default_ratio | balance with DPD ≥ 90 or charged off | total pool |
| min_wa_interest_rate | balance-weighted rate | eligible pool |
| eligibility_* | balance excluded (informational, never a breach) | n/a |

**Status.** For a maximum, `breach` if actual > limit and `near_miss` if actual ≥ limit × (1 − buffer). For a minimum, the mirror image. Buffer defaults to 10% (`NEAR_MISS_BUFFER`).

## Why an agent with validated tools, not one big prompt

- **Context.** A real credit agreement runs 100–200 pages. The agent reads a section index and opens only what it needs.
- **Grounding.** `record_covenant` rejects any quote that is not verbatim in the cited section, and any threshold outside its type's range. The model gets the error and retries. A hallucinated clause can't get into the rule set.
- **Auditability.** Every covenant carries its clause reference and quote, and the tool trace is kept. A credit analyst can verify any number in seconds.

## Why rules do the arithmetic

The LLM is used where variety defeats rules: legal drafting. Once covenants are structured, testing them is arithmetic over thousands of rows, where code is exact, free, instant and reproducible. `evals/compare_checkers.py` measures the alternative instead of asserting it.

## Why the summary narrative is constrained

Numbers and citations in the summary are rendered by code from the check results. The optional LLM narrative is validated: if it cites a section not present in the results, it is thrown away and a template narrative is used. A report that goes to an investment committee should never contain a number or clause that the system did not compute.

## Evaluation scoring

- A prediction is matched to a label by covenant type.
- **Exact match** requires the threshold within 0.01% (relative).
- **Precision** = exact matches ÷ (predictions incl. types not in the agreement); **recall** = exact matches ÷ labels.
- **Clause accuracy** compares sections (sub-clause letter ignored) and accepts the operative section when the number lives in a definition or schedule (`alt_refs`).
