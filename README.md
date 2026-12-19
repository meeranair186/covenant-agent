# Covenant Monitoring Agent

**An LLM agent and data pipeline that read a credit agreement, compute the borrowing base from a monthly loan tape, test every covenant, and write a one-page compliance summary citing the exact clause.**

Built for the workflow that structured-credit funds and loan originators run every month on asset-based facilities: borrowing-base certificates, eligibility testing, concentration limits and performance triggers.

![Dashboard](docs/dashboard.png)

```
credit agreement (PDF) ──► section index ──► LLM agent (tool calling) ──► covenants as structured rules
                                                     │  validated: quote must exist verbatim in cited section
                                                     ▼
monthly loan tape (CSV) ──► clean + map schema ──► eligibility ──► borrowing base ──► rule engine checks
                                                                                         │
                                         one-page summary (numbers + citations rendered by code) ◄┘
                                         FastAPI · Postgres/SQLite · Streamlit dashboard
```

## What it does

1. **Upload** a credit agreement PDF and a monthly loan tape CSV.
2. **Extract.** An agent navigates the agreement with tools (`list_sections`, `search_agreement`, `read_section`) and records each covenant via `record_covenant`, e.g. *advance rate ≤ 85% (Section 2.2)* or *max 8% per obligor (Section 6.2(a))*. Every record is validated: the supporting quote must appear verbatim in the cited section and the threshold must be in range for its type. Failures go back to the model as tool errors, so it corrects itself instead of inventing a clause.
3. **Review.** Covenants are editable (dashboard table, `PUT /agreements/{id}/covenants`, or a JSON file on the CLI). Analyst-reviewed rules are marked `human`.
4. **Compute.** The pipeline cleans the tape (renamed headers, `$1,234.50`, `12.5%`, three date formats, duplicates, blanks), applies eligibility loan by loan, deducts excess concentrations and calculates the borrowing base and availability.
5. **Check.** A deterministic engine tests every covenant: `pass`, `near_miss` (within 10% of the limit by default) or `breach`, with offenders listed.
6. **Report.** A one-page markdown summary cites the governing clause for each flagged item. If an LLM is configured it writes only the opening narrative, and that narrative is discarded if it cites a section that isn't in the results.

Supported covenant families: advance rate, facility limit, max days past due, min FICO, max remaining term, obligor / state / industry concentration, delinquency ratio, default ratio, and weighted-average interest rate floor.

## Quick start

```bash
git clone https://github.com/meeranair186/covenant-agent.git && cd covenant-agent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dashboard,dev]"

make test         # 24 tests, no API key needed
make dashboard    # http://localhost:8501, uses the sample facility
make demo         # CLI: stressed month -> summary in the terminal
```

Everything runs offline with the regex extractor. To turn on the agent:

```bash
cp .env.example .env     # add ANTHROPIC_API_KEY (or OPENAI_API_KEY with LLM_PROVIDER=openai)
make eval                # regex vs LLM extraction accuracy on the labelled set
make compare             # rule-engine vs LLM covenant checking
```

Sample data and the eval set are committed; `make data` regenerates them.

## Results

### Covenant extraction (15 agreements, 128 labelled covenants)

Each synthetic agreement mixes three drafting styles: **easy** (numerals: "shall not exceed 10%"), **medium** (words + numerals, defined terms, "$150 million") and **hard** (words or fractions only: "one-tenth"; thresholds moved into a definition or a schedule by cross-reference; synonyms that avoid the obvious keyword). Half include a distractor clause with a misleading percentage.

| Metric | Regex baseline | LLM agent |
|---|---:|---:|
| Exact-match F1 | 0.716 | run `make eval` |
| Exact-match recall | 0.602 | |
| Exact-match precision | 0.885 | |
| Found but wrong value | 10 | |
| Clause citation accuracy | 0.897 | |
| Accuracy: easy / medium / hard | 90% / 72% / 3% | |
| Cost | $0, 0.2 s | tokens logged by `make eval` |

The regex numbers are reproducible in CI. The failure modes are the interesting part: it can't read "one-tenth", it can't follow `"Delinquent Receivable" means... more than sixty (60) days past due` back to the eligibility list, and in 10 cases it confidently returns the wrong number, for example taking a reporting trigger ("increased by more than 25%") as the obligor concentration limit. Full per-type breakdown: [`evals/results/extraction_report.md`](evals/results/extraction_report.md).

### Covenant checking: when does the LLM earn its keep?

| Loans | Rule engine (clean + eligibility + borrowing base + 11 checks) |
|---:|---:|
| 1,000 | 0.10 s |
| 10,000 | 0.14 s |
| 100,000 | 0.79 s |

`make compare` also gives the LLM the same tape as CSV (50, 200 and 500 rows) and scores its metrics and statuses against the rule engine, whose arithmetic is pinned by hand-computed unit tests. The design bet this measures is **LLM for reading prose, code for arithmetic**: extraction is where variety defeats rules, and checking is where a model adds cost, latency and error without adding understanding.

### Sample facility, three months

| Month | Borrowing base | Outstanding | Availability | Flags |
|---|---:|---:|---:|---|
| healthy | $103.7M | $72.6M | $31.1M | none |
| watch | $89.8M | $86.2M | $3.6M | obligor concentration and delinquency ratio breached; advance rate near miss |
| stressed | $69.2M | $71.9M | **−$2.8M** | borrowing-base deficiency; obligor concentration and delinquency breached; state and industry near misses |

## API

```
POST /agreements                  multipart PDF (+ extraction=rule|llm|auto) → covenants
GET  /agreements/{id}
PUT  /agreements/{id}/covenants   analyst-reviewed covenants (JSON list)
POST /agreements/{id}/runs        multipart tape CSV + facility_outstanding + as_of → full run
GET  /runs/{id}                   stored run (borrowing base, checks, data-quality report)
GET  /runs/{id}/summary           one-page markdown
```

`make api`, then open http://localhost:8000/docs. `docker compose up` runs the API on Postgres plus the dashboard.

## CLI

```bash
covmon extract agreement.pdf --method llm --out covenants.json    # edit the JSON to review
covmon run agreement.pdf tape.csv --covenants covenants.json --outstanding 86201000 --as-of 2026-11-30 --out report.md
```

## Repository layout

```
src/covenant_monitor/
  models.py              covenant, check result, borrowing base schemas
  extraction/            pdf_reader (section index) · agent (tool-calling loop) · llm_client (Anthropic/OpenAI) · rule_extractor (baseline)
  pipeline/              loan_tape (clean + schema map) · eligibility · borrowing_base
  checking/              rule_engine (deterministic) · llm_checker (comparison only)
  reporting/summary.py   one-page summary with grounded citations
  synthetic/             agreement PDF generator with labels · loan-tape generator with injected mess
  api/main.py · db.py · service.py · cli.py · evaluation.py
dashboard/app.py         Streamlit
evals/                   extraction eval · checker comparison · committed results
data/eval_set/           15 agreement PDFs + .labels.json ground truth
data/samples/            demo agreement + healthy/watch/stressed tapes + manifest
tests/                   pipeline maths by hand, agent loop with scripted LLM, API end to end
docs/methodology.md      calculation conventions and design decisions
```

## Limitations and next steps

- **The eval set is synthetic.** Labels come from the generator, so they are exact but drafting variety is bounded by the templates. The next step is 10–20 real facilities from SEC EDGAR exhibits (search for "Loan and Security Agreement" with "Borrowing Base"), labelled by hand in the same JSON format.
- Section detection assumes "Section X.Y Title" headings. Scanned PDFs need OCR first.
- Excess concentrations are summed across dimensions (conservative). Some agreements apply them sequentially; see [`docs/methodology.md`](docs/methodology.md).
- Financial covenants that need borrower financials (leverage, interest coverage, tangible net worth) are out of scope: they need a second input beyond the tape.
