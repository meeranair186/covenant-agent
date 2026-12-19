# Extraction evaluation

Eval set: 15 synthetic agreements in `data/eval_set/`.

| Metric | rule |
|---|---:|
| Labelled covenants | 128 |
| Exact-match precision | 0.885 |
| Exact-match recall | 0.602 |
| Exact-match F1 | 0.716 |
| Covenant type found (recall) | 0.68 |
| Found but wrong value | 10 |
| False-positive types | 0 |
| Clause citation accuracy | 0.897 |
| Wall time (s) | 0.2 |
| Input tokens | 0 |
| Output tokens | 0 |

## Accuracy by drafting difficulty

| Difficulty | rule |
|---|---:|
| easy | 90% |
| medium | 72% |
| hard | 3% |

## Accuracy by covenant type

| Type | rule |
|---|---:|
| advance_rate | 80% |
| concentration_industry | 91% |
| concentration_obligor | 27% |
| concentration_state | 64% |
| eligibility_max_dpd | 27% |
| eligibility_max_remaining_term | 70% |
| eligibility_min_fico | 38% |
| facility_limit | 73% |
| max_default_ratio | 62% |
| max_delinquency_ratio | 89% |
| min_wa_interest_rate | 55% |
