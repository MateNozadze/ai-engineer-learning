# Day 04 — Test Questions & Retrieval/Generation Evaluation (Northwind Cloud)

## Test Set (7 Questions)

| # | Question | Type | Expected Chunk | Retrieved Chunks & Score | Correct Chunk? | Correct Answer? | Notes |
|---|---|---|---|---|---|---|---|
| 1 | How many remote work days per week are full-time team members allowed, and what are the core collaboration hours? | In doc | `chunk_0` | | | | |
| 2 | How many paid vacation days do full-time employees get per year, and how far in advance must extended leave (more than 5 consecutive days) be submitted? | In doc | `chunk_1`, `chunk_2` | | | | |
| 3 | What is the initial response target for SEV-1 and SEV-2 incidents, and how quickly must a damaged or lost laptop be reported? | In doc | `chunk_7` | | | | |
| 4 | What are the annual home office and professional learning stipends after the 90-day probation period, and within how many days must expense claims be submitted? | In doc | `chunk_10` | | | | |
| 5 | Which email addresses are listed for IT & Hardware Support and People & Leave Operations? | In doc | `chunk_11` | | | | |
| 6 | What is the company's annual performance bonus percentage and parental leave policy? | Not in doc | None (`sources: []`) | | | | |
| 7 | Which cloud provider hosts Northwind Cloud's production secret vault? | Not in doc | None (`sources: []`) | | | | |

---

## Hyperparameter Experiments (`top_k` & `threshold`)

Control question (#3): *"What is the initial response target for SEV-1 and SEV-2 incidents, and how quickly must a damaged or lost laptop be reported?"*

### `top_k` Experiments (`threshold = 0.3`)
| `top_k` | Retrieved Chunks | Scores | Answer / Observation |
|---|---|---|---|
| `1` | | | |
| `3` | | | |
| `5` | | | |

### `threshold` Experiments (`top_k = 3`)
| `threshold` | Retrieved Chunks | Scores | Answer / Observation |
|---|---|---|---|
| `0.2` | | | |
| `0.4` | | | |
| `0.6` | | | |

---

## Conclusions
* Retrieval accuracy on English handbook vs. previous Georgian syllabus:
* `top_k` and `threshold` behavior:
* Guardrail / refusal behavior on missing facts: