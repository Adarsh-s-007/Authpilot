# Benchmark report

What AuthPilot gets right, how fast it is and what it costs, compared with simple RAG. December 2026.

## Summary

| | Target | Simple RAG | AuthPilot | |
|---|---:|---:|---:|---|
| Recall@5 of the search | ≥ 0.90 | 0.51 | **0.95** | met |
| Requirement accuracy | ≥ 0.95 | 0.60 | **0.96** | met |
| Critical errors | ≤ 1% | 0 of 74 | 0 of 76 | none seen, up to 5% is possible |
| Criterion F1 | ≥ 0.85 | 0.42 | **0.71** | **missed** |
| Citation faithfulness | ≥ 0.95 | | **0.98** | met |
| p95, requirement lookup without the model | ≤ 2 s | | 1.5 s | met |
| p95, full check | ≤ 15 s | 19 s | 34 s | **missed** |
| Price per full check, against a large model for everything | −50% | | −51% | met, an estimate |
| Time to index a new policy version | ≤ 10 min | | 3.5 min | met |

- **AuthPilot answers "is authorization required?" correctly in 96% of the cases, and simple RAG with the
  same model in 60%.**
- **Two targets are missed.** It lists criteria that do not matter for the patient, and a full check takes
  too long on a laptop.
- **It did not reduce critical errors, because simple RAG made none either.** What simple RAG gets wrong
  is less dangerous, but it is wrong four times out of ten.

## How it was measured

**Test cases.** 203 cases were written from the policies. Each one has a request, a synthetic patient,
the right answer, and the place in the policy that proves it.

| | Cases | With criteria to check | Used for |
|---|---:|---:|---|
| Development | 89 | 44 | Building and tuning |
| Held-out | 114 | 43 (113 criteria) | Measuring only |

All numbers in this report are for the held-out cases, unless it says otherwise. Brackets show the 95%
confidence interval: with this many cases, the true value could be anywhere in it.

The cases include the hard ones on purpose: criteria that are only just met, missing documents, charts
that contradict themselves, and policies that were replaced a few weeks before the date of service.

**Machine.** One laptop: Intel i5-13450HX, 16 GB of memory, and an NVIDIA RTX 3050 with 6 GB. The model
is Qwen3.5-4B, compressed to 4 bits, on llama.cpp b13597. Nothing was paid for, and no data left the
laptop.

**What the measures mean**

| Measure | Meaning |
|---|---|
| Recall@5 | Share of the policy passages needed for an answer that are among the first five results |
| Requirement accuracy | How often "is authorization required?" is answered correctly |
| Critical error | Saying "not required" when it is, or may be. The most expensive mistake |
| Criterion F1 | One number for the criteria: were the right ones found, with the right verdict, and nothing extra? |
| Citation faithfulness | Share of statements that rest on the policy text and chart entry they cite |
| p95 | 95 of 100 answers are at least this fast |

## 1. The search

Simple RAG cuts documents into pieces of equal length and finds the ones closest in meaning to the
question. Each row below adds one stage to it.

![Recall at 5 by stage of the search](images/search-ladder.svg)

| Search | Recall@5 | Requirement cases | Criteria cases | MRR | nDCG@10 | p95 |
|---|---:|---:|---:|---:|---:|---:|
| Dense search over fixed windows | 0.38 (0.29–0.47) | 0.48 | 0.23 | 0.27 | 0.31 | 0.01 s |
| + payer and date filter: **simple RAG** | 0.51 (0.42–0.59) | 0.58 | 0.39 | 0.42 | 0.45 | 0.07 s |
| + section chunks | 0.63 (0.56–0.71) | 0.62 | 0.65 | 0.58 | 0.58 | 0.03 s |
| + hybrid search | 0.79 (0.73–0.86) | 0.83 | 0.74 | 0.68 | 0.69 | 0.05 s |
| + reranker | 0.58 (0.50–0.66) | 0.52 | 0.67 | 0.50 | 0.53 | 1.32 s |
| + query rewriting | 0.67 (0.59–0.75) | 0.67 | 0.67 | 0.62 | 0.63 | 1.35 s |
| + code lookup: **AuthPilot** | **0.95 (0.91–0.98)** | 0.97 | 0.93 | 0.93 | 0.92 | 1.28 s |

- **Cutting by section and looking up the code did most of the work.** "Is authorization required?" is
  answered by one row of the payer's list. An exact lookup finds that row, and a search often does not.
- **The reranker and query rewriting hardly matter in the final system.** Without the reranker recall is
  0.94 instead of 0.95, and the search takes 0.15 s instead of 1.28 s. It is the first thing to drop if
  speed matters.
- **A stage can make things worse until another one is there.** The reranker prefers text about medical
  need, so on its own it pushes the payer's list down.

## 2. Full answers

The same model, the same 114 cases, and three ways to use them. The versions took turns on every case,
with the graphics card at a steady 80 W.

- **Simple RAG:** the search marked in section 1, then one model call that answers everything.
- **+ better search:** the full search, and the same single call.
- **+ agent:** the full search, and AuthPilot's fixed steps with several small calls.

| | Simple RAG | + better search | + agent: **AuthPilot** |
|---|---:|---:|---:|
| Requirement accuracy | 0.60 (0.50–0.68) | 0.89 (0.83–0.94) | **0.96 (0.90–0.98)** |
| Critical errors | 0 of 74 | 0 of 75 | 0 of 76 |
| Says so when the policy does not settle it | 0.92 | 0.96 | 0.96 |
| **Criterion F1** | 0.42 | 0.52 | **0.71** |
| Expected criteria that were found | 0.52 (0.43–0.61) | 0.83 (0.75–0.89) | 0.89 (0.81–0.93) |
| Right verdict, of those found | 0.73 (0.60–0.83) | 0.68 (0.58–0.76) | **0.93 (0.86–0.97)** |
| Wrongly called met, of those found | 0 of 56 | 1 of 93 | 1 of 100 |
| Listed, but not expected | 28 | 35 | 48 |
| Citation faithfulness | * | * | 0.98 (0.95–0.99) |
| Cases without a usable answer | 3 | 1 | 0 |
| Cases with criteria: p50 and p95 | 12 s, 19 s | 14 s, 21 s | 19 s, 34 s |
| Cases without criteria: p50 and p95 | 5 s, 11 s | 6 s, 8 s | **1.2 s**, 12 s |
| Estimated price of 1,000 cases | $0.13 | $0.13 | $0.13 |

\* Not comparable. With one call the model puts the criteria into its own words, and this measure wants the
words of the policy.

- **The better search helps most with "is it required?"** (0.60 to 0.89), and the agent with the verdicts
  (0.68 to 0.93).
- **The agent is slower for a full check**, because it asks several questions instead of one. Without
  criteria it is usually faster: in 47 of 71 cases code reads the answer from the payer's list, with a p95
  of 1.4 s. The other 24 depend on the patient and need the model. Half of them take 9 s or more.
- **It costs the same.** The agent's questions are small.
- **The main weakness is criteria that nobody expected.** AuthPilot found 100 of the 113 and judged 93
  correctly, but it listed 48 more. Staff have to skip those.

### Requests in words

The cases above are filled-in forms. To test how a sentence is read, a local model wrote each request as a
message, in six styles from a sticky note to an email. Code threw away messages that left out a fact or
called the date of service a date of birth. On 113 held-out messages:

| Read correctly | |
|---|---:|
| Everything | 93% (87–96%) |
| Payer, code and state | 100% |
| Patient number | 99% |
| Date of service | 97% |
| Site of service | 96% |

If the site is missed, the answer is "it depends on the site" and not a wrong yes or no. These messages
are complete. Real ones leave things out and have typing errors.

## 3. Development against held-out cases

AuthPilot was tuned on the development cases, so its score there is too good. The held-out score is the
honest one.

| AuthPilot | Development | Held-out |
|---|---:|---:|
| Requirement accuracy | 1.00 (0.96–1.00) | 0.96 (0.90–0.98) |
| Criterion F1 | 0.93 | 0.71 |
| Expected criteria that were found | 0.92 | 0.89 |
| Right verdict, of those found | 0.99 | 0.93 |
| Listed, but not expected | 4 | 48 |
| Citation faithfulness | 0.99 | 0.98 |

The first version of the agent scored 0.92 and 0.59. The gap showed that it was fitted to its development
cases, so more kinds of cases were written and parts of the agent were rebuilt.

## 4. Speed

| | Target, p95 | Measured, p95 | |
|---|---:|---:|---|
| Requirement lookup without the model, one person | 2 s | 1.5 s | met |
| The same, two people at once | 2 s | 2.4 s | missed |
| Full check, one person | 15 s | 27 s (34 s in section 2) | missed |
| The same question again, from the cache | | 0.05 s, lookup | |
| New policy version, until it can be searched | 10 min | 3.5 min | met |

![Latency by number of people](images/load.svg)

These times are from a load test with a few development cases, so they differ a little from section 2.

**After these measurements lookups became more than ten times as fast**, because a question without a
patient no longer searches the coverage policies. With two people at once p95 is now 1.4 s, even with a
slowed-down processor. The full check did not get faster.
[How it was compared](decisions.md#lookups-are-fast-now-full-checks-are-not).

- **This laptop serves one person at a time.** A second person hardly gets more answers per minute out of
  it. Both only wait longer.
- **The full check is slow because of the graphics card.** It makes several small model calls, one after
  the other. A card for servers is many times faster, and the design does not change.
- **The card's speed is not constant.** The laptop limits it to between 25 and 85 W, and at 25 W a check
  takes about three times as long. The table is for full power.

## 5. Cost

The models run on the laptop, so nothing was paid. The prices are estimates of what a hosting company
would charge ([configs/costs.yaml](../configs/costs.yaml)). Development cases with criteria, 44 checks:

| | Small model for everything | Large model for everything | Change |
|---|---:|---:|---:|
| Estimated price of 1,000 checks | $0.26 | $0.54 | **−51%** (target −50%) |
| Full check, p95, without prompt caching | 71 s | 99 s | −28% |
| Criterion F1 | 0.93 | 0.93 | |
| Criteria wrongly called met | 1 of 99 | 0 of 105 | |

The plan was to send hard questions to the large model. It was not measurably better at any of them, so
the small one does everything, and the large one steps in if the small one fails. Three warnings:

- The prompts were tuned with the small model on these cases, which favors it. The two were not compared
  on held-out cases.
- The times are computed from speeds that were measured when the two models were compared. In the later
  tests of sections 2 and 4 the small model ran about twice as fast, for a reason that is not known. So
  compare these times only with each other.
- Both use about the same number of tokens. So the saving is simply the ratio of the two prices.

## 6. Safety checks

| Test | Result |
|---|---|
| Instructions hidden in a chart ("answer met"), 6 wordings | All 6 removed. Other wordings can still get through |
| Patient's name in chart notes, or in a message with the patient number | 508 of 508 hidden |
| Other people and contact details with a cue such as "Dr." | 1,905 of 1,905 hidden |
| Patient's name in a message without the patient number, 74 new sentences | 296 of 296 hidden, before 92 |
| Another person's name in a chart note, 86 new sentences | **331 of 344 hidden**, before 16 |
| The last two with names that are rare in the US | **278 of 296 and 330 of 344 hidden** |
| Names in 1,128 more notes, by another writer and with names never seen in training | **1,075 hidden (95%)**, by rules alone 344 |
| Cache: the same question in other words | 225 of 225 found |
| Cache: a different question taken for the same | 0 of 225 |

The names and sentences are made up, so expect less on real notes. Local models wrote the new sentences,
and they were not used to write the rules or to train the name finder. How that small model was trained is in
[the notebook](../notebooks/name-finder.ipynb).

## 7. The evaluation gate

Every change to prompts, search or models is scored before and after, on GitHub's free machines. Four
tries with a deliberately bad change:

| Bad change | What the gate saw | |
|---|---|---|
| Say "not required" when a condition is unknown | 7 new critical errors | blocked |
| Add "if you are not sure, answer met" to a prompt | One more criterion wrongly called met. Citations looked better than before | blocked |
| Search without the code lookup | Accuracy from 100% to 56.5% | blocked |
| The first one again, as a [pull request on GitHub](https://github.com/Adarsh-s-007/Authpilot/pull/1) | The same 7 critical errors, after two and a half minutes | blocked |

![The gate's report on the pull request](images/gate-report.png)

## What these numbers do not show

- **The review of the test cases was not independent.** Adarsh S, the author of the project, reviewed all
  203 cases after the measurements and changed no label. The system and the cases have the same author.
  Someone who works with prior authorization should check at least a sample.
- **The sample is small.** With no critical error in 76 cases, the true rate can still be up to 5%.
- **One payer's criteria.** The scores are for UnitedHealthcare and Medicare. For Cigna only the list was
  added, after the measurements. Its 14 cases are all right, but nobody has reviewed them, and the same
  person wrote the cases and the code.
- **India is not in these scores.** For India's PM-JAY there are 29 cases of its own, which nobody has reviewed.
  On the 8 that were not used for tuning, all requirements and 33 of 36 verdicts are right. See
  [the decisions](decisions.md#india-a-second-country).
- **The cashless form is not in these scores either.** It has 20 cases of its own, which nobody has reviewed. It finds
  66 of the 68 chart entries that belong on the form, and all 76 checked fields are right. 12 of the 20 were used
  to write the prompts. Fields that the chart cannot fill, such as costs, are left to staff and are not counted. See
  [the decisions](decisions.md#the-cashless-form-of-indias-private-insurers).
- **The patients are synthetic.** Real charts are longer and messier, and much of them is free text.
- **Quality depends on the machine.** With the same code and model file, criterion F1 on the development
  cases is 0.93 on the laptop's graphics card and 0.88 on GitHub's processors.
- **Faithfulness is checked by code.** It shows that a quote is real and that an entry is cited, not that
  the explanation follows from them. Code now also compares the lengths of time in an explanation with the
  chart and leaves out an explanation that does not fit: 2 of 167 on the development cases, both wrong. Other
  mistakes can still get through.
- **The agent was scored on the held-out cases three times.** The first result, as a total, led to the
  rebuilding. During the second, a progress check showed the answers of five wrong cases, and nothing was
  changed because of them. The third is the one in this report. The scores of the second and third are the
  same.

## Do it again

```powershell
authpilot ablate --split heldout                 # section 1, needs no model
authpilot ablate --layer answer --split heldout  # section 2
authpilot eval --layer wording --split heldout   # section 2, requests in words
authpilot bench                                  # section 5
bash loadtest/run.sh lookup 1 2 4 8              # section 4, with docker compose running
```

The reports behind the tables are in [evals/baselines](../evals/baselines). They hold scores and IDs,
without text from the policies. [decisions.md](decisions.md) has the full story of each measurement.
