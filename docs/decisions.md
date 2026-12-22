# Decisions and findings

Phase 1 (corpus, labels, baseline) comes first, then [Phase 2](#phase-2-retrieval-quality)
(retrieval), then the [open points](#open-points).

# Phase 1: foundations

## The payer is UnitedHealthcare

UHC publishes its prior-auth list with CPT codes as a dated PDF every month, and dated criteria
policies beside it. Aetna's criteria are easier to parse, but its codes sit behind a lookup tool, so
"is authorization required?" could not be answered from a document.

Consecutive versions differ in useful ways. The November 2026 list does not name CPT 72148, the demo
code, and the December list does. December also dropped 37 codes and limited the sleep study rule to
adults. The golden set uses these real changes.

To switch payers, edit `configs/corpus.yaml` and relabel the cases that cite UHC.

## Some criteria are not public

Several UHC policies give no criteria and point to InterQual, which is licensed. This affects spinal
fusion, cochlear implants, spinal cord stimulators and breast reduction, and part of disc
replacement. AuthPilot can answer the requirement question for these but not check criteria.

Usable for criteria checks: spine imaging, epidural injections, sleep studies, bariatric surgery,
vagus nerve stimulation, and the CMS determinations. **Choose the 20 MVP procedures from policies
that publish their criteria.**

## CMS determinations do not answer the requirement question

National Coverage Determinations say when Medicare covers something, not whether it needs prior
authorization. Medicare cases therefore expect `not_found` for the requirement.

## A requirement has four answers, not two

`required` and `not_required` were not enough. Some codes need authorization only at an outpatient
hospital, only outside certain states, or only with a certain diagnosis. `conditional` covers a
request that leaves out the deciding fact. `not_found` covers everything the policy does not settle,
including a code that is missing from the list.

A critical error is answering `not_required` when the truth is `required` or `conditional`.

## Golden labels point at text, not chunks

A label names the document, version, page and a short phrase. Labels tied to chunk IDs would have
broken when Phase 2 changed the chunking. A test checks that every phrase still exists.

## Fetched files are verified

UHC overwrites undated URLs when it revises a policy. Each manifest entry lists text that must
appear, such as the effective date, and ingestion stops if it does not. `configs/corpus.lock.json`
records the hashes, and `authpilot fetch --force` reports any change.

## Docker is optional

Tests, evals and the command line use an embedded Qdrant and patient files, so they need no
containers. The Compose stack runs the same code against servers, switched by two settings. The same
demo prompt was byte-identical both ways.

## Evals run with prompt caching off

With llama.cpp's prompt cache on, one prompt at temperature 0 gave different answers depending on the
request before it, so results would have depended on case order. `--no-cache-prompt` fixes that. A
hosted model may still vary between runs, so compare differences with the confidence intervals.

## Where the Phase 1 baseline goes wrong

- **Retrieval is the main limit.** When the right page of the prior-auth list reached the model, 16 of
  22 requirement answers were correct. When it did not, 2 of 14 were. All seven December lumbar MRI
  cases failed this way, because the criteria guideline filled all five results.
- **The model misreads exceptions.** For vagus nerve stimulators the list requires authorization in all
  states and names some states only for a separate site-of-service review. The model took that as an
  exception to the requirement.
- **Missing criteria are mostly a retrieval problem too.** 12 of the 24 cases that have criteria got
  none back. In 10 of them the passage that states the criteria was not retrieved.
- **It confuses "not covered" with "not required".** Both wrong "not required" answers are this.

# Phase 2: retrieval quality

## Two questions, two kinds of retrieval

"Is authorization required?" is answered by one row of the payer's list, so the row is looked up by
code. This is exact, and it can also show that the list does not name a code, which search cannot.
"Which criteria apply?" is answered by prose, so that part is searched. Each part gets its own share
of the results. In Phase 1 they competed for the same five.

Payers print the codes a policy covers, so criteria are searched only in the policies that print the
requested code. If none does, all in-force policies are searched. Those code tables are not shown as
results, because they hold AMA descriptions and no criteria.

## Held-out cases

Phase 2 was tuned on the 50 cases in `cases.yaml`. The 114 in `cases-heldout.yaml` were written
before any Phase 2 retriever was measured, and were first scored after the design was fixed. Two
limits remain:

- Both sets and the system have the same author, and **no person has reviewed the labels**.
- The glossary was written after the held-out cases. No entry was added for a case, but the author
  had seen them. On the held-out cases query rewriting changed recall by +0.003, so this cannot
  explain the result.

## What each stage adds

Held-out cases, 109 of which have a source to find:

| Retrieval | Recall@5 | Requirement cases | Criteria cases | MRR | nDCG@10 | p95 |
|---|---:|---:|---:|---:|---:|---:|
| Dense search over fixed windows | 0.38 (0.29–0.47) | 0.48 | 0.23 | 0.27 | 0.31 | 0.01 s |
| + payer and date filter (Phase 1 baseline) | 0.51 (0.42–0.59) | 0.58 | 0.39 | 0.42 | 0.45 | 0.07 s |
| + section chunks | 0.63 (0.56–0.71) | 0.62 | 0.65 | 0.58 | 0.58 | 0.03 s |
| + hybrid search | 0.79 (0.73–0.86) | 0.83 | 0.74 | 0.68 | 0.69 | 0.05 s |
| + reranker | 0.58 (0.50–0.66) | 0.52 | 0.67 | 0.50 | 0.53 | 1.32 s |
| + query rewriting | 0.67 (0.59–0.75) | 0.67 | 0.67 | 0.62 | 0.63 | 1.35 s |
| + code lookup | 0.95 (0.91–0.98) | 0.97 | 0.93 | 0.93 | 0.92 | 1.28 s |
| All except hybrid search | 0.95 (0.91–0.98) | 0.97 | 0.93 | 0.93 | 0.93 | 1.28 s |
| All except the reranker | 0.94 (0.90–0.98) | 0.97 | 0.91 | 0.90 | 0.90 | 0.15 s |
| All except query rewriting | 0.95 (0.91–0.98) | 0.97 | 0.92 | 0.92 | 0.91 | * |
| All except code lookup | 0.67 (0.59–0.75) | 0.67 | 0.67 | 0.62 | 0.63 | * |

\* Measured while the laptop was swapping memory, so it says nothing about the stage. The same load
pushes the full lookup to between 5 and 11 seconds.

The full system beats the Phase 1 baseline by 0.45 (95% interval 0.36 to 0.53). It is better on 58
cases and worse on none. What the table shows:

- **Section chunks and the code lookup did most of the work.**
- **The reranker and query rewriting made no measurable difference on the held-out cases** (+0.009
  and +0.003, both within noise). On the development cases rewriting added 0.08 and the reranker
  0.04. The reranker takes about 1.1 of the 1.3 seconds. It stays because the plan calls for it and
  the target of 2 seconds is met, but it is the first thing to drop if speed matters.
- **Hybrid search adds nothing once the lookup is in.** Without the lookup it is a clear gain (0.63
  to 0.79), because keyword search finds codes. It stays for payers whose lists cannot be parsed.
- **The reranker hurts without the lookup** (0.79 to 0.58). It is asked when the procedure is
  medically necessary, so it pushes the list rows down.

Reproduce it with `authpilot ablate --split heldout`.

## The reranker needs a question

Cross-encoders are trained on questions. Given the keywords that search uses, the reranker made
criteria retrieval worse (recall@4 from 0.83 to 0.50 on the development cases). Given "When is X
medically necessary for Y?", the same model reached 0.88. Three models were compared:

| Reranker | License | Recall@4, criteria | Per passage, CPU |
|---|---|---:|---:|
| ms-marco-MiniLM-L-6-v2 | Apache 2.0 | 0.88 | 25 ms |
| **jina-reranker-v1-turbo-en** | Apache 2.0 | 0.96 | 34 ms |
| bge-reranker-base | MIT | 0.96 | about 320 ms |

These are 24 closely related cases, so the difference is one or two of them. The spec reranks 50
candidates. 20 gave the same recall here in 40% of the time.

## Policies are parsed three ways

- **The prior-auth list** has its own parser. The table has one rule per group of codes, and a code
  must keep the rule printed beside it. Docling merged headings into codes and took minutes. Parsing
  stops with an error if any printed code is lost.
- **Criteria PDFs** go through Docling. Its reading order put the end of one criteria list into the
  next one at a page break, so the text is sorted by position instead. Heading levels come from the
  font size, and list depth from the bullet shape.
- **CMS determinations** are HTML and need only the standard library.

A criteria set stays whole with its lead-in, such as "when all of the following are met". Above
2,600 characters it is split, and each part repeats the lead-in. Reference lists, evidence reviews
and boilerplate are not indexed. The index went from 1,560 chunks to 499.

Docling brings PyTorch, so it is a separate install. Its output is saved in `data/parsed`, and
serving or re-indexing does not need it.

## BM25 runs in Qdrant, not OpenSearch

The plan names OpenSearch. Qdrant stores sparse vectors beside the dense ones and merges both with
reciprocal rank fusion, so there is one service less to run.

## Only the payer's list settles the requirement

The model read "Medicare does not cover this" as "authorization is not required". The code now turns
any requirement answer that does not cite the payer's list into `not_found`.

# Open points

- **The labels need a human reviewer.** Start with `req-02`, `crit-05` and `crit-07`, which depend
  on interpretation. Record the reviewer in `reviewed_by`.
- **Decide whether "not required" for an unsettled case is a critical error.** Staff could skip a call
  to the payer because of it, but the current metric counts only cases labeled `required` or
  `conditional`.
- **Criterion verdicts are now the weakest part.** The right text usually arrives, and the 4B model
  does not use it well. Phase 3 splits this into one step per criterion. Try a larger model too.
- **The model fills in facts it was not given.** Asked about knee arthroscopy (29881) without a
  patient, it answered "required" because "the patient is age 18 or older". The rule depends on age,
  so the answer should be `conditional`. Code could check this, since the list row states the rule.
- **Criterion F1 is approximate.** Matching the model's wording to the label by embedding similarity
  is unreliable (see `src/authpilot/evals/run.py`). A judge model or a person should do it.
- **Citation faithfulness is not measured yet.** Citations are checked to exist, not to support the
  claim. That needs a judge model.
- **The November list is incomplete.** It refers to a separate page for radiology codes,
  which is not in the corpus.
