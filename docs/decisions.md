# Decisions and findings from Phase 1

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

A label names the document, version, page and a short phrase. Phase 2 will change the chunking, and
labels tied to chunk IDs would all break. A test checks that every phrase still exists.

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

## Where the baseline goes wrong

- **Retrieval is the main limit.** When the right page of the prior-auth list reached the model, 16 of
  22 requirement answers were correct. When it did not, 2 of 14 were. All seven December lumbar MRI
  cases failed this way, because the criteria guideline filled all five results.
- **The model misreads exceptions.** For vagus nerve stimulators the list requires authorization in all
  states and names some states only for a separate site-of-service review. The model took that as an
  exception to the requirement.
- **Missing criteria are mostly a retrieval problem too.** 12 of the 24 cases that have criteria got
  none back. In 10 of them the passage that states the criteria was not retrieved.
- **It confuses "not covered" with "not required".** Both wrong "not required" answers are this.

# Open points

- **Decide whether "not required" for an unsettled case is a critical error.** Staff could skip a call
  to the payer because of it, but the current metric counts only cases labeled `required` or
  `conditional`.

- **The labels need a human reviewer.** Start with `req-02`, `crit-05` and `crit-07`, which depend
  on interpretation. Record the reviewer in `reviewed_by`.
- **Consider a code table for requirement lookups.** The prior-auth list is a table, and dense search
  misses codes that sit in long lists: it found none of the radiology codes. Parsing the list into a
  table would make the lookup exact and could also prove that a code is absent, which retrieval
  cannot. It would leave RAG to do the criteria. Compare it with BM25 in Phase 2.
- **One query serves two needs.** The prior-auth list and the criteria policy compete for the same
  five results. Two searches per request would fix that.
- **Criterion F1 is approximate.** Matching the model's wording to the label by embedding similarity
  is unreliable (see `src/authpilot/evals/run.py`). A judge model or a person should do it.
- **Citation faithfulness is not measured yet.** Citations are checked to exist, not to support the
  claim. That needs a judge model.
- **The November list is incomplete.** It refers to a separate page for radiology codes,
  which is not in the corpus.
- **MRI recall is slightly understated.** The spine guideline repeats the same criteria on several
  pages, and each label accepts only the page for that patient's condition. `crit-01` scores zero on
  the guideline although a near-identical page was retrieved.
