# Decisions and findings

Phase 1 (corpus, labels, baseline) comes first, then [Phase 2](#phase-2-retrieval-quality)
(retrieval), [Phase 3](#phase-3-agent-and-tools) (agent and tools),
[Phase 4](#phase-4-gateway-and-serving) (gateway and serving),
[Phase 5](#phase-5-operations) (operations),
[Phase 6](#phase-6-the-evaluation-gate) (the evaluation gate),
[Phase 7](#phase-7-the-report) (the report), [what was done about the limits](#after-phase-7-the-limits),
and the [open points](#open-points).

# Phase 1: foundations

## The payer is UnitedHealthcare

UHC publishes its prior-auth list with CPT codes as a dated PDF every month, and dated criteria
policies beside it. Aetna's criteria are easier to parse, but its codes sit behind a lookup tool, so
"is authorization required?" could not be answered from a document.

Consecutive versions differ in useful ways. The November 2026 list does not name CPT 72148, the demo
code, and the December list does. December also dropped 37 codes and limited the sleep study rule to
adults. The golden set uses these real changes.

To switch payers, edit `configs/corpus.yaml` and relabel the cases that cite UHC. Cigna's list was added
[later](#a-second-payers-list-with-dates-instead-of-rules).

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

- Both sets and the system have the same author, and **no person had reviewed the labels** at this point.
  That came [at the end](#the-labels-were-reviewed).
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

# Phase 3: agent and tools

## The plan is fixed, and the model answers small questions

The agent always takes the same steps: read the request, read the chart, search the policies, decide
whether authorization is required, find the criteria, check each one, draft the request. LangGraph
runs them. The model never chooses a step or a tool, so every answer can be traced to its inputs.

The chart is read before the search, because the diagnosis helps to find the right section.

Each model call does one job with a small answer format. It points at things by number or label:
policy statement 3, chart entry `procedure-2`. Code turns those into the policy's own words, a page
citation and a FHIR reference, so none of them can be invented.

## Code reads the payer's list, not the model

The 4B model read list rules badly. It called Ohio exempt when it was not, and treated "all members"
as a limit. The UHC list repeats a small set of phrasings, so `agent/rules.py` parses them: age, site
of service, state, diagnosis, cost, and starred codes. A plain requirement lookup needs no model and
works without one.

- A fact that decides the answer but is not known gives `conditional`.
- An exemption that cannot be confirmed is assumed not to apply, and the answer says so.
- If the age is not known, the answer assumes an adult and says so.
- If several rows name a code, the strictest one wins.
- Wording that no pattern covers is shown to the reviewer. A test fails if a new monthly list has any.

The model is asked only whether two phrases mean the same thing, for example whether "malignant
neoplasm of breast" is "a cancer diagnosis". **Another payer's list needs its own patterns.**

## The first version was fitted to its development cases

The first complete agent scored a criterion F1 of 0.92 on the development cases and 0.59 on the
held-out ones. The single call of Phase 2 with the same model scored 0.56. So most of the gain was
not real.

The reason was the development set. Of the 15 policies that publish criteria, six had no development
case, and the spine imaging guideline had cases for only a few of its many sections. 21 cases were
added, with labels taken from the policy text and UHC sections drawn at random. The same agent scored
0.39 on them, so the problem could be worked on without looking at held-out cases one by one.

What was wrong, and what changed:

| Cause | Change |
|---|---|
| The model picked no section when the patient did not meet its criteria | It has to pick one |
| It chose a section without seeing the chart | The chart comes with the request, after the policy text |
| Search returned part of a long section | The agent loads the whole section it picked |
| Exclusions printed in a section of their own were never read | Every such rule gets a verdict |
| Rules for another condition were checked too | A second reading names the subject of each rule |
| Prose was split into fragments such as "are covered" | Code splits only "have A, have B, and have C" |
| "A and B, or C" was read as "A, B or C" | Code follows the connectors |
| Red-flag tables mixed findings with the scans to order | The second column is left out |

## Every policy statement gets a label

Asked to list the criteria, the model left some out. Now it labels every numbered statement as a
criterion, a rule for another case, a rule for later treatment, a provider rule or background. The
policy's own structure decides what counts as one criterion: "all of the following" gives one per
item, and "one of the following" stays together.

Some lessons about a 4B model:

- **Ask for a verdict on every item.** Asked for a list that may be empty, it gives an empty list.
- **Put the request last.** With the request first, it goes by the topic of the policy alone.
- **The order of the labels matters.** With `criterion` first, it chose that for definitions too.
- **Two readings beat one.** Naming the subject of a rule before labelling it makes different
  mistakes. Together they raised F1 on the right section from 0.90 to 0.94.

Left out in code, because they say nothing about the patient: lists of procedure names, definitions,
text for contractors or researchers, text for another period or age group, and criteria that a policy
only refers to, such as InterQual. For those the draft tells staff to check them themselves.

## Code has the last word on numbers

The model says which chart entries matter. Code then compares lengths, dates, ages and measurements
(`agent/compare.py`). A six-week trial that lasted 40 days is `not_met` whatever the model says. The
check only ever lowers a verdict. It never turns one into `met`.

Code also combines the parts of a criterion:

- "A unless B" is judged as A first, and as B only if A is not met.
- For "one of the following", an attempt that fell short gives `not_met`. If the chart mentions none
  of the options, the verdict is `missing_evidence`.
- A verdict that cites no chart entry becomes `missing_evidence`. So does a `not_met` whose
  explanation says that the chart does not mention it.

A rule that starts with a case, such as "Once a syrinx is identified", is shown only if the chart shows
that case.

Some charts contradict themselves: a course of therapy is recorded, and a later note says that the
patient never went. One extra call per request looks for such notes. The model must quote the denial,
and code checks the quote and finds the entry it denies.

## The model is now Qwen3.5-4B

It has the same size and speed as Qwen3-4B, and an Apache 2.0 license. On the 62 criteria of the
first development cases, with the same selections and code, Qwen3-4B judged 55 correctly and
Qwen3.5-4B 61. Rewording the prompt for the old model moved its score between 50 and 55 without a
clear winner.

If the model server does not answer in time, the API returns 503. An answer that
does not fit the format gives 502. Neither is ever turned into a verdict.

## Four MCP servers, and none can submit

`fhir`, `policy-search`, `code-lookup` and `request-drafter` are MCP servers. The agent uses them
inside its own process. `authpilot mcp <name>` runs one over stdio for another MCP client. A test
lists every tool, so adding one that submits or changes anything would fail it.

HCPCS code names come from the public CMS file. CPT codes get only our own everyday name or none,
because the AMA owns the descriptions.

## A draft is not a PAS request yet

The FHIR bundle follows the shape of the Da Vinci PAS request (2.2.1), with two deliberate
differences. The claim's status is `draft`, where PAS requires `active`. Values that AuthPilot does
not know, such as the member ID and the provider's NPI, are left out and listed for staff. The bundle
therefore does not claim to follow the PAS profile. Validating a completed one is a stretch goal.

A request is drafted only when authorization is, or may be, required.

## How criteria are scored now

Criteria are now the policy's own words, so a label names a phrase of the policy
(`evals/golden/anchors.yaml`) and a criterion that contains it is the right one. Similarity of
embeddings is only the fallback, for the single call that words criteria itself. Phase 2's held-out
F1 is 0.55 with either method.

Four numbers explain F1: the share of expected criteria found, the share of those with the right
verdict, the share wrongly called met, and the share that cite the right chart entry.

## Results

| | Held-out, first version | Held-out, final version | Development, final version |
|---|---:|---:|---:|
| Requirement accuracy | 0.96 (0.90–0.98) | 0.96 (0.90–0.98) | 1.00 (0.96–1.00) |
| Critical errors | 0.00 (0.00–0.05) | 0.00 (0.00–0.05) | 0.00 (0.00–0.07) |
| Says so when the policy does not settle it | 0.96 (0.81–0.99) | 0.96 (0.81–0.99) | 1.00 (0.88–1.00) |
| **Criterion F1** | 0.59 | 0.71 | 0.93 |
| Expected criteria found | 0.82 (0.74–0.88) | 0.89 (0.81–0.93) | 0.92 (0.85–0.96) |
| Right verdict, of those found | 0.87 (0.79–0.92) | 0.93 (0.86–0.97) | 0.99 (0.94–1.00) |
| Wrongly called met, of those found | 0.02 (0.01–0.08) | 0.01 (0.00–0.05) | 0.01 (0.00–0.06) |
| Right chart entry cited | 0.99 (0.93–1.00) | 1.00 (0.96–1.00) | 1.00 (0.96–1.00) |
| Failed cases | 0 | 0 | 0 |

The held-out set has 114 cases, 43 of them with criteria (113 criteria in all). The development set
has 89 cases now and had 68 for the first version.

- **Criterion F1 misses its target of 0.85 on the held-out cases.** It rose from 0.59 to 0.71. The
  single call scored 0.56 with the same model, before the last change to the search.
- **The main problem is extra criteria.** The agent found 100 of the 113 expected criteria and gave 93
  the right verdict, but it also listed 48 that the labels do not have. Staff have to skip those. One
  criterion was wrongly called met.
- **Requirement accuracy (target 0.95) and critical errors (target 1%) meet their targets**, but the
  sample is small: with no critical error seen, the true rate could still be up to 5%.
- **The gap to the development cases is still large** (0.93 against 0.71), so the agent is still
  fitted to them to some degree.
- **The second held-out score is slightly optimistic.** The first one, as a total, is what led to the
  rework. While the final run was going, a progress check also showed the names and answers of five
  wrong requirement cases. The agent was already frozen, and nothing was changed because of them.

Retrieval did not change much: recall@5 is 0.95 on both sets (target 0.90).

## Speed

All times are from one laptop with an RTX 3050 (6 GB). Its firmware limits the GPU to between 25 and
85 W, which matters more than anything in the code.

| | Target, p95 | Measured |
|---|---:|---|
| Requirement lookup, no model call | 2 s | p95 1.8 s on the development cases. 5.1 s on the held-out cases, with memory nearly full |
| Full check, GPU mostly at 80 W or more | 15 s | p95 28 s over 15 development cases |
| Full check, GPU at 25 to 30 W | 15 s | median 54 s, p95 218 s on the held-out cases. The laptop slept during some |
| Demo in Docker, GPU at 25 W | 15 s | 136 s |

**The full check misses its target even at full power.**

## The demo runs end to end

"Lumbar spine MRI (CPT 72148) for patient #1042, payer: UnitedHealthcare commercial" goes to
`POST /v1/requests` on the Compose stack. The answer says that authorization is required, checks three
criteria, cites the page of each policy and the FHIR resources, and has a draft for a person to
review. For patient 1043, who never had the re-evaluation, that criterion is `missing_evidence` and
the draft lists the document to get. An unknown patient gives a 404. So does a patient number that two
patients share, because taking the first could be the wrong person.

# Phase 4: gateway and serving

## Everything runs for free

The project has no budget, so both models are open and run on one laptop, and no hosted API is
called. The large model is Qwen3.5-9B (Apache 2.0), the biggest of the family that a 6 GB GPU can
run at a usable speed, with part of it in ordinary memory. It is about twice the size of the small
one. A hosted large model could be better. To try one, change its entry in `configs/gateway.yaml`.

## The small model does every task

Three ways of splitting the work were compared on the 44 development cases that have criteria.
"Reads the policy" means that the large model picks the section and finds the criteria in it, and the
small one judges them.

| | Small for everything (chosen) | Large reads the policy | Large for everything |
|---|---:|---:|---:|
| Criterion F1 | 0.93 | 0.95 | 0.93 |
| Expected criteria found | 0.92 (0.85–0.96) | 0.96 | 0.97 (0.92–0.99) |
| Right verdict, of those found | 0.99 (0.95–1.00) | 0.98 | 0.95 (0.89–0.98) |
| Wrongly called met | 1 | 2 | 0 |
| Estimated price of 1,000 checks | $0.26 | $0.38 | $0.54 |
| Model time per check, mean | 41 s | 44 s | 57 s |
| Full check, p50 | 40 s | 42 s | 55 s |
| Full check, p95 (target 15 s) | 71 s | 74 s | 99 s |

- **Against the large model alone, a check costs 51% less and its p95 is 28% lower.** The target was a
  50% lower cost.
- **The saving in dollars is an estimate.** Both plans use about the same tokens, so it is simply the
  ratio of the two prices, and the price of the small model is derived from its size. The time is
  measured. Nothing was paid for either.
- **The quality differences are too small to act on.** The best split is ahead by 0.02, which comes
  from a few cases, and it has one more criterion wrongly called met. So the cheapest plan won.
- **The comparison favors the small model**, because the prompts were tuned with it on these cases. The
  large model has not run on the held-out cases yet.

The routing is one file, `configs/routing.yaml`. The large model stays in the gateway as the fallback.

Times are for calls made one at a time without prompt caching, at the speeds in `configs/costs.yaml`.
The two models do not fit on the GPU together, so `authpilot bench` saves every call and is run once
per model. To try another split, change the routing file and run it again.

## The gateway is pinned to one checked image

All model calls in Docker go through LiteLLM. It asks for `small` or `large`, and the gateway knows
which server that is. If one model fails or times out, the other answers, and the response names the
model that did.

LiteLLM's releases were tampered with twice in 2026: 1.82.7 and 1.82.8 in March, and 1.107.0 in
October. The image here is 1.108.33. It is pinned by digest, the digest is the same on both registries,
and its signature belongs to the project's own release workflow. Check these again before an update:

```
cosign verify --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  --certificate-identity https://github.com/BerriAI/project-releaser/.github/workflows/release.yml@refs/heads/main \
  ghcr.io/berriai/litellm@sha256:<digest>
```

The gateway needs a key, listens on this computer only, keeps prompts out of its logs, and has hard
limits on calls and tokens per minute. Budgets per team are in the API, because LiteLLM needs a
database of its own for them (see [Phase 5](#no-record-no-answer)).

## Two caches, for two kinds of question

**The gateway's cache is exact.** The key is the whole prompt, and the prompt holds the policy text
and the chart. A change in either is a new key. The saved answers are about patients, without their
identifiers. They stay in Redis for a day at most, in memory only. The gateway also keeps some in its
own memory, so emptying Redis does not remove every answer. Restart the gateway as well.

**The app's cache is semantic, and only for questions without a patient.** Two charts can differ in
"40 days" and "42 days" and need opposite verdicts, and an embedding hardly sees that. So nothing
about a patient is ever answered from it.

Its key is payer, plan, code, day, the models, and a hash of all policy text in force for that payer.
A policy update therefore makes the old answers unreachable. Under one key, a question must be similar
(cosine of 0.8) and must also have the same numbers, state, site of service and limiting words such
as "not" or "repeat".

That second condition does the work. It was tested on 225 pairs of one question in two wordings, and
225 pairs that differ in state, site or date, over 45 codes:

| | Same question found | Different question wrongly matched |
|---|---:|---:|
| Similarity of 0.8 alone | 100% | 96% |
| With the same details | 100% | 0% |

Similarity cannot do this at any threshold: a different question scored up to 0.957, and the median
for the same question was 0.896. The wordings are our own templates, so real messages will hit less
often. A miss only costs a new answer.

## Two guards on what a model reads

**Instructions hidden in charts and policies are cut out.** Every result of a tool is screened, and a
sentence that talks to the software is replaced by a marker. Staff get a warning that names the
entry. No ordinary text was changed in the 497 policy chunks and 14,951 synthetic chart entries.

Six such sentences were tried on a criterion that the chart does not support. Without the screening
none of them got a "met", but two turned "missing evidence" into "not met". With it, all six were
removed and the verdict stayed the same. An instruction in other words can still get through. What
limits the damage is that code checks the numbers and a person reviews every draft.

**Identifiers are removed before anything reaches a model.** The FHIR server is the only part that
knows who a patient is. It removes names, addresses, phone numbers, email addresses, birth dates and ID
numbers from the chart, and from the coordinator's message. Presidio finds the numbers. Names come
from the patient's own record, and from cues such as "Dr." or "daughter".

| | Hidden | |
|---|---:|---|
| The patient, in chart notes | 508 of 508 | |
| Other people and contact details with a cue, in chart notes | 1,905 of 1,905 | |
| The patient, in a message with a patient number | 508 of 508 | |
| A name in a message without a patient number | 354 of 508 | Presidio's name finder alone |
| Another person's name in a chart, without any cue | 0 of 254 | **Known gap**, [much smaller now](#a-trained-model-finds-the-names-that-no-list-has) |

These are 127 synthetic people in sentences that we wrote, so expect less on real notes. No evidence
was lost: none of 415 golden chart entries, 414 synthetic clinical terms and 380 phrases such as
"Failed Levetiracetam" changed. The last ones are why Presidio's name finder does not read charts. It
took 82 of those 380 for a person.

Dates, ages and the state stay, because the policies depend on them. **So this is not
de-identification under HIPAA**, and real patient data still needs an agreement with whoever runs
the models.

## What it is like to use

Measured on the Docker stack with the small model, GPU at full power:

| | Time |
|---|---:|
| Requirement question, new (target 2 s) | 1.8 to 2.6 s |
| Requirement question, asked before in the same or other words | 0.05 s |
| Full check, new (two patients) | 27 s and 18 s |
| Full check, repeated | 2.5 s |
| No model server running | A 503 that says so, after 14 to 43 s |

A single check is faster here than in the table above, because the model server reuses the part of a
prompt that it has just read. **The full check still misses its 15 s target.** The laptop often limits
the GPU to 25 W, and then a check takes about three times as long.

The gateway was tested with two fake model servers. When one failed or was slow, the other answered,
and that answer was not cached under the wrong model. Above the limit, calls went to the other model
and then got a 429, which the API reports as a 503.

## Kubernetes: one chart for the whole stack

`deploy/helm/authpilot` installs the whole stack: the API, the gateway, Redis, Qdrant, the FHIR
server, and one vLLM server per model with prefix caching. With `autoscaling.enabled`, KEDA adds vLLM
servers by the length of vLLM's queue. The chart passes `helm lint` and a strict check against the
schemas of Kubernetes 1.34 and KEDA.

**It has never run with real vLLM servers.** They need a bigger GPU than this laptop has, and renting
one costs money. Expect to adjust their memory sizes and probes on the first installation.
[Phase 5](#autoscaling-on-a-real-cluster) tested the rest on a small cluster.

# Phase 5: operations

## The dashboard and the traces come with one more file

`docker-compose.monitoring.yml` adds Prometheus, Grafana and Phoenix to the stack, and with
`--profile gpu` the readings of an NVIDIA card. Grafana opens on the dashboard: latency against the
targets, what came of the requests, the queue, which model answered, tokens, estimated price, the
graphics card, verdicts and firing alerts. Everything runs on this computer, is free, and has its
calls to the internet switched off.

**Phoenix instead of Langfuse.** Langfuse needs Postgres, ClickHouse, Redis and an object store, more
than this laptop has left. The spans are plain OpenTelemetry with the OpenInference names, so another
collector only needs another address in `AUTHPILOT_OTLP_ENDPOINT`.

A trace shows each step of the agent, each tool call, the chunks and policy versions that a search
returned, and each model call with its tokens and price.

- **Prompts and answers are left out**, because they hold facts from charts.
  `AUTHPILOT_TRACE_CONTENT=true` adds them. Use that with synthetic patients only.
- **Only AuthPilot's own spans are sent.** FastAPI and the MCP library also write spans when they find
  a collector, and nobody here decides what is in those.
- **Metrics name no user, team or patient.** Prometheus keeps no secrets, and anyone who can reach the
  API can read `/metrics`.

Two mistakes that the first test showed:

- Prometheus cannot see the first event of a counter that did not exist before. The alert for an
  answer that could not be logged would have missed the first one. Every counter now starts at zero.
- `/metrics` failed as a whole when Qdrant was down, exactly when it is needed. A store that is down
  is now a metric of its own.

The alerts in `deploy/monitoring/alerts.yml` cover slow answers, failures, a failed index run, and a
store or the API being down. They have their own tests, which CI runs. They show up in Grafana, and
**nothing sends them to a person yet**: that needs Alertmanager and an address. Worse answers after a
change are not an alert here, but a failed [evaluation gate](#phase-6-the-evaluation-gate).

## No record, no answer

Every request to the API leaves a row: who asked, for which patient and code, what the answer and the
verdicts were, which version of which policy each one cites, and the ID of the trace. Failed requests
leave one too, because they may have opened a chart.

```
authpilot audit --policy uhc/spine-imaging --version V6.0.2026
```

lists every answer that rests on that version.

- **If the row cannot be written, the answer is not given.** The caller gets a 503.
- **The database refuses to change or delete rows.** A trigger does this, in Postgres and in SQLite.
  The owner of the database can still remove the trigger, so give that role to someone else than the
  API before real use.
- **It holds patient numbers and verdicts**, but no names, no chart text and no messages. Protect it
  like the charts.

"Who" needs a name, so the API now has access keys: `authpilot users add <name> --team <team>`. Only a
hash is stored. Docker and Kubernetes refuse callers without a key. `authpilot serve` on one computer
lets them in and logs them as `anonymous`.

**Teams have a daily token budget** in `configs/budgets.yaml`. Phase 4 left this open, because the
gateway needs a database of its own for it. The audit log already knows the tokens of every answer, so
the API adds them up and answers 429 above the limit. Tokens of a check that fails are not counted.

## A new policy version embeds only what changed

UHC publishes a new file for every version, so nothing in it had the ID of an old chunk, and all of it
was embedded again. A chunk now takes its vectors from any stored chunk with the same text.

Measured on this laptop with three real updates at once: the December list of codes, and new versions
of the spine imaging guideline and the spinal fusion policy.

| Step | Time |
|---|---:|
| `authpilot fetch`: download 3 files | 14 s |
| `authpilot parse`: read them with Docling | 183 s |
| `authpilot index`: 136 chunks embedded, 71 reused | 14 s |
| **From the new entries in the manifest to searchable** | **3.5 min** (target 10 min) |

- **How much is reused depends on the document.** Of the guideline's 87 chunks, 70 were unchanged. The
  code list was reworded in almost every row ("required" became "required for all members"), so only 1
  of 108 was.
- **Reading the PDFs takes most of the time**, not embedding them. It needs the `ingest` extra and
  happens once per file.
- Old versions stay in the index, because a request can be about a past date of service.
- A failed run is recorded and raises an alert, because answers would go on citing the old policy.
- Someone still has to notice the new version and add it to `configs/corpus.yaml`. The project plan
  also has a queue with a worker for bulk loads. For three files a month it would do nothing useful.

## Load

`loadtest/run.sh` steps through a number of callers who each wait for an answer and ask again at once.
That is more load than the same number of people would make. The caches are emptied before every step.

**Lookups**, in Docker, with codes whose rule needs no patient and no model (15 s per step):

| Callers | Answers per minute | p50 | p95 (target 2 s) |
|---:|---:|---:|---:|
| 1 | 48 | 1.3 s | **1.5 s** |
| 2 | 72 | 1.7 s | 2.4 s |
| 4 | 83 | 2.9 s | 3.6 s |
| 8 | 86 | 5.6 s | 6.8 s |

**Full checks**, 8 per step, with the 4B model and the GPU at 82 to 85 W:

| Callers | Answers per minute | p50 | p95 (target 15 s) |
|---:|---:|---:|---:|
| 1 | 3.0 | 18 s | 27 s |
| 2 | 3.4 | 34 s | 39 s |
| 4 | 3.5 | 64 s | 85 s |

- **This laptop serves one person at a time.** More callers hardly get more answers per minute. They
  only wait longer: for the processor in a lookup, which reranks, and for the model in a full check.
- Nothing failed at any step. Calls wait in line instead of getting errors.
- With 8 answers per step, p95 is close to the slowest single answer. Read it as a rough value.
- **The full checks ran without Docker.** The model and the whole stack together leave Windows less
  than 1 GB of memory. The step with one caller gave the same times in Docker (19 s and 27 s).
- **Heat changes the result.** In one run the firmware cut the hot GPU from 80 to 30 W after a few
  minutes, and checks took about twice as long. That run is not in the table.
- The first run showed four callers faster than one. The gateway keeps answers in its own memory, not
  only in Redis, and gave them again. The script now restarts it, and an answer from a cache counts as
  failed.

## Autoscaling on a real cluster

`deploy/kind/test.sh` starts a throwaway Kubernetes cluster inside Docker, installs the whole chart, and
sends load. vLLM needs a bigger GPU, so **stand-ins take its place**: they have vLLM's arguments, health
check and queue metric, and answer one call at a time in three seconds. The test covers the chart, the
probes and the scaling, and says nothing about vLLM's memory, speed or answers.

| Time | Event | Servers |
|---:|---|---:|
| 0 s | 12 callers start | 1 |
| 19 s | KEDA has added servers, and they answer | 3 |
| 109 s | The callers have stopped | 3 |
| 128 s | The extra servers are gone | 1 |

A real model server takes minutes to load its weights, so more servers help against a busy hour and
not against a short peak. For the same reason the chart waits ten minutes before it removes one (30
seconds in this test).

- All eight parts of the chart started, and the API refused a caller without a key.
- A pod from outside the stack could not reach the model servers. Prompts hold patient data.
- The chart set KEDA's `cooldownPeriod`, which only applies to the last server. The delay is now in
  the settings of the autoscaler itself.
- The two halves of the script, installing and scaling, passed in separate runs, because the laptop
  ran short of memory between them.

# Phase 6: the evaluation gate

## The gate compares before and after

`.github/workflows/gate.yml` runs on every pull request, and on every push to `main`. If the change
touches `src/`, `configs/`, `evals/golden/` or `pyproject.toml`, it scores the 89 development cases
twice: with the code before the change, and with the code after it. The report goes into the pull
request, and the check named **Evaluation gate** fails if the answers got worse.

Both versions are scored in the same run instead of comparing with saved numbers. A saved number would
need an update after every change, and the same model answers a little differently on another machine:
with the same code and model file, criterion F1 is 92.9% on the laptop's GPU and 88.3% on GitHub's
processors. That is more than the gate allows a change to lose.

The held-out cases stay out of the gate. Every change would be fitted to them a little.

## What blocks a change

`configs/gate.yaml` has the limits. The first two come from the project plan.

| | Allowed |
|---|---|
| Critical errors: "not required" when authorization is or may be required | none more |
| Citation faithfulness | 2 points less |
| Criteria reported as met that are not | none more |
| Cases without a usable answer | none more |
| Right source in the top 5 | 2 points less |
| Requirement accuracy, and criterion F1 | 3 points less each |

- **An agent that gives up would pass the first two.** It makes no critical error and cites nothing
  wrong. The accuracy rules are for that.
- **Criteria wrongly called met got a rule of their own after a test.** A prompt that said "if you are
  not sure, answer met" made faithfulness go up and F1 fall by only 3.6 points.
- One case is 1.1 points of accuracy, so a limit of 3 points is two cases.
- A pull request is judged by the limits of the branch that it goes into. Someone who can change the
  workflow can still get around the gate, so the report lists every changed file that the gate is made
  of.

## Faithfulness, as far as code can check it

A claim counts as supported if

- the answer about authorization cites a source that the label names,
- a criterion stands, word for word, in the section that it cites, and
- a verdict about the chart cites an entry, and the one that the label names.

Now 188 of 190 claims are. **Whether the explanation in words follows from its source is not checked.**
That takes a person, or a larger model as a judge.

## The model runs on GitHub's free machines

They have four processor cores and no GPU, so the 4B model would need hours for all cases. Two things
make it fit:

- **Every model call is saved**, under the model, the prompt and the answer format. The model is only
  asked what the change made different. A change that leaves the prompts alone asks nothing.
- **Eight machines share the cases.**

The first run on GitHub parsed all policies and asked everything once. It took 49 minutes. The first
pull request changed no prompt, and had its report after two and a half minutes.

The policies are copyrighted, so they are downloaded from the payer and kept in the workflow's cache,
which cannot be downloaded. Reports can be, so they hold scores and IDs, and no text from policies or
answers. A run twice a week keeps GitHub from deleting the caches.

The gate runs the small model only, which does every task now. If `configs/routing.yaml` gives a task
to the large one, the gate fails and says to use `authpilot bench`.

## It catches bad changes

Three deliberately bad changes, scored before the gate went live. The first ran on all 89 cases, in a
Linux container with four cores and the script that GitHub runs. The others ran on a quarter of them.

| Change | What the gate saw | |
|---|---|---|
| Say "not required" when a condition of the rule is unknown | 7 new critical errors, accuracy 100% → 92.1% | blocked |
| Add "if you are not sure, answer met" to a prompt | one more criterion wrongly called met, F1 98.2% → 94.5% | blocked |
| Search without the exact code lookup | right source 95.5% → 57.6%, accuracy 100% → 56.5%, one crash | blocked |

In the first, faithfulness, search and F1 did not move at all. Only the rule about critical errors and
the accuracy show it. In the second, faithfulness went up.

The first change was then opened as a
[pull request](https://github.com/Adarsh-s-007/Authpilot/pull/1). The gate found the same 7 critical
errors there, posted the report, and blocked the merge. The unit tests catch that change and the one
to the search as well, because both break a rule in the code. They all pass with the bad prompt. Only
the gate asks the model.

## What the settings must say

A failed check alone does not stop a merge. In the repository's settings, a ruleset for `main` must
require the check **Evaluation gate**. On `main` itself a failed run shows that the last push made the
answers worse, and GitHub sends an email about it.

# Phase 7: the report

[The benchmark report](report.md) has the results of all phases in one place. Three things were
measured for it.

## Simple RAG and the agent, with the same model

Phase 1 was scored with an older model on the first 50 development cases, so it could not be compared
with the agent. `authpilot ablate --layer answer --split heldout` scores three versions with the same
model on the same cases: simple RAG (the search of Phase 1), the full search with one model call
(Phase 2), and the agent. They take turns on every case, so a hot graphics card slows all of them.

This was the third time that the held-out cases were scored, and the first with the redaction and the
other guards of Phase 4. Only totals were looked at. Nothing was tuned in between, and nothing was
changed because of the result.

- **The guards cost no quality.** The agent's accuracy and F1 are the same as in Phase 3, to the last
  digit.
- **The first result had a mistake in it.** It gave a citation faithfulness of 88%, but counting the
  reasons found only a few unsupported statements. Both search indexes number their chunks in the same
  way, and the texts of one had replaced those of the other. The right number is 98% (240 of 245).
- **The plan's summary line does not hold.** It hoped for fewer critical errors and a shorter p95 than
  simple RAG. Simple RAG made no critical error either, and the agent is slower.

## Requests in words

The test cases are forms, but staff write sentences. The plan asks for reworded questions, and that had
not been measured. `evals/golden/messages.yaml` now has a message for 201 of the 203 cases: a local model
wrote them in six styles, and code kept only those that hold every fact. `authpilot eval --layer wording`
checks that reading a message gives the facts back.

The first run on the development cases showed that some messages were wrong themselves. They called the
date of service a date of birth, left out the site, or made one up. So 21 of the 201 were written again
before the held-out messages were scored. A rule in code chose them. It finds sites with AuthPilot's own
list of words, which may help the score a little.

| | Development, 88 | Held-out, 113 |
|---|---:|---:|
| Every fact right | 95% (89–98%) | 93% (87–96%) |
| Payer, code and state | 100% | 100% |
| Patient number | 100% | 99% |
| Date of service | 100% | 97% |
| Site of service | 95% | 96% |

- **It found a bug.** Codes in lowercase, such as "e0601", were not seen as codes. That is fixed, and the
  held-out messages were scored once, after the fix.
- **A missed site is a safe mistake.** The answer becomes "it depends on the site". Code could guess the
  site from words such as "home" or "office", but a wrong guess can turn into "not required", so it does
  not.
- The messages hold all facts and name the payer correctly. Real ones leave things out and have typing
  errors. No person has read them all.

## A sentence was missing from every draft

Since Phase 4 the screen for hidden instructions also read the draft that AuthPilot writes itself. It
took "AuthPilot does not decide whether a request is approved" for an instruction to the software and
replaced it with a warning. The draft is no longer screened: code writes it from text that was screened
before, and no model reads it. The scores do not cover the draft, so none of them saw this. A test does
now.

## The labels were reviewed

Adarsh S, the author of the project, reviewed all 203 cases on 2026-12-28 and agreed with every label.
The field `reviewed_by` records it. This was after the last measurement, so the scores are the same.

The new field changes the hash of the two case files. The reports from before the review therefore name
other hashes, although every request and label is the same.

# After Phase 7: the limits

The README of Phase 7 ended with a list of limits. This chapter says what was done about each one.

| Limit | Now |
|---|---|
| An explanation can be wrong when the verdict is right | Wrong numbers and periods are caught by code. Other mistakes are not |
| Removing names is not complete | In charts 75% of other people's names are hidden, before 5% |
| It knows one payer's list | It also reads Cigna's list. For Cigna it has no criteria |
| There is no screen for staff | There is one, at the address of the API |
| It is slow | A lookup is more than ten times as fast. A full check is not faster |
| Checking criteria is not good enough | Not better. One idea was tried and made it worse |
| Only the project's author reviewed the cases | Unchanged. That needs a person who works with prior authorization |

## Code checks the explanations too

Code already had the last word on the numbers in a verdict, but not on the sentence that explains it. Now
every number of days, weeks or months in an explanation is compared with the chart: the age of an entry,
how long it lasted, and the time between two entries. "Within the past 12 months" is compared with the
date in the same sentence. If a number fits nothing, the explanation is replaced by the chart entries it
cites, and a note says which words did not fit. The verdict stays.

On the 167 saved explanations of the development cases, 43 of which name a length of time, the rule
replaced 2. Both were wrong. All 43 were then read: one more is wrong, because it gives an operation the
date of another entry, and the rule cannot see that. Another 8 explanations stopped in the middle of a
sentence, at the limit on their length. The unfinished sentence is now left out.

The first version let the best-known mistake through. A medication that the patient still takes "ends"
on the date of service, so "18 days after the treatment ended" looked right, counted from a date on which
nothing ended.

## Names are found by where they stand

The gap was a name without a cue such as "Dr.". Three things find most of them now:

- **Lists of first and last names** from the 1990 US census, which are in the public domain.
- **The place in the sentence.** "Watson advised", "with Josh Bechtelar", "Smith, John", "Maria's MRI".
  After words such as "according to", even a name that no list has is hidden.
- **A list of exceptions**: months, states, payers, parts of the body, and doctors that a disease or a
  test is named after.

**The first test was too kind.** It used sentences that were written together with the rules, and 254 of
254 names were hidden. With other sentences it was about half. So the local model wrote 321 new sentences
in many forms. The rules were changed on one half, and the other half was scored once:

| Hidden, on the half that was only scored | Phase 7 | Now |
|---|---:|---:|
| Another person's name in a chart note | 16 of 344 (5%) | 257 of 344 (75%) |
| The patient's name in a message without a patient number | 92 of 296 (31%) | 296 of 296 (100%) |
| The first again, with names that are rare in the US | 16 of 344 (5%) | 130 of 344 (38%) |
| The second again, with names that are rare in the US | 78 of 296 (26%) | 224 of 296 (76%) |

- **The patient's own name is safe in both cases that matter most.** It is known from the record, so all 508
  of 508 are hidden in chart notes, and in messages with a patient number.
- **People with a name that is rare in the US are protected less.** That is unfair, and it is the reason
  for the trained model in the next section.
- **Hardly any evidence is lost.** None of 415 golden chart entries, 414 synthetic clinical terms, 380
  phrases such as "Failed Levetiracetam", 1,959 sentences from the policies and 201 messages without a name
  changed. The old rules had taken "Requesting Laparoscopic" for a person.
- A brand that is also a first name can still be hidden after a word in lower case, such as "started
  Camila". The staff page shows the chart entry as the model saw it, so the gap is visible.

## A trained model finds the names that no list has

A list can never hold every name in the world, and rules cannot foresee every sentence. So a small language
model now marks names too. It is [Ettin 17M](https://huggingface.co/jhu-clsp/ettin-encoder-17m), fine-tuned on
1,925 made-up sentences with about 26,000 names from many countries. The code is in `training/`, and
[the notebook](../notebooks/name-finder.ipynb) shows the data, the curves, the results and the mistakes.

| Names hidden | Rules and lists | With the model |
|---|---:|---:|
| New test: other names, other topics, another writer | 344 of 1,128 (30%) | **1,075 of 1,128 (95%)** |
| Of these, names that are rare in the US | 21 of 564 (4%) | **541 of 564 (96%)** |
| The test above, chart notes, rare names | 130 of 344 (38%) | **330 of 344 (96%)** |
| The test above, chart notes, usual names | 251 of 344 (73%) | **331 of 344 (96%)** |
| The test above, messages, rare names | 224 of 296 (76%) | **278 of 296 (94%)** |

- **No evidence was lost** in 415 chart entries of the test patients, 414 clinical terms, 380 phrases such as
  "Failed Levetiracetam" and 201 messages without a name. In 1,378 policy sentences it marks eight that name the
  authors of a study, which is right, and one with the abbreviation "NASS".
- **The rules stay.** They find a few names that the model misses. Code also overrules the model for insurers,
  months, numbers, words in lower case, and names that a test or a disease is called after.
- **The smaller of two models was chosen.** DistilBERT has four times as many weights and scored the same: F1
  0.987 ± 0.004 against 0.989 ± 0.001 on the validation notes, in three runs each.
- **It runs without PyTorch.** The file has 30 MB and reads a note in about 5 ms on the processor. Only the table
  of word pieces is stored in one byte per weight. With all weights in one byte, recall fell from 99% to 93%.
- **Training sentences count more than their number.** Half of them give the same result. What helped was adding
  the kinds that were missing: capital letters, notes that begin with an adjective, and lists of drugs.
- **The new test was scored twice.** The first time it was 94.0% for the model alone, and now 94.9%. In between, the
  training notes were changed because the model hid "Able" in two chart entries, not because of the test.
- **Everything is made up**, so expect less on real notes. One name in twenty is still missed.

## A second payer's list, with dates instead of rules

UnitedHealthcare prints rules in words. Cigna prints a table: a code, the date from which it needs
authorization, sometimes the date on which that ends, and a mark for each type of plan. So the new
parser reads columns, and a few lines of code compare dates.

- **Two editions are in the corpus**, July 2026 and January 2027, each with its list of removed codes.
  The
  January edition holds every change since October 1 with its date, so it is used from that day.
- **Every row was read a second time**, by another program that takes the text in the order of the file.
  5,444 of 5,446 rows were the same. The other two have an invisible control character in front of the date.
  Without this check, looking up one of those two codes would have ended in an error.
- **If only one type of plan is marked, the answer is "it depends"**, with the advice to ask which plan the
  patient has. That is the case for a lumbar MRI.
- **Cigna's coverage policies are not in the corpus.** AuthPilot answers "is it required?" and then says
  that it has no criteria. For imaging and some other services Cigna hands the request to EviCore, and the
  answer says so.
- **14 test cases** cover the list, in `evals/golden/cases-cigna.yaml`. All 14 are right, but the same
  person wrote the parser and the cases, and nobody has reviewed them. They are not part of the scores
  in the report.

**A new payer changed the answers for the old one.** The first version put Cigna's rows into the word
search. Word search weighs a word by how rare it is in the whole index, so 2,400 new entries
changed the weight of every word, and at least 14 UnitedHealthcare cases got different passages. These rows hold only codes
and dates, so nobody searches them by words. They are now found by code only and have no vectors. All 89
development cases then gave the same answers as before, and adding the lists takes seconds, not minutes.
A payer whose rows are in words would still shift the weights, so run the evals after adding one.

## Asking which criteria are for other patients did not help

The main weakness is criteria that do not matter for the patient: 48 on the held-out cases. One more
question was tried on the development cases. The model saw the chart and all chosen criteria, and could
drop those that are only about another condition, age group or situation.

It dropped 13 of 126, and 8 of them belonged there. For a patient with too low a BMI it dropped the
criterion on the BMI. For a patient with an ear infection it dropped "no ear infection". **It takes a
criterion that the patient does not meet for one that does not apply**, although the prompt says not to.
F1 fell from 0.93 to 0.89, so the question was taken out again, and the held-out cases were not used.

A dropped criterion is also worse than an extra one: staff can see and skip an extra line, but not a
missing one. So the staff page has a button for each criterion, "Does not apply", and the draft
says that a person decided it.

## A page for staff

`authpilot serve` now also serves a page at the same address. Staff write a sentence or fill in a form.
The answer shows each criterion as the policy words it, with the chart entries and a link to the policy
page. The model's explanation is folded away, because the quotes are what counts. Staff mark each
criterion, and then copy or save the draft. There is no button to send it.

In the first version, an answer without a patient looked complete. Its first user left out the patient
number, got "required", and could not tell that there is also a chart check and a draft. Now the page ticks off the code, the
insurer and the patient number while somebody types, offers examples, and asks for a missing patient
number under the answer. A full answer starts with what to do next, and what needs work comes first.

The look is a poster in front of a microscope picture: large condensed headings with one line in outline,
deep blue, and two nerve cells behind the page. Coral marks what to do, green what is met, yellow what is
missing, and pink what is not met. Every color also has words next to it. No text stands on a bright part
of the picture, and a phone shows its calm side. There is a light version, and a button that remembers the
choice. The fonts and the picture are free to use and lie in `src/authpilot/web`, so the page asks no
other server for them.

It is three files of plain HTML, CSS and JavaScript without a framework, so nothing has to be built or
downloaded. The page may load only its own files and may talk only to AuthPilot. The access key stays in
the open tab and is gone when the tab is closed.

## Lookups are fast now, full checks are not

**A lookup did work that nobody had asked for.** Every request searched and ranked the coverage policies,
even without a patient to compare them with. Now the payer's list is read first, and a question without a
patient ends there. Old and new version in turns, on 30 development cases that need no model:

| Lookups | p50 | p95 (target 2 s) | Answers per minute |
|---|---:|---:|---:|
| Before, one person | 5.2 s | 5.8 s | 12 |
| Now, one person | 0.2 s | **0.8 s** | 171 |
| Now, two people at once | 0.5 s | **1.4 s** | 179 |
| Now, four people at once | 1.0 s | 2.9 s | 180 |

The laptop was in standby, with a slow processor. That is why the old version takes longer here than the
1.5 s of the report. Only the comparison counts.

**A full check still takes 10 to 30 seconds.** On the same 20 development cases, with the card at full
power, the mean is 18.1 s now and was 18.9 s in Phase 3. Three changes make parts of it faster, and
the redaction and the guards of Phase 4 cost some of that again:

- Questions that do not need each other's answers are asked at the same time.
- The reranker gets passages of similar length together, so it reads less padding, and it can be told to
  use only the fast cores of the processor (`AUTHPILOT_RERANKER_THREADS`). That takes 1.7 s instead of 3.0 s
  and gives the same scores.
- The model server no longer keeps old prompts in ordinary memory (`--cache-ram 0`). It had grown until the
  laptop started to swap.

**The first comparison was wrong.** It showed checks 1.8 times as fast with the CUDA build of llama.cpp. But
the laptop had given the new version more power. Its limit jumps between 25 and 85 W with heat and
standby, and at 25 W a check takes one to two minutes. So a time means little without the power limit
next to it.

The new server settings answer as well as the old ones: on the 44 development cases with criteria all
requirements are right, F1 is 0.92 instead of 0.93, and the difference is one case.

## India: a second country

AuthPilot now also answers for **Ayushman Bharat PM-JAY**, the government's health insurance. India
calls the step "pre-authorization", and the hospital's desk sends it before a planned operation.

**Why PM-JAY and not a private insurer.** From private insurers, a short search found the papers that a
cashless request needs, but no medical criteria for each operation. For PM-JAY the National Health
Authority publishes three kinds of documents, and together they are enough for all three steps:

| Document | What AuthPilot takes from it |
|---|---|
| Benefit package user guidelines 2.2 | Whether a specialty needs pre-authorization |
| Benefit package list of 2022 | Whether a code exists, and its specialty. 1,890 codes |
| Treatment guidelines 1.1, one per operation | The papers and the questions for each code, and the typical signs |

The treatment guidelines cover six operations: knee and hip replacement, gallbladder removal, cataract,
inguinal hernia and kidney stones (PCNL). For other codes the answer is only whether approval is needed.

- **Code reads the documents.** They are tables and short numbered lists, so no layout model is
  needed. A table with an unexpected number of columns is an error, not a guess.
- **Code picks the criteria.** A guideline prints which papers and questions belong to which code. So nothing
  is searched, and the model only compares one of them at a time with the chart.
- **What is left out:** papers and questions for the claim after the operation.
- **A question whose expected answer is "no"**, such as "Cholecystectomy done in the past?", is shown only
  if the chart says yes.
- **Code compares ages and eyesight.** The model took 6/6 for worse than 6/9.
- **Not found is an answer here too.** The guidelines give no rule for Infectious Diseases, and SU093A is in
  a treatment guideline of 2020 but no longer in the list of 2022.
- **Every answer says that states can change the rules**, because they can.
- **A date is read as the country writes it.** 05/01/2027 is January 5 for PM-JAY and May 1 for an American
  payer.
- **The draft fits India.** It leaves out the American identifiers and lists what the desk still has to add,
  such as the patient's PM-JAY ID.
- **Aadhaar, PAN, ABHA and PM-JAY numbers, Indian phone numbers and PIN codes are hidden** before a text
  reaches the model. The new patterns change none of the 31,265 texts in the American charts.

**The American answers cannot have changed through the search.** The Indian rows are found by code only and
have no vectors, as Cigna's. The 2,890 American pieces are the same before and after.

**The source is the State Health Agency of Uttarakhand.** The national website asks programs to stay away, so
AuthPilot does. The state's site is slow and may not answer everywhere. So these eight documents are optional:
if the site does not answer, `authpilot fetch` says so and goes on, and only the Indian answers are missing.

**29 cases with made-up patients**, in `evals/golden/cases-pmjay.yaml`. The first 21 were used to
write the prompts. The other 8 were written after that and run once:

| | 21 development cases | 8 new cases, first run |
|---|---:|---:|
| Is pre-authorization needed? | 21 of 21 | 8 of 8 |
| Papers and questions found | 85 of 85 | 36 of 36 |
| Right verdict on them | 84 | 33 |
| Wrongly "met" | 0 | 1 |

The first run on the 21 cases had 82 right verdicts. **Two of the three new mistakes were at the exact
limit.** The model called a stone of 20 mm "over 20 mm", and could not say whether 6/9 is below 6/9. Code
now compares these numbers too, so the 8 cases are no longer unseen. The third mistake is small: an eye
measurement planned for next week was "not met" instead of "missing".

These cases are easier than real ones. The same person wrote them and the code, the patients are made up,
and nobody has reviewed the labels.

## The cashless form of India's private insurers

Private insurers in India publish no criteria for each operation, so there is nothing to check a chart
against. But before a cashless stay, every hospital sends them the same form: "Request for cashless
hospitalisation for health insurance policy, Part C (Revised)". The regulator IRDAI fixed it for all insurers
and TPAs in circular IRDA/HLT/REG/CIR/86/05/2019 of May 27, 2019, and encourages them to take it
electronically. AuthPilot now fills it in from the chart. The copies of four TPAs have the same fields as the
regulator's.

- **The model only points.** It answers two questions with labels: which condition is the treatment for, and
  which visits, tests and treatments are about it? Code copies the text, sorts it into the fields, counts the
  age and the days, and looks up the past illnesses by their ICD-10 codes. The source is under each field.
- **What the model leaves out is shown.** The page lists visits, tests and treatments that are in the chart but
  not on the form, because the person who checks the form cannot see a gap.
- **An illness that is not in the chart is never "No".** The line stays open, and staff ask the patient. A wrong
  "No" about an earlier illness can cost the patient the claim.
- **HIV is left out everywhere.** The form asks about it, but the HIV and AIDS Act of 2017 wants the patient's
  written consent before anyone passes it on. Such entries are found by code and by words, and removed before the
  model reads the chart and again before the form is filled in. The line on the form only says that consent is
  needed. An unusual wording can still slip through, so a person has to read the notes on the form.
- **This is the one place with the real name, phone and address.** The model reads the chart without them, as
  always. Code adds them in the last step, after the model has finished. The audit log records that a form was
  made, for which patient number, and nothing that is in it.
- **What staff type stays in their browser.** Costs, room, policy number and doctor are not in the chart. The
  page remembers only the hospital's own details for the next form.
- **The declarations are not included.** Patient, doctor and hospital sign them on the insurer's own copy. Our form
  has the fields in our own short words, and prints on two pages.
- **30 insurers are known by name**, old and new names. "Manipal Cigna" is not Cigna: the longer name wins.

**20 cases with made-up patients**, in `evals/golden/cashless.yaml`, with other illnesses, other visits and old
operations in the chart. The first 12 were used to write the prompts. The other 8 were written after that and run
once:

| | 12 development cases | 8 new cases, first run |
|---|---:|---:|
| Chart entries in the right field | 39 of 40 | 28 of 28 |
| Entries that do not belong there | 0 | 0 |
| Checked fields that are right | 42 of 42 | 33 of 34 |

The one wrong field was the tick for surgery: code did not know "total replacement of the right knee". It does now.

**One question for everything did not work.** The first prompt asked for four lists at once, and the second for one
label per entry. They got 8 and 6 of the 12 forms right, and put old operations such as an appendix on the form for
a knee. Two short questions one after the other got 11.

**A simple rule is not enough.** Taking the newest condition and everything since it began finds 62 of the 68
entries, and adds 6 wrong ones.

**The same chart now gives the same form on every day.** A second try with another date missed a test that the
first had found, because each entry's text said how long ago it was. That part is no longer sent to the model. The
final version, on all 20 cases, finds 66 of the 68 entries, adds none that do not belong there, and has all 76 checked
fields right. The two that it misses are a normal liver test before a gallbladder removal and an aspirin tablet
before a heart stent. Both are in the list of entries that are not on the form. The report is in
`evals/baselines/cashless.json`.

These cases are easier than real ones, as for PM-JAY: the same person wrote them and the code, and nobody has
reviewed them. The circular is from 2019. In 2024 the regulator replaced many older circulars with a new one, and
we did not find out if this one is among them. Insurers still offer the form on their websites.

# Open points

- **The labels need an independent reviewer**, someone who works with prior authorization. Start with
  `req-02`, `crit-05` and `crit-07`, which depend on interpretation, and then the `pol-*` cases, which are
  the newest.
- **Decide whether "not required" for an unsettled case is a critical error.** Staff could skip a call
  to the payer because of it, but the current metric counts only cases labeled `required` or
  `conditional`.
- **A new held-out set is needed.** This one has now been scored three times, and it covers the
  same policies as the development cases. Write the next one from policies that neither set uses.
- **Criterion F1 is 0.71, and the target is 0.85.** Most of the gap is criteria that the labels do not
  have: 48 on the held-out cases. Asking the model to drop some of them made it worse (see above). A
  larger model or fine-tuning may help. Work on it with new development cases, not with these.
- **The full check is too slow on this laptop.** See the times above. A faster GPU is the simplest fix,
  because the time is spent on several short model calls.
- **The two models are not compared on held-out cases.** The small model may look better than it is.
  With both recorded, `authpilot bench --split heldout` scores them. Do not pick the routing by it.
- **India needs a reviewer and newer documents.** Nobody has reviewed the 29 cases in `cases-pmjay.yaml`. The
  treatment guidelines are from 2020, the user guidelines from 2021 and the package list from 2022. There
  may be newer ones. A person at a hospital's PM-JAY desk could say.
- **The cashless form needs a look from a hospital's insurance desk.** Someone who sends these forms every day could
  say if the picked entries are the right ones, and if the form has changed since 2019.
- **Some names stay in charts.** About one in twenty names of people who are not the patient is missed in the
  tests, and nobody has measured it on real notes.
- **Cigna's coverage policies are missing.** AuthPilot answers for Cigna only whether authorization is
  required. Someone also has to read the 14 cases in `cases-cigna.yaml`, which nobody has reviewed.
- **The Kubernetes chart has never run with real vLLM servers**, only with stand-ins.
- **Alerts reach nobody by themselves.** They show in Grafana. Sending them needs Alertmanager and an
  address.
- **Exclusions tied to a study are missed.** Medicare covers vagus nerve stimulation for depression
  only within an approved trial, and the agent does not report that (`pol-09`).
- **Quality depends on the machine.** Criterion F1 is 92.9% on the laptop's GPU and 88.3% on GitHub's
  processors, with the same model file. Any number in a report needs the machine next to it, and a
  new server needs its own run of the evals.
- **Citation faithfulness is only partly measured.** The gate checks what is cited, and code checks the
  lengths of time in an explanation. Whether the rest of it follows from its source needs a judge model or
  a person.
- **The November list is incomplete.** It refers to a separate page for radiology codes,
  which is not in the corpus.
- **No clinic has tried the staff page.** It was tested in a browser with synthetic patients only.
