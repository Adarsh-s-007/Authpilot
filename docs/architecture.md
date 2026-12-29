# Architecture

How AuthPilot is put together, and which file does what. The reasons behind each choice are in
[decisions.md](decisions.md), and the measurements are in the [benchmark report](report.md).

## The whole system

```mermaid
flowchart LR
    staff([Staff]) -->|a sentence or a form| page[Web page]
    page --> api[API<br/>access key, budget, audit log]
    api --> agent[Agent<br/>nine fixed steps]
    agent --> tools{{MCP tools}}
    tools --> fhir[(FHIR server<br/>synthetic patients)]
    tools --> search[Search<br/>code lookup, hybrid, reranker]
    search --> index[(Qdrant<br/>policy versions)]
    agent --> gateway[Model gateway<br/>routing, fallback, cache, limits]
    gateway --> small[Small model]
    gateway -.->|fallback| large[Large model]
    ingest[Ingestion<br/>fetch, verify, parse, embed] --> index
    payers([Payer and CMS files]) --> ingest
    api --> log[(Postgres<br/>who asked what)]
```

Three more things watch it: Prometheus and Grafana for numbers and alerts, Phoenix for the trace of
each request, and the evaluation gate for every change to the code.

## What happens to a request

A coordinator writes: "Lumbar spine MRI (CPT 72148) for patient #1042, payer: UnitedHealthcare
commercial."

```mermaid
flowchart TD
    read[1. Read the request] --> code[2. Find the code]
    code --> chart[3. Read the chart]
    chart --> list[4. Read the payer's list]
    list --> need{5. Is authorization<br/>required?}
    need -->|a patient is named| search[6. Search the policies]
    need -->|no patient| person
    search --> find[7. Find the criteria]
    find --> check[8. Check each criterion]
    check --> draft[9. Draft the request]
    draft --> person([A person reviews and submits])
```

| Step | What does it | Uses a model |
|---|---|---|
| 1. Read the request | Finds payer, procedure, patient number, state and site. Asks back if the payer or procedure is missing | Yes, after identifiers are removed |
| 2. Find the code | Uses the code in the text, or our own list of 20 everyday names | No |
| 3. Read the chart | Diagnoses, procedures, medications, observations and notes, as they were on the date of service, with identifiers removed | No |
| 4. Read the payer's list | Looks up the code in the list that was in force | No |
| 5. Is it required? | Code reads the rule in the list: age, state, site, diagnosis, cost, dates, type of plan | Only to compare two names of a condition |
| 6. Search the policies | Searches the criteria. At the same time, looks for notes that a visit or treatment never took place | The embedding model and the reranker, and the model for the notes |
| 7. Find the criteria | Picks the section for this patient, and labels each statement in it | Yes |
| 8. Check each criterion | The model points at chart entries. Code compares dates, lengths and measurements, also in the explanation | Yes |
| 9. Draft the request | A FHIR bundle, and a list of what is missing | No |

**Private insurers in India** publish no criteria, but share one form for a cashless stay. For them the
path is shorter:

| Step | What does it | Uses a model |
|---|---|---|
| Read the request, read the chart | The same as steps 1 and 3 | Yes, for the request |
| Pick the entries | Which condition is the treatment for, and which visits, tests and treatments are about it? | Yes, and it answers only with labels |
| Fill in the form | Code copies the entries into the fields, and counts age and days. It reads the real chart, with name, phone and address | No, the model has finished |

A request with a form instead of a sentence starts at step 2. A question without a patient ends after
step 5, because there is no chart to check.

**The order is fixed.** The model never picks a step or a tool. No tool can submit anything, and a test
fails if one is added.

## Rules that hold in code

A prompt can be ignored by a model, so these are not left to one:

1. Only policies of the request's payer that were in force on the date of service are searched.
2. "Required" and "not required" must rest on the payer's list. Otherwise the answer is "not found,
   check with the payer".
3. A criterion is the policy's own text, copied by code from the place that it cites.
4. A verdict that cites no chart entry becomes "missing evidence".
5. Numbers are compared by code. It can only lower a verdict, never turn one into "met".
6. An explanation with a number or a date that the chart does not hold is replaced by what the chart
   says.
7. If a request cannot be written to the audit log, no answer is given.
8. On the cashless form, an illness that is not in the chart stays open. It is never "No".
9. Entries about HIV and sexually transmitted diseases reach neither the model nor the form.

## Parts

| Folder | What is in it |
|---|---|
| `src/authpilot/ingest/` | Download and verify the policies, read PDFs and web pages into sections, split them into chunks, index them. `pmjay.py` reads the documents of India's PM-JAY |
| `src/authpilot/retrieval/` | The code lookup, dense and keyword search, the reranker, and the list of abbreviations |
| `src/authpilot/agent/` | The nine steps, the parser for the payers' rules, the criteria from India's treatment guidelines, the entries for the cashless form, and the comparisons in code |
| `src/authpilot/tools/` | Four MCP servers: `fhir`, `policy-search`, `code-lookup`, `request-drafter` |
| `src/authpilot/fhir/` | Reading charts, and making the synthetic patients |
| `src/authpilot/guardrails/` | Removing identifiers with rules and a small trained model, and cutting out instructions hidden in charts and policies |
| `training/` | Making the notes for that model, training it, and measuring it. The results are in `notebooks/` |
| `src/authpilot/rag/` | The model client, and the single call of Phase 2, kept for comparison |
| `src/authpilot/ops/` | Audit log, access keys, budgets, metrics and traces |
| `src/authpilot/evals/` | Test cases, scores, comparisons and the evaluation gate |
| `src/authpilot/web/` | The page for staff: one HTML file, one script and one style sheet, without a framework |
| `src/authpilot/api.py`, `cli.py` | The API, which also serves the page, and the command line |
| `src/authpilot/cache.py`, `routing.py`, `drafting.py` | The answer cache, which model does which task, and the draft |
| `src/authpilot/cashless.py` | The cashless form, filled in from the picked entries |

## Settings

Everything that changes without a change in the code is in `configs/`:

| File | What it sets |
|---|---|
| `corpus.yaml`, `corpus.lock.json` | Every policy version, the dates it was in force, and the hash of its file |
| `glossary.yaml` | Abbreviations, everyday names, and codes of 20 procedures |
| `payers.yaml` | How staff write each payer, and plans that are not covered |
| `routing.yaml` | Which model does which task |
| `gateway.yaml` | Model servers, fallback, cache and limits of the gateway |
| `budgets.yaml` | Model tokens per team and day |
| `costs.yaml` | Estimated prices and measured speeds of the models |
| `cashless-form.yaml` | The fields of the cashless form of India's insurers, in our own short words |
| `gate.yaml` | How much worse a change may make the answers |

Addresses, keys and passwords are in `.env`, which Git ignores.

## Three ways to run it

| | Search index | Patients | Models | Good for |
|---|---|---|---|---|
| Command line | A folder on disk | Files | One local server | Trying it, evals, development |
| `docker compose` | Qdrant | HAPI FHIR | Through the gateway | The full system on one computer |
| Helm chart | Qdrant | HAPI FHIR | vLLM, scaled by KEDA | A cluster with GPUs. **Tested only with stand-ins for vLLM** |

The code is the same in all three. Settings decide which one it is.

## Where it differs from the plan

| Plan | Built | Why |
|---|---|---|
| OpenSearch for keywords | Qdrant does both kinds of search | One service less |
| Langfuse for traces | Phoenix | Langfuse needs four more services. The traces are standard OpenTelemetry, so either works |
| vLLM on Kubernetes | llama.cpp on a laptop. The chart for vLLM exists | No budget for a bigger GPU |
| Large model for criteria | Small model for everything | The large one was not measurably better |
| Celery worker for ingestion | `authpilot index` | A few files a month need no queue |
| A Streamlit page for staff | A plain web page that the API serves | No extra service, and the browser runs only our own files |
| RAGAS-style faithfulness | Citations are checked by code | A judge model would need another, larger model |
