# AuthPilot

AuthPilot helps clinic staff with prior authorization, the approval that a health insurer (the payer)
wants before some procedures. It does three things:

1. It says whether the payer requires authorization for a procedure.
2. It checks the patient's chart against the payer's criteria, one by one.
3. It drafts the request and lists the documents that are missing.

Every answer names the policy, its version and page, and the chart entry that it rests on. **A person
reviews and submits every request.** AuthPilot never approves, denies or sends anything.

It covers UnitedHealthcare commercial plans and Medicare coverage rules: 18 policies in 21 versions.
All patients are synthetic. This is a student project and not for use with real patients.

## An example

> Lumbar spine MRI (CPT 72148) for patient #1042, payer: UnitedHealthcare commercial.

| | Answer | Rests on |
|---|---|---|
| Is authorization required? | **Yes** | Prior-authorization list of December 1, 2026, pages 22–23 |
| Seen in person for this episode | Met | Imaging guideline V7.0.2026, page 2382. Two visits in the chart |
| Six weeks of treatment did not help | Met | The same page. Physical therapy, a medication and the later visit |
| Seen again after the treatment | Met | The same page. The later visit |

Patient 1043 has the same request but no second visit. That criterion becomes **missing evidence**, and
the draft asks for the document.

## Results

Measured with a free 4-billion-parameter model on a laptop. The scores and the time of a full check come
from 114 test cases that were not used for tuning.

| | Simple RAG | AuthPilot | Target | |
|---|---:|---:|---:|---|
| The right source is in the first five results | 51% | **95%** | 90% | met |
| "Is authorization required?" is answered correctly | 60% | **96%** | 95% | met |
| Says "not required" when it is, or may be | 0 of 74 | 0 of 76 | 1% at most | none seen |
| Criteria: found, and judged correctly (F1) | 0.42 | **0.71** | 0.85 | **missed** |
| Statements that rest on what they cite | | **98%** | 95% | met |
| Looking up a requirement in the payer's list, p95 | | 1.5 s | 2 s | met |
| Checking all criteria, p95 | 19 s | 34 s | 15 s | **missed** |
| Estimated price, against a larger model | | −51% | −50% | met |
| Time until a new policy version can be searched | | 3.5 min | 10 min | met |

Simple RAG uses the same model. p95 means that 95 of 100 answers are at least this fast. One in three
lookups depends on the patient and needs the model, and those take 9 seconds or more. The last two rows
come from other tests.

[The benchmark report](docs/report.md) has the full numbers, how they were measured, and what they do
not show.

## How it works

```mermaid
flowchart LR
    request([Request]) --> agent[Agent<br/>eight fixed steps]
    agent --> chart[(Patient chart<br/>FHIR)]
    agent --> search[Search<br/>code lookup, hybrid, reranker]
    search --> policies[(Policy versions)]
    agent --> models[Model gateway<br/>small and large model]
    agent --> draft([Draft for a person])
```

- **The steps are fixed.** The model answers small questions. It never picks a step or a tool.
- **Code reads the payer's list**, compares numbers and dates, and copies every quote and citation, so
  the model cannot invent them.
- **Only policies in force on the date of service are used.** If none settles the question, the answer
  is "not found, check with the payer".
- **Names, addresses and ID numbers are removed** before a model sees a chart.
- **Every change is tested.** A pull request that makes the answers worse is
  [blocked](https://github.com/Adarsh-s-007/Authpilot/pull/1).

[Architecture](docs/architecture.md) shows the parts. [Decisions and findings](docs/decisions.md) says
why each one is the way it is.

## Try it

You need Python 3.11 or later. Searching works without a graphics card and without a model.

**1. Install it and get the policies.** On Windows, in PowerShell, from the project folder:

```powershell
py -3.11 -m venv $HOME\.venvs\authpilot
& $HOME\.venvs\authpilot\Scripts\Activate.ps1
pip install -e ".[dev,ingest]"

authpilot fetch            # download the policies
authpilot parse            # read them, 10 to 30 minutes, only once
authpilot index            # split and embed them, about 3 minutes
authpilot patients build   # make the synthetic patients
```

On Linux and macOS only the first two lines differ: `python3.11 -m venv .venv` and
`source .venv/bin/activate`.

**2. Search.** This shows what the policies say, without a model:

```powershell
authpilot check "Lumbar spine MRI" --patient 1042 --search-only
```

**3. Start a model.** Any server with the OpenAI API and JSON-schema output works, such as vLLM, Ollama
or llama.cpp. The results above use [Qwen3.5-4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) (2.7 GB) on
[llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13597), which needs about 4 GB of memory
on the graphics card:

```powershell
llama-server -m Qwen3.5-4B-Q4_K_M.gguf --alias qwen3.5-4b --port 8081 -ngl 99 -c 8192 -np 1 --no-cache-prompt --reasoning off
```

Copy `.env.example` to `.env` and set these lines:

```
AUTHPILOT_LLM_BASE_URL=http://127.0.0.1:8081/v1
AUTHPILOT_LLM_MODEL=qwen3.5-4b
AUTHPILOT_LLM_TEMPERATURE=0
```

**4. Ask.**

```powershell
authpilot request "Lumbar spine MRI (CPT 72148) for patient #1042, payer: UnitedHealthcare commercial"
authpilot serve            # or as an API: http://127.0.0.1:8000/docs
```

Only one command at a time can use the search index on disk, so stop `authpilot serve` before you run
another one.

## Run the full system

`docker compose` adds the model gateway, a FHIR server, the caches and the audit log. It needs about
4 GB of memory besides the model. Do step 1 above first, because the image has no PDF reader. Then set
`AUTHPILOT_GATEWAY_KEY` and `AUTHPILOT_DB_PASSWORD` in `.env`. `.env.example` says how to make them up.

```powershell
docker compose up -d --build
docker compose exec api authpilot fetch
docker compose exec api authpilot index
docker compose exec api authpilot patients build
docker compose exec api authpilot patients load
docker compose exec api authpilot users add <name> --team <team>   # shows the access key once
```

The API is on port 8000 and wants the key as a bearer token. The FHIR server keeps patients in memory,
so run `patients load` again after it restarts. `authpilot audit` shows who asked what.

Dashboards and traces are in a second file:

```powershell
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml up -d
```

![The top half of the Grafana dashboard](docs/images/dashboard-top.png)

Grafana is on port 3000 and the traces are on port 6006. [What they show](docs/operations.md) has
samples of both. All ports are open to this computer only.

For Kubernetes there is a Helm chart in `deploy/helm/authpilot`. It was tested on a small cluster with
stand-ins for the model servers, not yet with real ones.

## Measure it

```powershell
pytest                                          # the tests, no model needed
authpilot eval                                  # the search, on the development cases
authpilot eval --layer answer                   # full answers
authpilot ablate --split heldout                # what each stage of the search adds
authpilot ablate --layer answer --split heldout # simple RAG against the agent
authpilot bench                                 # small against large model
```

Tune on the development cases only. A held-out case that led to a change is no longer held out.

## Limits

- **Only the project's author has reviewed the test cases.** Nobody who works with prior authorization has
  checked them.
- **Checking criteria is not good enough to rely on.** AuthPilot finds 89% of the criteria and judges 93%
  of those correctly, but it also lists some that do not matter for the patient.
- **An explanation can be wrong when the verdict is right.** Read the quoted policy and chart entries, not
  only the explanation.
- **It is slow on a laptop**, and it serves one person at a time.
- **It knows one payer's list.** Another payer's wording needs new patterns in the code.
- **Removing names is not complete.** Names in a message without a patient number, and people who are not
  the patient, can be missed. This is not de-identification under HIPAA.
- **There is no screen for staff**, only the API and the command line.

## Data and licenses

The policies are copyrighted and contain procedure descriptions that belong to the American Medical
Association. They are downloaded to `data/`, which Git ignores, and must not be committed. This
repository holds only codes, short search phrases, and names of procedures in plain words.
