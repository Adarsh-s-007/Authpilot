# AuthPilot

AuthPilot helps clinic staff with prior authorization, the approval that a health insurer (the payer)
wants before some procedures. It does three things:

1. It says whether the payer requires authorization for a procedure.
2. It checks the patient's chart against the payer's criteria, one by one.
3. It drafts the request and lists the documents that are missing.

Every answer names the policy, its version and page, and the chart entry that it rests on. **A person
reviews and submits every request.** AuthPilot never approves, denies or sends anything.

It knows 20 policy documents in 25 versions. For UnitedHealthcare commercial plans and Medicare it does
all three steps, and for Cigna commercial plans it answers the first. This is a student project with
synthetic patients, not for use with real ones.

![The staff page with the answer for a lumbar MRI](docs/images/staff-page.png)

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

Measured with a free 4-billion-parameter model on a laptop, on 114 test cases that were not used for
tuning. Simple RAG uses the same model.

| | Simple RAG | AuthPilot |
|---|---:|---:|
| The right source is in the first five results | 51% | **95%** |
| "Is authorization required?" is answered correctly | 60% | **96%** |
| The payer's criteria that were found | 52% | **89%** |
| Right verdict on the criteria that were found | 73% | **93%** |
| Statements that rest on what they cite | | **98%** |
| Said "not required" when it is, or may be | 0 of 74 | **0 of 76** |

From separate tests:

- **A lookup in the payer's list without a patient takes 0.2 seconds**, and 95 of 100 take about one
  second or less.
- **A new policy version can be searched after 3.5 minutes**, because only the text that changed is
  processed again.
- **The small model does the work at about half the estimated price** of a larger one, with the same score.

[The benchmark report](docs/report.md) has all numbers and targets, and how they were measured.

## How it works

```mermaid
flowchart LR
    request([Request]) --> agent[Agent<br/>nine fixed steps]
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
- **Code also checks the model's explanations.** If a number of days or weeks in one does not fit the
  chart, the explanation is left out and the draft says why.
- **The patient's name, address and ID numbers are removed** before a model sees the chart. Other people's
  names are found by a small model that was trained for this project, see below.
- **Every change is tested.** A pull request that makes the answers worse is
  [blocked](https://github.com/Adarsh-s-007/Authpilot/pull/1).

[Architecture](docs/architecture.md) shows the parts. [Decisions and findings](docs/decisions.md) says
why each one is the way it is.

## The trained name finder

A chart also names relatives, nurses and doctors. To hide them, a small language model was fine-tuned on
made-up notes with about 26,000 names from many countries. Training it takes half a minute on a laptop, and it
runs without a graphics card.

| Names hidden in 1,128 unseen notes | Rules and name lists | With the trained model |
|---|---:|---:|
| All names | 30% | **95%** |
| Names that are rare in the US | 4% | **96%** |

[The notebook](notebooks/name-finder.ipynb) shows the data, the training curves, the choice between two models,
the test and the mistakes.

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
llama-server -m Qwen3.5-4B-Q4_K_M.gguf --alias qwen3.5-4b --port 8081 -ngl 99 -c 32768 -np 4 --no-cache-prompt --cache-ram 0 --reasoning off
```

Copy `.env.example` to `.env` and set these lines:

```
AUTHPILOT_LLM_BASE_URL=http://127.0.0.1:8081/v1
AUTHPILOT_LLM_MODEL=qwen3.5-4b
AUTHPILOT_LLM_TEMPERATURE=0
```

**4. Ask.**

```powershell
authpilot serve            # the staff page: http://127.0.0.1:8000
authpilot request "Lumbar spine MRI (CPT 72148) for patient #1042, payer: UnitedHealthcare commercial"
```

The page takes a sentence or a form. A full check usually takes about 20 seconds on a laptop. You
see each criterion with its sources, mark what you have checked or what does not apply, and copy or save
the draft. The API behind the page is described at http://127.0.0.1:8000/docs.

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

The staff page and the API are on port 8000. The page asks for the key, and the API wants it as a
bearer token. The FHIR server keeps patients in memory, so run `patients load` again after it restarts.
`authpilot audit` shows who asked what.

Dashboards and traces are in a second file:

```powershell
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml up -d
```

![The top half of the Grafana dashboard](docs/images/dashboard-top.png)

Grafana is on port 3000 and the traces are on port 6006. [What they show](docs/operations.md) has
samples of both. All ports are open to this computer only.

For Kubernetes there is a Helm chart in `deploy/helm/authpilot`. It was tested on a small cluster with
stand-ins for the model servers.

## Measure it

```powershell
pytest                                          # the tests, no model needed
authpilot eval                                  # the search, on the development cases
authpilot eval --layer answer                   # full answers
authpilot eval --layer answer --split cigna     # Cigna's list
authpilot ablate --split heldout                # what each stage of the search adds
authpilot ablate --layer answer --split heldout # simple RAG against the agent
authpilot bench                                 # small against large model
```

Tune on the development cases only. A held-out case that led to a change is no longer held out.

To train the name finder again, on a graphics card or without one:

```powershell
pip install -e ".[train]"
python training/train.py jhu-clsp/ettin-encoder-17m --seed 1 --save
python training/export.py ettin-encoder-17m-s1
python training/evaluate.py
```

## License and data

AuthPilot is free to use, change and share under the [MIT license](LICENSE).

The license covers this repository, not the policies that AuthPilot downloads. Those are copyrighted and
contain procedure descriptions that belong to the American Medical Association. They are downloaded to
`data/`, which Git ignores, and must not be committed. This repository holds only codes, short search
phrases, and names of procedures in plain words. The lists of people's names in
`src/authpilot/guardrails/names` come from the 1990 US census and are in the public domain. The name finder is
based on [Ettin 17M](https://huggingface.co/jhu-clsp/ettin-encoder-17m) (MIT license), and the names from other
countries come from [Faker](https://github.com/joke2k/faker) (MIT license). The fonts in
`src/authpilot/web/fonts` are under the SIL Open Font License, and their licenses are next to them. The
background is made from [Neurones connecting](https://wellcomecollection.org/works/af25gh35) by Stephen
Magrath (Wellcome Collection, CC0).
