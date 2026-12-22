# AuthPilot

AuthPilot helps clinic staff with prior authorization. It answers whether a payer requires
authorization for a procedure, checks the patient's chart against the payer's criteria, and cites
the policy version and chart entry behind every verdict. A person reviews and submits every request.

All patient data is synthetic.

## Status

Phase 1 of 7 (foundations) is built, and both baselines are recorded.

| Part | State |
| --- | --- |
| Corpus: 21 policy versions from UnitedHealthcare and CMS, pinned by hash | Done |
| Baseline RAG: fixed-size chunks, dense search, one model call, citation checks | Done |
| Retrieval baseline | Recorded, see below |
| Answer baseline (accuracy, critical errors, criterion F1) | Recorded with a small local model, see below |
| 50 golden cases | Drafted. **No person has reviewed the labels** |
| FHIR: bundle files and any R4 server | Done. The 29 golden patients load into HAPI and read back identically |
| Docker Compose stack: API, Qdrant, HAPI FHIR | Running. A full check works through all three |

### Retrieval baseline

46 of the 50 cases have a source to find. Brackets show 95% confidence intervals.

| Retriever | Recall@5 | MRR | nDCG@10 | Top 5 from a policy version not in force |
| --- | --- | --- | --- | --- |
| Dense | 0.37 [0.24, 0.50] | 0.27 | 0.29 | 40% |
| Dense, filtered by payer and date | 0.46 [0.33, 0.58] | 0.45 | 0.42 | 0% |
| *MVP target* | *0.90* | | | |

### Answer baseline

Filtered dense search with Qwen3-4B (4-bit) on an RTX 3050 laptop GPU, all 50 cases. Two runs gave
identical answers.

| Metric | Baseline | MVP target |
| --- | --- | --- |
| Requirement accuracy | 0.58 [0.44, 0.71] | 0.95 |
| Critical errors (said "not required" when it is, or may be) | 0 of 30, so up to 11% is possible | 1% |
| Correctly said "not found" | 12 of 15 | |
| Criterion F1 (approximate) | 0.23 | 0.85 |
| Full check, 95th percentile | 16 s | 15 s |

Read these with care:

- Always answering "required" would score 0.56, so this baseline barely beats a constant answer.
- In 2 of the 15 "not found" cases it said "not required" instead. The critical-error metric does
  not count those.
- The labels have not been reviewed by a person.

[docs/decisions.md](docs/decisions.md) explains where the errors come from. Reports are in
`evals/baselines/`.

## Set up

Needs Python 3.11 or later. Docker is optional. Run these in PowerShell from the project folder:

```powershell
py -3.11 -m venv $HOME\.venvs\authpilot
& $HOME\.venvs\authpilot\Scripts\Activate.ps1
pip install -e ".[dev]"

authpilot fetch            # download the policies
authpilot index            # parse, chunk and embed them (about a minute)
authpilot patients build   # write the golden-set patients
```

The virtual environment sits outside the project so that OneDrive does not sync it.

## Use

```powershell
# See what retrieval finds. No model needed.
authpilot check 72148 "Lumbar spine MRI" --patient 1042 --search-only

# Full check, API and tests
authpilot check 72148 "Lumbar spine MRI" --patient 1042
authpilot serve            # http://127.0.0.1:8000/docs
pytest
```

A full check needs a model. Copy `.env.example` to `.env` and point it at any OpenAI-compatible
endpoint that supports JSON-schema output: vLLM, Ollama, llama.cpp, or a LiteLLM proxy.

### Run a local model

The answer baseline uses Qwen3-4B (4-bit) on llama.cpp. It needs about 3.6 GB of GPU memory. Download
[`Qwen3-4B-Q4_K_M.gguf`](https://huggingface.co/Qwen/Qwen3-4B-GGUF) and a
[llama.cpp build](https://github.com/ggml-org/llama.cpp/releases) (b13597, Windows x64 Vulkan was
used here) to `$HOME\.authpilot\llm`, then start the server and leave it running:

```powershell
& $HOME\.authpilot\llm\llama-b13597\llama-server.exe -m $HOME\.authpilot\llm\Qwen3-4B-Q4_K_M.gguf --alias qwen3-4b --port 8081 --device Vulkan1 -ngl 99 -c 8192 -np 1 --cache-ram 0 --no-cache-prompt --reasoning off
```

`--device` picks the GPU: `llama-server --list-devices` shows the names. Keep `--no-cache-prompt` for
evals. With the cache on, the same prompt gave different answers depending on what ran before it.

The embedded Qdrant allows one process at a time, so stop `authpilot serve` before running other
commands, or set `AUTHPILOT_QDRANT_URL` to a Qdrant server.

### Evaluate

```powershell
authpilot eval                    # retrieval only
authpilot eval --no-filter        # without the payer and date filter
authpilot eval --layer answer     # full answers, one model call per case
```

Reports go to `evals/results/`, which Git ignores because answers quote policy text. To keep one as a
baseline, `authpilot accept evals/results/<name>.json` copies it to `evals/baselines/` without the
quotes.

### Background patients

`authpilot patients synthea` generates extra patients with Synthea. It needs Java 17 or later and
downloads a 200 MB tool the first time.

### Run with Docker

On Windows, Docker Desktop needs WSL 2 (`wsl --install --no-distribution` as administrator). On a
16 GB laptop, limit its memory in `$HOME\.wslconfig`. 4 GB is enough for this stack.

```powershell
docker compose up -d --build
docker compose exec api authpilot fetch
docker compose exec api authpilot index
docker compose exec api authpilot patients build
docker compose exec api authpilot patients load
```

The API is on port 8000, Qdrant on 6333 and FHIR on 8090 (`AUTHPILOT_FHIR_PORT` changes it), all
reachable only from this computer. HAPI keeps patients in memory, so repeat the last command whenever
its container restarts. To use a model server running on this computer, set
`AUTHPILOT_DOCKER_LLM_BASE_URL` as shown in `.env.example`.

## How it fits together

```
configs/corpus.yaml     every policy version, with the dates it was in force
src/authpilot/
  ingest/               fetch, verify, parse, chunk, index
  retrieval/            embeddings and the versioned Qdrant index
  fhir/                 chart reader, golden patients, Synthea
  rag/                  prompt, model client, baseline pipeline and citation checks
  evals/                golden-set loader, metrics, runner
  schemas.py            types shared by everything above
evals/golden/           cases and the patients they use
```

Three rules hold in code, not only in the prompt (`rag/baseline.py`):

1. Search covers only the request's payer and the policy versions in force on the date of service.
2. A requirement answer without a real citation becomes "not found, check with the payer".
3. A verdict that cites no real chart entry becomes "missing evidence".

Read [docs/decisions.md](docs/decisions.md) before starting Phase 2.

## Data and licensing

Payer policies are copyrighted and contain AMA CPT descriptions. They are downloaded to `data/`,
which Git ignores, and must not be committed. The repository holds only codes, short search phrases
and procedure names in plain words.
