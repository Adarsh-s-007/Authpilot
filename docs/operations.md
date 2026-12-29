# Watching AuthPilot

Three places show what the system does: a dashboard for the big picture, a trace for one request, and
the audit log for who asked what. The samples below are from the synthetic patients.

Start all of it with

```powershell
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml up -d
```

and add `--profile gpu` before `up` for the readings of an NVIDIA card.

## The dashboard

Grafana, at `http://127.0.0.1:3000`. No login, and nothing can be changed there.

![The Grafana dashboard](images/dashboard.png)

| Row | Answers the question |
|---|---|
| Top | Is it fast enough, does it fail, what does an answer cost, and how old is the index? |
| Speed | How long do lookups and full checks take, against their targets of 2 and 15 seconds? |
| Requests | What came of them, and how many are waiting? |
| Models | Which model answers, which task is slow, and how many tokens a second does it write? |
| Graphics card | Is it busy, full, or slowed down by heat? |
| Answers and alerts | How often is authorization required, and is an alert firing? |

In this sample one person asks at a time, for ten minutes, on the laptop. Full checks take longer than
their target, so an alert fires. [The report](report.md#4-speed) says why they are slow. Lookups stay
within their target until 09:43. Then tests ran on the same laptop, and both lines went up.

## A trace

Phoenix, at `http://127.0.0.1:6006`. Every request leaves one trace with the steps of the agent, the
tools it called, and each call of the model.

![The trace of one full check](images/trace.png)

This one is the lumbar MRI for patient 1042. It took 20.5 seconds. It was recorded before the last
change to the steps: today `read_list` reads the payer's list first, and `search_policies` comes after
`check_requirement`.

| Step | Time | What happened |
|---|---:|---|
| `read_request` | 1.5 s | The model copies the procedure and the date out of the sentence. Identifiers were removed before |
| `read_chart` | 0.1 s | The `fhir` tool returns the chart |
| `search_policies` | 1.4 s | Seven passages, each with the policy, version and page |
| `check_requirement` | 0 s | Code reads the payer's list. No model |
| `find_criteria` | 9.9 s | Four model calls: pick the section, label its statements, look for exclusions and for contradictions |
| `check_criterion`, three times | 7.5 s | One model call for each criterion. They start together, and the model answers them one after the other |
| `draft_request` | 0 s | Code writes the draft. No model |

Eight model calls read 6,996 tokens and wrote 572. At the estimated prices that is $0.0003.

The full trace is in [samples/trace-full-check.json](samples/trace-full-check.json). Prompts and answers
are not in it, because they hold facts from charts. `AUTHPILOT_TRACE_CONTENT=true` adds them, for
synthetic patients only.

## The audit log

```powershell
authpilot audit
```

```
#1 2026-12-26 04:04 anonymous (none) requests: answered, 28.432 s
   uhc 72148 on 2026-12-26, patient 1042: required [met, met, met]
   cites uhc/pa-requirements 2026-12-01
   cites uhc/spine-imaging V7.0.2026
```

Every row has the person, the patient number, the code, the answer, the version of each policy that it
cites, and the ID of the trace. Rows cannot be changed or deleted. If a row cannot be written, the
answer is not given.

## Alerts

They show in the dashboard. To send them to a person, add Prometheus Alertmanager and an address.

| Alert | Fires when |
|---|---|
| `LookupsAreSlow` | p95 of lookups is above 2 seconds for a while |
| `FullChecksAreSlow` | p95 of full checks is above 15 seconds. **On a laptop it always is** |
| `RequestsFail` | More than 5% of the requests fail |
| `AnswersCannotBeLogged` | An answer was held back because the audit log could not be written |
| `IndexRunFailed` | The last update of the policies failed, so answers cite old ones |
| `StoreIsDown`, `ApiIsDown` | A part is not reachable for a minute |

Worse answers after a change to the code show up in the
[evaluation gate](decisions.md#phase-6-the-evaluation-gate), not here.
