"""Score the form for a cashless stay: the entries that the model picks, and the fields."""

import re
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from authpilot.agent.form import pick_entries
from authpilot.cashless import CashlessDesk, CashlessForm, Picked, without_sensitive
from authpilot.evals import metrics
from authpilot.fhir.record import RecordSource
from authpilot.rag.llm import ChatModel
from authpilot.schemas import LineOfBusiness, PARequest

LISTS = ("reason", "complaint", "findings", "earlier")
ADMISSION = date(2026, 12, 22)


class CashlessCase(BaseModel):
    model_config = ConfigDict(extra="forbid", coerce_numbers_to_str=True)

    patient: str
    procedure: str
    unseen: bool = Field(default=False, description="Written after the prompt was final")
    reason: list[str] = Field(default_factory=list)
    complaint: list[str] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)
    earlier: list[str] = Field(default_factory=list)
    either: list[str] = Field(default_factory=list, description="Neither right nor wrong")
    fields: dict[str, str] = Field(default_factory=dict)
    never: list[str] = Field(default_factory=list, description="Words that must not be there")

    @property
    def request(self) -> PARequest:
        return PARequest(
            payer="star-health",
            lob=LineOfBusiness.PRIVATE,
            procedure=self.procedure,
            date_of_service=ADMISSION,
            patient_id=self.patient,
        )


def load_cashless_cases(path: Path) -> list[CashlessCase]:
    cases = yaml.safe_load(path.read_text(encoding="utf-8"))["cases"]
    return [CashlessCase.model_validate(case) for case in cases]


def run_cashless(
    cases: list[CashlessCase],
    model: ChatModel,
    records: RecordSource,
    desk: CashlessDesk,
    log: Callable[[str], None],
) -> dict:
    """`records` have no identifiers, as for the agent. Only the desk sees the real charts."""
    rows = []
    for case in cases:
        started = time.perf_counter()
        record = without_sensitive(records.get(case.patient).as_of(ADMISSION))
        picked, _, usage = pick_entries(model, case.procedure, record.entries(ADMISSION))
        seconds = time.perf_counter() - started
        picked = Picked(request=case.request, insurer="Star Health", admission=ADMISSION, **picked)
        row = score(case, picked, desk.fill(picked))
        row |= {"latency_s": round(seconds, 2), "input_tokens": usage.input_tokens}
        log(f"{'ok    ' if row['is_right'] else 'WRONG '} {case.patient} {case.procedure}")
        rows.append(row)
    unseen = [row for row, case in zip(rows, cases, strict=True) if case.unseen]
    only_unseen = {f"unseen_{name}": value for name, value in _summary(unseen).items()}
    return {"summary": _summary(rows) | only_unseen, "cases": rows}


def score(case: CashlessCase, picked: Picked, form: CashlessForm) -> dict:
    right = missed = extra = 0
    wrong_entries = {}
    for name in LISTS:
        want, got = set(getattr(case, name)), set(getattr(picked, name)) - set(case.either)
        right += len(want & got)
        missed += len(want - got)
        extra += len(got - want)
        if want != got:
            wrong_entries[name] = {"missed": sorted(want - got), "extra": sorted(got - want)}
    values = {field.id: field.value for field in form.fields}
    wrong_fields = {
        name: values[name] for name, value in case.fields.items() if values[name] != value
    }
    text = form.to_text()
    leaked = [word for word in case.never if re.search(re.escape(word), _values_only(text))]
    return {
        "patient": case.patient,
        "right": right,
        "missed": missed,
        "extra": extra,
        "wrong_entries": wrong_entries,
        "fields": len(case.fields),
        "wrong_fields": wrong_fields,
        "leaked": leaked,
        "filled": sum(bool(value) for value in values.values()),
        "is_right": not (missed or extra or wrong_fields or leaked),
    }


def _values_only(text: str) -> str:
    """Without the labels, because one of them names HIV."""
    return re.sub(r"(?m)^- [\w.]+ [^:\n]*: ", "", text)


def _summary(rows: list[dict]) -> dict:
    def total(name: str) -> int:
        return sum(row[name] for row in rows)

    right, wrong_fields = total("right"), sum(len(row["wrong_fields"]) for row in rows)
    return {
        "forms_all_right": metrics.share(sum(row["is_right"] for row in rows), len(rows)),
        "entries_found": metrics.share(right, right + total("missed")),
        "entries_that_belong": metrics.share(right, right + total("extra")),
        "fields_right": metrics.share(total("fields") - wrong_fields, total("fields")),
        "forms_with_leaks": metrics.share(sum(bool(row["leaked"]) for row in rows), len(rows)),
        "mean_fields_filled": {"value": round(total("filled") / len(rows), 1), "n": len(rows)},
        "latency_p95_s": {
            "value": metrics.percentile([row["latency_s"] for row in rows], 0.95),
            "n": len(rows),
        },
    }
