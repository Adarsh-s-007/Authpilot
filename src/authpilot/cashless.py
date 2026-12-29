"""Fill in the form for a cashless stay in hospital, which all health insurers in India share.

The model only says which chart entries belong to the illness (see `agent/form.py`). Code copies
them, counts the days and fills in the fields. What the chart does not say stays empty for a person.

A past illness that is not in the chart is never written as "No": a wrong "No" can cost the patient
the claim. HIV and sexually transmitted diseases are never passed on, because that needs the
patient's written consent (HIV and AIDS Act of 2017, section 8).
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from authpilot.fhir.record import (
    PatientRecord,
    RecordSource,
    codes_of,
    day_of,
    details_of,
    is_active,
    last_day_of,
    name_of,
    reference_of,
)
from authpilot.schemas import ModelCall, PARequest

MOST_LEFT_OUT = 12  # entries that are listed, because a chart can have hundreds

_SENSITIVE_WORDS = re.compile(
    r"\bAIDS\b|(?i:HIV\b|human immunodeficiency|retroviral|\bCD4\b|sexually transmitted|syphilis|"
    r"\bVDRL\b|gonorrh|chlamydia|genital (?:herpes|warts)|"
    r"(?:dolute|ralte|bicte)gravir|efavirenz|nevirapine|(?:ataza|lopi|daru)navir)"
)
_SENSITIVE_CODES = re.compile(r"B2[0-4]|Z21|R75|A5[0-9]|A6[0-4]")

# Which line of the form asks about an illness: by its ICD-10 code or, without one, by its name.
_CHRONIC = {
    "diabetes": (r"E(?:0[89]|1[0-3])", r"(?<!pre)(?<!pre-)diabet"),
    "heart": (
        r"I(?:0[5-9]|11|13|2[0-57]|3\d|4\d|5[0-2])",
        r"heart (?:disease|failure|attack)|coronary|myocardial|angina|atrial fib|cardiomyopathy",
    ),
    "hypertension": (r"I1[0-36]", r"(?<!pulmonary )(?<!portal )(?<!ocular )hypertension"),
    "lipids": (r"E78", r"lipid|cholesterol|triglycerid"),
    "arthritis": (r"M1[5-9]", r"osteoarthritis"),
    "lungs": (r"J4[0-5]", r"asthma|\bcopd\b|obstructive pulm|(?<!acute )bronchitis|emphysema"),
    "cancer": (
        r"C\d\d",
        r"cancer|carcinoma|malignan|lymphoma|leuk(?:a)?emia|melanoma|sarcoma",
    ),
    "addiction": (
        r"F1[0-689]",
        r"alcoholi|(?:alcohol|drug|opioid|substance) (?:abuse|dependence|use disorder)",
    ),
}
_ONLY_SUSPECTED = re.compile(r"suspected|family history|screening|risk of", re.I)
_NOT_AN_ILLNESS = re.compile(r"\((?:finding|situation|person)\)$")
_SURGERY = re.compile(
    r"ectomy|otomy|ostomy|plasty|rrhaphy|\bpexy|lithotripsy|surg|\boperation|repair|bypass|graft|"
    r"transplant|fixation|arthroscop|c(?:a)?esarean|removal|\bPCNL\b|\bSICS\b|phaco|"
    r"(?:hip|knee|shoulder|joint|valve|disc) replacement|"
    r"replacement of (?:\w+ ){0,2}(?:hip|knee|shoulder|joint|valve|disc)",
    re.I,
)
_NO_SURGERY = re.compile(r"non-?surgical|without surgery|conservative", re.I)


class FormField(BaseModel):
    model_config = ConfigDict(extra="forbid", coerce_numbers_to_str=True)

    id: str
    number: str = Field(description="The letter on the insurers' form")
    label: str
    kind: Literal["text", "long", "date", "choice", "money"] = "text"
    options: list[str] = Field(default_factory=list)
    hint: str = Field(default="", description="What to do if it is empty")
    only_if: str = Field(default="", description="It matters only then")
    remember: bool = Field(default=False, description="The same for every patient")
    value: str = ""
    source: str = Field(default="", description="Where the value comes from")


class FormSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    fields: list[FormField]


class FormSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sections: list[FormSection]

    @classmethod
    def load(cls, path: Path) -> "FormSpec":
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


class Picked(BaseModel):
    """What the agent hands over: which entries of the chart belong into which field."""

    request: PARequest
    insurer: str
    admission: date | None = Field(default=None, description="Missing if the request has no date")
    reason: list[str] = Field(default_factory=list, description="FHIR references")
    complaint: list[str] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)
    earlier: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    model: str = "none"
    calls: list[ModelCall] = Field(default_factory=list)


class CashlessForm(BaseModel):
    """Not submitted. A person checks it, completes it and sends it."""

    request: PARequest
    insurer: str
    sections: list[FormSection]
    to_attach: list[str] = Field(description="Papers to send with it")
    left_out: list[str] = Field(
        description="Visits, tests and treatments in the chart that are not on the form, for the "
        "person who checks it. Not part of the form"
    )
    warnings: list[str]
    human_review_required: bool = True

    @property
    def fields(self) -> list[FormField]:
        return [field for section in self.sections for field in section.fields]

    @property
    def open(self) -> list[FormField]:
        return [field for field in self.fields if not field.value and not field.only_if]

    def to_text(self) -> str:
        lines = [
            "# Request for cashless hospitalisation, Part C (Revised)",
            "",
            "**Draft, not submitted.** Check every line, complete the empty ones, and copy them to "
            "the insurer's own form or website. The declarations have to be signed there.",
        ]
        for section in self.sections:
            lines += ["", f"## {section.title}", ""]
            for item in section.fields:
                if item.value or not item.only_if:
                    value = item.value.replace("\n", "\n  ") or "______"
                    lines.append(f"- {item.number}. {item.label}: {value}")
        lines += ["", "## Papers to attach", "", *(f"- [ ] {paper}" for paper in self.to_attach)]
        if self.warnings:
            lines += ["", "## Points to check", "", *(f"- {text}" for text in self.warnings)]
        return "\n".join(lines) + "\n"


@dataclass
class CashlessDesk:
    """The last step, after the model has finished: only here does the form get the real chart, with
    the patient's name, phone and address."""

    records: RecordSource  # with the identifiers
    spec: FormSpec

    def fill(self, picked: Picked) -> CashlessForm:
        record = self.records.get(picked.request.patient_id)
        return fill_form(self.spec, picked, record.as_of(picked.request.date_of_service))


def without_sensitive(record: PatientRecord) -> PatientRecord:
    """The chart without entries that may be passed on only with the patient's written consent."""
    return PatientRecord(record.patient, [r for r in record.resources if not _is_sensitive(r)])


def _is_sensitive(resource: dict) -> bool:
    words = " ".join([name_of(resource), *details_of(resource)])
    coded = any(_SENSITIVE_CODES.match(code) for code in codes_of(resource))
    return coded or bool(_SENSITIVE_WORDS.search(words))


def is_surgery(procedure: str) -> bool:
    return bool(_SURGERY.search(procedure)) and not _NO_SURGERY.search(procedure)


def fill_form(spec: FormSpec, picked: Picked, record: PatientRecord) -> CashlessForm:
    record = without_sensitive(record)
    by_reference = {reference_of(resource): resource for resource in record.resources}

    def chosen(references: Iterable[str]) -> list[dict]:
        found = [by_reference[r] for r in dict.fromkeys(references) if r in by_reference]
        return sorted(found, key=lambda resource: day_of(resource) or date.min)

    findings = chosen(picked.findings)
    values = {
        "insurer": (picked.insurer, "Your request"),
        **_about_patient(record.patient, picked.request.date_of_service),
        **_about_illness(picked, chosen, findings),
        **_past_illnesses(record, set(picked.reason)),
    }
    if picked.admission:
        values["admission"] = (_day(picked.admission), "Your request")
    sections = []
    for section in spec.sections:
        fields = []
        for field in section.fields:
            value, source = values.get(field.id, ("", ""))
            if value:
                field = field.model_copy(update={"value": value, "source": source})
            fields.append(field)
        sections.append(FormSection(title=section.title, fields=fields))
    return CashlessForm(
        request=picked.request,
        insurer=picked.insurer,
        sections=sections,
        to_attach=[
            "The insurance card and a photo ID of the patient",
            "The doctor's note that advises the treatment",
            *(_name_and_day(r) for r in findings),
        ],
        left_out=_left_out(record, {*picked.complaint, *picked.findings, *picked.earlier}),
        warnings=picked.warnings,
    )


def _left_out(record: PatientRecord, used: set[str]) -> list[str]:
    """The newest first. The model can overlook an entry, and here a person can see it."""
    rest = [
        resource
        for resource in record.resources
        if resource["resourceType"] != "Condition" and reference_of(resource) not in used
    ]
    rest.sort(key=lambda resource: day_of(resource) or date.min, reverse=True)
    lines = [_name_and_day(resource) for resource in rest[:MOST_LEFT_OUT]]
    if len(rest) > MOST_LEFT_OUT:
        lines.append(f"{len(rest) - MOST_LEFT_OUT} older entries")
    return lines


def _about_patient(patient: dict, on: date) -> dict[str, tuple[str, str]]:
    found = {}
    if born := patient.get("birthDate"):
        born = date.fromisoformat(born)
        months = (on.year - born.year) * 12 + on.month - born.month - (on.day < born.day)
        found["age"] = f"{months // 12} years {months % 12} months"
        found["born"] = _day(born)
    genders = {"male": "Male", "female": "Female", "other": "Third gender"}
    found["gender"] = genders.get(patient.get("gender", ""), "")
    for name in patient.get("name", [])[:1]:
        found["name"] = name.get("text") or " ".join(
            [*name.get("given", []), name.get("family", "")]
        )
    phones = [t["value"] for t in patient.get("telecom", []) if t.get("system") == "phone"]
    found["phone"] = next(iter(phones), "")
    for address in patient.get("address", [])[:1]:
        parts = [*address.get("line", []), address.get("city"), address.get("state")]
        # Only the state would look like a complete address.
        if len(parts) > 2:
            place = ", ".join(part for part in parts if part)
            found["address"] = f"{place} {address.get('postalCode', '')}".strip()
    return {key: (value, "Patient record") for key, value in found.items()}


def _about_illness(picked: Picked, chosen, findings: Sequence[dict]) -> dict[str, tuple[str, str]]:
    request = picked.request
    reasons, visits, earlier = map(chosen, (picked.reason, picked.complaint, picked.earlier))
    found = {"findings": (_lines(findings), _cite(findings))}
    if is_surgery(request.procedure):
        found["treatment"] = ("Surgical", "Your request")
        found["surgery"] = (request.procedure, "Your request")
    else:
        found["medical"] = (request.procedure, "Your request")
    if reasons:
        names = "; ".join(name_of(r) for r in reasons)
        found["diagnosis"] = (names, _cite(reasons))
        codes = [code for r in reasons for code in codes_of(r)]
        found["icd10"] = (", ".join(dict.fromkeys(codes)), _cite(reasons))
        found["complaint"] = ("\n".join([names, _lines(visits)]).strip(), _cite(reasons + visits))
        if began := day_of(reasons[0]):
            days = (request.date_of_service - began).days
            found["duration"] = (str(days), f"{_cite(reasons[:1])}, counted by AuthPilot")
    elif visits:
        found["complaint"] = (_lines(visits), _cite(visits))
    if visits and (first := day_of(visits[0])):
        found["first_visit"] = (_day(first), _cite(visits[:1]))
    if earlier:
        found["history"] = (_lines(earlier), _cite(earlier))
    return found


def _past_illnesses(record: PatientRecord, reason: set[str]) -> dict[str, tuple[str, str]]:
    lines: dict[str, list[dict]] = {}
    for resource in record.resources:
        if resource["resourceType"] != "Condition" or _ONLY_SUSPECTED.search(name_of(resource)):
            continue
        asked = [key for key in _CHRONIC if _is_a(resource, key)]
        is_other = is_active(resource) and not _NOT_AN_ILLNESS.search(name_of(resource))
        if not asked and is_other and reference_of(resource) not in reason:
            asked = ["other_illness"]
        for key in asked:
            lines.setdefault(key, []).append(resource)
    return {
        key: ("\n".join(_since(r) for r in illnesses), _cite(illnesses))
        for key, illnesses in lines.items()
    }


def _is_a(condition: dict, key: str) -> bool:
    code, words = _CHRONIC[key]
    if icd10 := codes_of(condition):
        return any(re.match(code, each) for each in icd10)
    return bool(re.search(words, name_of(condition), re.I))


def _since(condition: dict) -> str:
    began = day_of(condition)
    since = f"since {began:%m/%Y}" if began else "month and year not in the chart"
    return f"Yes, {since}: {name_of(condition)}" + (
        "" if is_active(condition) else " (in the past)"
    )


def _lines(resources: Iterable[dict]) -> str:
    """Each entry as the chart words it."""
    lines = []
    for resource in resources:
        when = " to ".join(_day(d) for d in (day_of(resource), last_day_of(resource)) if d)
        details = " ".join(details_of(resource))
        what = f"{when} {name_of(resource)}".strip()
        lines.append(f"{what}: {details}" if details else what)
    return "\n".join(lines)


def _cite(resources: Iterable[dict]) -> str:
    """Where it is in the chart, for the person who checks it."""
    return "Chart: " + "; ".join(_name_and_day(resource) for resource in resources)


def _name_and_day(resource: dict) -> str:
    began = day_of(resource)
    return f"{name_of(resource)}, {_day(began)}" if began else name_of(resource)


def _day(day: date | None) -> str:
    return f"{day:%d/%m/%Y}" if day else ""
