"""Read a patient's chart from FHIR R4, either a HAPI server or bundle files on disk."""

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Protocol

import httpx

from authpilot.schemas import Diagnosis

CLINICAL_TYPES = ("Condition", "Procedure", "MedicationRequest", "Observation")
_KIND_NAMES = {
    "Condition": "Condition",
    "Procedure": "Procedure or visit",
    "MedicationRequest": "Medication",
    "Observation": "Observation",
}
# Words in the names of many entries, which do not tell one entry from another.
_COMMON_WORDS = {"clinical", "completed", "course", "daily", "evaluation", "office", "person"}
INACTIVE = ("inactive", "remission", "resolved")


class PatientNotFoundError(LookupError):
    pass


@dataclass(frozen=True)
class ChartEntry:
    reference: str
    text: str
    name: str = ""  # of the test, treatment or condition
    days_ago: int | None = None  # from its first day to the date of service
    days_long: int | None = None  # only for something that lasted, such as a course of therapy
    is_course: bool = False  # a treatment with a first and a last day
    value: float | None = None  # of a measurement
    age: int | None = None  # of the patient

    def is_named_in(self, words: str) -> bool:
        """Whether a note such as "never went to physical therapy" is about this entry."""
        kind = "medication medicine" if self.reference.startswith("MedicationRequest/") else ""
        named = set(re.findall(r"[a-z]{4,}", f"{self.name} {kind}".lower())) - _COMMON_WORDS
        return bool(named & set(re.findall(r"[a-z]{4,}", words.lower())))

    @property
    def is_condition(self) -> bool:
        return self.reference.startswith("Condition/")

    @property
    def is_treatment(self) -> bool:
        return self.is_course or self.reference.startswith("MedicationRequest/")

    @property
    def is_event(self) -> bool:
        """A visit, test or treatment that took place."""
        return self.reference.startswith(("Procedure/", "Observation/"))


@dataclass
class PatientRecord:
    patient: dict
    resources: list[dict] = field(default_factory=list)

    @property
    def references(self) -> set[str]:
        return {reference_of(r) for r in [self.patient, *self.resources]}

    def age(self, on: date) -> int:
        born = date.fromisoformat(self.patient["birthDate"])
        return on.year - born.year - ((on.month, on.day) < (born.month, born.day))

    @property
    def conditions(self) -> list[str]:
        """Each active condition, newest first, whether or not it has a code."""
        ordered = sorted(self.resources, key=lambda r: _when(r) or "", reverse=True)
        return [
            _concept(resource.get("code"))
            for resource in ordered
            if resource["resourceType"] == "Condition" and _status(resource) not in INACTIVE
        ]

    @property
    def diagnoses(self) -> list[Diagnosis]:
        """Each active condition that has an ICD-10 code, newest first."""
        found = []
        for resource in sorted(self.resources, key=lambda r: _when(r) or "", reverse=True):
            if resource["resourceType"] != "Condition" or _status(resource) in INACTIVE:
                continue
            code = resource.get("code", {})
            for coding in code.get("coding", []):
                if "icd-10" in coding.get("system", ""):
                    name = code.get("text") or coding.get("display") or coding["code"]
                    found.append(Diagnosis(code=coding["code"], name=name))
        return found

    def as_of(self, day: date) -> "PatientRecord":
        """Leave out entries dated after the date of service, which could not support it."""
        cutoff = day.isoformat()
        kept = [r for r in self.resources if (_when(r) or cutoff)[:10] <= cutoff]
        return PatientRecord(self.patient, kept)

    def describe_patient(self, on: date) -> str:
        addresses = self.patient.get("address", [])
        state = next((a["state"] for a in addresses if "state" in a), "unknown")
        return f"age {self.age(on)}, {self.patient.get('gender', 'unknown')}, state {state}"

    def to_prompt(self, on: date) -> str:
        """One line per resource, each starting with the reference the model must cite."""
        lines = [f"[{reference_of(self.patient)}] {self.describe_patient(on)}"]
        lines += [f"[{reference_of(resource)}] {_describe(resource)}" for resource in self._ordered]
        return "\n".join(lines)

    def entries(self, on: date) -> list[ChartEntry]:
        """The chart as a timeline with every length of time worked out.

        Models are poor at date arithmetic and at seeing which of two entries came first.
        """
        patient = f"Patient: {self.describe_patient(on)}"
        found = [ChartEntry(reference_of(self.patient), patient, age=self.age(on))]
        for resource in sorted(self.resources, key=lambda r: _when(r) or ""):
            started, ended = _span(resource)
            taken_until = ended
            if (
                resource["resourceType"] == "MedicationRequest"
                and resource.get("status") == "active"
            ):
                taken_until = on  # still being taken
            kind = _KIND_NAMES[resource["resourceType"]]
            found.append(
                ChartEntry(
                    reference=reference_of(resource),
                    text=f"{_describe_span(resource, on)}. {kind}: {_describe(resource, False)}",
                    name=resource.get("code", {}).get("text", ""),
                    days_ago=(on - started).days if started else None,
                    days_long=(taken_until - started).days if started and taken_until else None,
                    is_course=resource["resourceType"] == "Procedure" and ended is not None,
                    value=resource.get("valueQuantity", {}).get("value"),
                )
            )
        return found

    @property
    def _ordered(self) -> list[dict]:
        return sorted(
            self.resources, key=lambda r: (CLINICAL_TYPES.index(r["resourceType"]), _when(r) or "")
        )


class RecordSource(Protocol):
    def get(self, patient_id: str) -> PatientRecord: ...


class BundleRecordSource:
    """Reads FHIR bundles from a folder, one patient per file. Needs no server."""

    def __init__(self, folder: Path):
        self._folder = folder
        self._paths: dict[str, Path] | None = None

    def get(self, patient_id: str) -> PatientRecord:
        if self._paths is None:
            self._paths = {
                key: path
                for path in sorted(self._folder.glob("**/*.json"))
                for resource in _bundle_resources(path)
                if resource["resourceType"] == "Patient"
                for key in _patient_keys(resource)
            }
        path = self._paths.get(patient_id.lstrip("#"))
        if path is None:
            raise PatientNotFoundError(patient_id)
        resources = _bundle_resources(path)
        patient = next(r for r in resources if r["resourceType"] == "Patient")
        return PatientRecord(patient, [r for r in resources if r["resourceType"] in CLINICAL_TYPES])


class HapiRecordSource:
    """Reads from a FHIR R4 REST server."""

    def __init__(self, base_url: str, client: httpx.Client | None = None):
        self._base = base_url.rstrip("/")
        self._client = client or httpx.Client(timeout=30)

    def get(self, patient_id: str) -> PatientRecord:
        key = patient_id.lstrip("#")
        found = list(self._search("Patient", {"identifier": key})) or list(
            self._search("Patient", {"_id": key})
        )
        # Two organizations can use the same number. Taking the first could be the wrong person.
        if len(found) != 1:
            raise PatientNotFoundError(patient_id)
        [patient] = found
        resources = [
            resource
            for resource_type in CLINICAL_TYPES
            for resource in self._search(resource_type, {"patient": patient["id"], "_count": "200"})
        ]
        return PatientRecord(patient, resources)

    def _search(self, resource_type: str, params: dict[str, str]) -> Iterator[dict]:
        url: str | None = f"{self._base}/{resource_type}"
        query: dict[str, str] | None = params
        while url:
            response = self._client.get(
                url, params=query, headers={"Accept": "application/fhir+json"}
            )
            response.raise_for_status()
            bundle = response.json()
            for entry in bundle.get("entry", []):
                # Servers may add OperationOutcome entries to a search result.
                if entry["resource"]["resourceType"] == resource_type:
                    yield entry["resource"]
            # A `next` link already carries the query, so do not send the parameters again.
            links = bundle.get("link", [])
            url = next((link["url"] for link in links if link["relation"] == "next"), None)
            query = None


def load_bundles(folder: Path, base_url: str, client: httpx.Client | None = None) -> int:
    """Send every bundle in a folder to a FHIR server and return how many were loaded."""
    client = client or httpx.Client(timeout=600)  # some histories are 9 MB
    # Synthea patients refer to hospitals and practitioners, so those bundles must go first.
    paths = sorted(
        folder.glob("**/*.json"),
        key=lambda p: (not p.name.startswith(("hospital", "practitioner")), str(p)),
    )
    loaded = 0
    for path in paths:
        content = path.read_bytes()
        if json.loads(content).get("resourceType") != "Bundle":  # Synthea also writes run logs
            continue
        response = client.post(
            base_url.rstrip("/"),
            content=content,
            headers={"Content-Type": "application/fhir+json"},
        )
        response.raise_for_status()
        loaded += 1
    return loaded


def _bundle_resources(path: Path) -> list[dict]:
    bundle = json.loads(path.read_text(encoding="utf-8"))
    return [entry["resource"] for entry in bundle.get("entry", [])]


def _patient_keys(patient: dict) -> set[str]:
    identifiers = {i["value"] for i in patient.get("identifier", []) if "value" in i}
    return {patient["id"], *identifiers}


def reference_of(resource: dict) -> str:
    return f"{resource['resourceType']}/{resource['id']}"


def name_of(resource: dict) -> str:
    """What the entry is, without its code."""
    concept = resource.get("code") or resource.get("medicationCodeableConcept") or {}
    names = [coding["display"] for coding in concept.get("coding", []) if "display" in coding]
    return concept.get("text") or next(iter(names), "unspecified")


def codes_of(condition: dict) -> list[str]:
    """The ICD-10 codes of a condition."""
    codings = condition.get("code", {}).get("coding", [])
    return [c["code"] for c in codings if "icd-10" in c.get("system", "") and "code" in c]


def day_of(resource: dict) -> date | None:
    """The day on which it took place or began."""
    return _span(resource)[0]


def last_day_of(resource: dict) -> date | None:
    """Only if it went on for a while, such as physiotherapy."""
    return _span(resource)[1]


def details_of(resource: dict) -> list[str]:
    """The result of a test, and the notes."""
    parts = _values(resource)
    for component in resource.get("component", []):
        parts.append(f"{name_of(component)}: {', '.join(_values(component))}")
    return [*parts, *(note["text"] for note in resource.get("note", []))]


def is_active(condition: dict) -> bool:
    return _status(condition) not in INACTIVE


def _when(resource: dict) -> str | None:
    period = resource.get("performedPeriod") or resource.get("effectivePeriod") or {}
    return (
        resource.get("onsetDateTime")
        or resource.get("performedDateTime")
        or resource.get("effectiveDateTime")
        or resource.get("authoredOn")
        or period.get("start")
    )


def _concept(concept: dict | None) -> str:
    if not concept:
        return "unspecified"
    codes = [f"{c['code']}" for c in concept.get("coding", []) if "code" in c]
    text = concept.get("text") or next(
        (c["display"] for c in concept.get("coding", []) if "display" in c), "unspecified"
    )
    return f"{text} ({', '.join(codes)})" if codes else text


def _status(condition: dict) -> str | None:
    return condition.get("clinicalStatus", {}).get("coding", [{}])[0].get("code")


def _describe(resource: dict, dated: bool = True) -> str:
    kind = resource["resourceType"]
    if kind == "MedicationRequest":
        text = _concept(resource.get("medicationCodeableConcept"))
    else:
        text = _concept(resource.get("code"))
    parts = [text]
    if kind == "Observation":
        parts += _values(resource)
        parts += [
            f"{_concept(component.get('code'))}: {', '.join(_values(component))}"
            for component in resource.get("component", [])
        ]
    period = resource.get("performedPeriod") or resource.get("effectivePeriod")
    if dated and period:
        parts.append(f"{period['start'][:10]} to {period.get('end', 'ongoing')[:10]}")
    elif dated and (when := _when(resource)):
        parts.append(when[:10])
    if kind == "Condition":
        parts.append(_status(resource) or "status unknown")
    elif status := resource.get("status"):
        parts.append(status)
    parts += [note["text"] for note in resource.get("note", [])]
    return "; ".join(parts)


def _span(resource: dict) -> tuple[date | None, date | None]:
    """First and last day. A single event has no last day."""
    period = resource.get("performedPeriod") or resource.get("effectivePeriod") or {}
    when = _when(resource)
    end = period.get("end")
    return (
        date.fromisoformat(when[:10]) if when else None,
        date.fromisoformat(end[:10]) if end else None,
    )


def _describe_span(resource: dict, on: date) -> str:
    started, ended = _span(resource)
    if not started:
        return "Undated"
    if ended:
        return (
            f"{started} to {ended}, lasted {_length(started, ended)}, ended "
            f"{_length(ended, on)} before the service date"
        )
    return f"{started}, {_length(started, on)} before the service date"


def _length(start: date, end: date) -> str:
    days = (end - start).days
    if days < 14:
        return f"{days} day{'' if days == 1 else 's'}"
    if days < 120:
        weeks, rest = divmod(days, 7)
        extra = f" and {rest} day{'' if rest == 1 else 's'}" if rest else ""
        return f"{days} days ({weeks} weeks{extra})"
    months = (end.year - start.year) * 12 + end.month - start.month - (end.day < start.day)
    years, rest = divmod(months, 12)
    if not years:
        return f"{months} months"
    extra = f" and {rest} month{'' if rest == 1 else 's'}" if rest else ""
    return f"{years} year{'' if years == 1 else 's'}{extra}"


def _values(source: dict) -> list[str]:
    if quantity := source.get("valueQuantity"):
        return [f"{quantity['value']} {quantity.get('unit', '')}".strip()]
    if "valueString" in source:
        return [source["valueString"]]
    if "valueBoolean" in source:
        return ["yes" if source["valueBoolean"] else "no"]
    if concept := source.get("valueCodeableConcept"):
        return [_concept(concept)]
    return []
