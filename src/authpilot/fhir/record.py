"""Read a patient's chart from FHIR R4, either a HAPI server or bundle files on disk."""

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Protocol

import httpx

CLINICAL_TYPES = ("Condition", "Procedure", "MedicationRequest", "Observation")
INACTIVE = ("inactive", "remission", "resolved")


class PatientNotFoundError(LookupError):
    pass


@dataclass
class PatientRecord:
    patient: dict
    resources: list[dict] = field(default_factory=list)

    @property
    def references(self) -> set[str]:
        return {_reference(r) for r in [self.patient, *self.resources]}

    @property
    def diagnoses(self) -> list[tuple[str, str]]:
        """Name and ICD-10 code of each active condition, newest first."""
        found = []
        for resource in sorted(self.resources, key=lambda r: _when(r) or "", reverse=True):
            if resource["resourceType"] != "Condition" or _status(resource) in INACTIVE:
                continue
            code = resource.get("code", {})
            for coding in code.get("coding", []):
                if "icd-10" in coding.get("system", ""):
                    name = code.get("text") or coding.get("display") or coding["code"]
                    found.append((name, coding["code"]))
        return found

    def as_of(self, day: date) -> "PatientRecord":
        """Leave out entries dated after the date of service, which could not support it."""
        cutoff = day.isoformat()
        kept = [r for r in self.resources if (_when(r) or cutoff)[:10] <= cutoff]
        return PatientRecord(self.patient, kept)

    def to_prompt(self, on: date) -> str:
        """One line per resource, each starting with the reference the model must cite."""
        lines = [f"[{_reference(self.patient)}] {_describe_patient(self.patient, on)}"]
        ordered = sorted(
            self.resources, key=lambda r: (CLINICAL_TYPES.index(r["resourceType"]), _when(r) or "")
        )
        lines += [f"[{_reference(resource)}] {_describe(resource)}" for resource in ordered]
        return "\n".join(lines)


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
        patient = next(self._search("Patient", {"identifier": key}), None) or next(
            self._search("Patient", {"_id": key}), None
        )
        if patient is None:
            raise PatientNotFoundError(patient_id)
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
    client = client or httpx.Client(timeout=120)
    # Synthea patients refer to hospitals and practitioners, so those bundles must go first.
    paths = sorted(
        folder.glob("**/*.json"),
        key=lambda p: (not p.name.startswith(("hospital", "practitioner")), str(p)),
    )
    for path in paths:
        response = client.post(
            base_url.rstrip("/"),
            content=path.read_bytes(),
            headers={"Content-Type": "application/fhir+json"},
        )
        response.raise_for_status()
    return len(paths)


def _bundle_resources(path: Path) -> list[dict]:
    bundle = json.loads(path.read_text(encoding="utf-8"))
    return [entry["resource"] for entry in bundle.get("entry", [])]


def _patient_keys(patient: dict) -> set[str]:
    identifiers = {i["value"] for i in patient.get("identifier", []) if "value" in i}
    return {patient["id"], *identifiers}


def _reference(resource: dict) -> str:
    return f"{resource['resourceType']}/{resource['id']}"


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


def _describe_patient(patient: dict, on: date) -> str:
    born = date.fromisoformat(patient["birthDate"])
    age = on.year - born.year - ((on.month, on.day) < (born.month, born.day))
    state = next((a["state"] for a in patient.get("address", []) if "state" in a), "unknown")
    return f"age {age}, {patient.get('gender', 'unknown')}, state {state}"


def _status(condition: dict) -> str | None:
    return condition.get("clinicalStatus", {}).get("coding", [{}])[0].get("code")


def _describe(resource: dict) -> str:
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
    if period:
        parts.append(f"{period['start'][:10]} to {period.get('end', 'ongoing')[:10]}")
    elif when := _when(resource):
        parts.append(when[:10])
    if kind == "Condition":
        parts.append(_status(resource) or "status unknown")
    elif status := resource.get("status"):
        parts.append(status)
    parts += [note["text"] for note in resource.get("note", [])]
    return "; ".join(parts)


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
