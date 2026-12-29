"""Build FHIR bundles for the golden-set patients from a compact YAML description.

Synthea supplies realistic background charts, but it cannot be told to produce "physical therapy
that stopped two days short of six weeks". These hand-written patients can.
"""

import json
from pathlib import Path

import yaml

ICD10 = "http://hl7.org/fhir/sid/icd-10-cm"
CLINICAL_STATUS = "http://terminology.hl7.org/CodeSystem/condition-clinical"
IDENTIFIER_SYSTEM = "https://authpilot.example/patient-number"


def write_patient_bundles(spec_path: Path, folder: Path) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    patients = yaml.safe_load(spec_path.read_text(encoding="utf-8"))["patients"]
    for number, spec in patients.items():
        bundle = build_bundle(str(number), spec)
        path = folder / f"pt-{number}.json"
        path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return len(patients)


def build_bundle(number: str, spec: dict) -> dict:
    patient_id = f"pt-{number}"
    subject = {"reference": f"Patient/{patient_id}"}
    resources: list[dict] = [
        {
            "resourceType": "Patient",
            "id": patient_id,
            "identifier": [{"system": IDENTIFIER_SYSTEM, "value": number}],
            "name": [{"family": "Synthetic", "given": [f"Patient {number}"]}],
            "gender": spec["gender"],
            "birthDate": str(spec["born"]),
            "address": [{"state": spec["state"], "country": spec.get("country", "US")}],
        }
    ]
    for key, item in spec.get("conditions", {}).items():
        code: dict = {"text": item["text"]}
        if "icd10" in item:
            code["coding"] = [{"system": ICD10, "code": item["icd10"]}]
        status = item.get("status", "active")
        resources.append(
            {
                "resourceType": "Condition",
                "id": f"{number}-{key}",
                "clinicalStatus": {"coding": [{"system": CLINICAL_STATUS, "code": status}]},
                "code": code,
                "subject": subject,
                "onsetDateTime": str(item["onset"]),
                **_note(item),
            }
        )
    for key, item in spec.get("procedures", {}).items():
        resources.append(
            {
                "resourceType": "Procedure",
                "id": f"{number}-{key}",
                "status": "completed",
                "code": {"text": item["text"]},
                "subject": subject,
                **_timing(item, "performed"),
                **_note(item),
            }
        )
    for key, item in spec.get("medications", {}).items():
        resources.append(
            {
                "resourceType": "MedicationRequest",
                "id": f"{number}-{key}",
                "status": item.get("status", "active"),
                "intent": "order",
                "medicationCodeableConcept": {"text": item["text"]},
                "subject": subject,
                "authoredOn": str(item["date"]),
                **_note(item),
            }
        )
    for key, item in spec.get("observations", {}).items():
        value = item["value"]
        resources.append(
            {
                "resourceType": "Observation",
                "id": f"{number}-{key}",
                "status": "final",
                "code": {"text": item["text"]},
                "subject": subject,
                "effectiveDateTime": str(item["date"]),
                **(
                    {"valueString": value}
                    if isinstance(value, str)
                    else {"valueQuantity": {"value": value, "unit": item["unit"]}}
                ),
                **_note(item),
            }
        )
    return {
        "resourceType": "Bundle",
        "type": "transaction",
        "entry": [
            {
                "fullUrl": f"{r['resourceType']}/{r['id']}",
                "resource": r,
                "request": {"method": "PUT", "url": f"{r['resourceType']}/{r['id']}"},
            }
            for r in resources
        ],
    }


def _timing(item: dict, prefix: str) -> dict:
    if "from" in item:
        return {f"{prefix}Period": {"start": str(item["from"]), "end": str(item["to"])}}
    return {f"{prefix}DateTime": str(item["date"])}


def _note(item: dict) -> dict:
    return {"note": [{"text": item["note"]}]} if "note" in item else {}
