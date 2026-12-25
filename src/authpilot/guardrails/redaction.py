"""Take names, addresses and numbers that identify a person out of text before a model reads it.

Only patient text goes through here: chart entries and what a coordinator types. Dates, ages and the
state stay, because the policies depend on them, so the result is not de-identified under HIPAA.

In a chart, the patient's name is known from the record and other names need a cue such as "Dr." or
"daughter". Presidio's name finder is not used there. It took "J44.9", "L5-S1" and "Failed
Levetiracetam" for people, and hiding those removes evidence. It does read a coordinator's message,
which holds no evidence.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import (
    CreditCardRecognizer,
    PhoneRecognizer,
    SpacyRecognizer,
    UsSsnRecognizer,
)

from authpilot.fhir.record import PatientNotFoundError, PatientRecord, RecordSource

LANGUAGE_MODEL = "en_core_web_sm"

_UP, _LOW = "A-ZÀ-ÖØ-Þ", "a-zß-öø-ÿ"
# Smith, Óscar, McClure, O'Brien, Smith-Jones
_NAME = rf"[{_UP}](?:[{_LOW}]+|['’](?=[{_UP}]))(?:[-'’][{_UP}]?[{_LOW}]+|[{_UP}][{_LOW}]+)*"
_FULL_NAME = rf"{_NAME} (?:[{_UP}]\. )?{_NAME}"
_NAMES = rf"{_NAME}(?: (?:[{_UP}]\. )?{_NAME})?"
_RELATIVE = (
    r"wife|husband|spouse|partner|daughter|son|mother|father|sister|brother|caregiver|aunt|uncle"
)
_STREET = (
    r"(?i:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Boulevard|Blvd|Court|Ct|Way|Place|Pl|Terrace|"
    r"Trail|Circle|Parkway|Pkwy|Highway|Hwy|Square|Plaza|Heights|Crossing|Loop|Pike)|"
    r"(?:Dr|DR)(?=,|\.?$)"  # not "6 Visits With Dr. Smith"
)
_WORD = rf"(?:[NSEW]\.|[{_UP}](?:[\w.'’-]*\w)?|\d+(?:st|nd|rd|th|ST|ND|RD|TH))"
_DAY = r"(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2}|[A-Z][a-z]+ \d{1,2},? \d{4})"
# Each pattern hides its first group, so that the cue in front of it stays readable.
_PATTERNS = {
    "NAME": [
        rf"\b(?:Dr|Mr|Mrs|Ms|Miss|Prof)\.? ({_NAMES})",
        rf"\b(?:{_RELATIVE}),? ({_NAMES})",
        rf"\b(?:[Ss]poke (?:to|with)|[Cc]all(?:ed)?|[Cc]ontact(?:ed)?|[Aa]sk for|named) ({_NAMES})",
        rf"\b(?:[Pp]atient|[Pp]t)(?: name:?|:) ({_FULL_NAME})\b",
        rf"\b(?:[Rr]eferred|[Ss]een|[Oo]rdered|[Ss]igned|[Rr]eviewed) by ({_FULL_NAME})",
        rf"\b({_FULL_NAME})(?:,? (?:MD|RN|NP|DPT|LCSW)|, (?:DO|PA|PA-C|PT))\b",
    ],
    "EMAIL": [r"([\w.+'’-]+@[\w-]+(?:\.[\w-]+)+)"],
    "ADDRESS": [
        rf"\b(\d+ (?:{_WORD} ){{1,4}}(?:{_STREET})\b(?:,? (?:Apt|Unit|Suite) \w+)?"
        rf"(?:, [{_UP}][\w ]+?(?=,| [A-Z]{{2}}\b|\.))?)",
        rf"\b(\d+(?:,? {_WORD}){{1,6}}),? [A-Z]{{2}},? \d{{5}}\b",
        rf"\b(?:[Ll]ives|[Rr]esides|[Hh]ome visit|[Aa]ddress)(?: at|:)? (\d+(?: {_WORD}){{1,4}})",
        r"\b[A-Z]{2},? (\d{5}(?:-\d{4})?)\b",
    ],
    "BIRTH DATE": [rf"\b(?:DOB|[Dd]ate of birth|[Bb]orn(?: on)?):? ({_DAY})"],
    "ID": [
        r"\b(?:MRN|[Mm]edical record(?: number)?|[Mm]ember(?: ID)?|[Pp]olicy(?: number)?|"
        r"[Ss]ubscriber(?: ID)?|[Aa]ccount(?: number)?|[Ll]icense(?: number)?)"
        r"[ #:]{1,3}((?=[\w-]*\d)[\w-]{5,})",
    ],
}
# What else the language model finds: dates, amounts, places and so on.
_OTHER_ENTITIES = "CARDINAL DATE EVENT FAC GPE LANGUAGE LAW LOC MONEY NORP ORDINAL ORG PERCENT"
_OTHER_ENTITIES += " PRODUCT QUANTITY TIME WORK_OF_ART"
_LABELS = {"PERSON": "NAME", "US_SSN": "SSN", "PHONE_NUMBER": "PHONE", "CREDIT_CARD": "CARD"}


class LanguageModelMissingError(RuntimeError):
    def __init__(self):
        super().__init__(
            f"Redaction needs the spaCy model {LANGUAGE_MODEL}. Install it with "
            f"`python -m spacy download {LANGUAGE_MODEL}`."
        )


class Redactor:
    @cached_property
    def _analyzer(self) -> AnalyzerEngine:
        import spacy.util

        # Presidio would download it by itself, which a server must not do.
        if not spacy.util.is_package(LANGUAGE_MODEL):
            raise LanguageModelMissingError
        engine = NlpEngineProvider(
            nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": LANGUAGE_MODEL}],
                "ner_model_configuration": {
                    "model_to_presidio_entity_mapping": {"PERSON": "PERSON"},
                    "labels_to_ignore": _OTHER_ENTITIES.split(),
                },
            }
        ).create_engine()
        # Not the default set. Its driver's license pattern matches ICD-10 codes and vertebrae.
        registry = RecognizerRegistry(
            recognizers=[
                SpacyRecognizer(supported_entities=["PERSON"]),
                UsSsnRecognizer(),
                CreditCardRecognizer(),
                PhoneRecognizer(supported_regions=["US"]),
            ],
            supported_languages=["en"],
        )
        return AnalyzerEngine(registry=registry, nlp_engine=engine, supported_languages=["en"])

    def __call__(self, text: str, known: Iterable[str] = (), *, find_names: bool = False) -> str:
        """The text with each identifier replaced by its kind. `known` values are always hidden.

        `find_names` also hides full names that have no cue, and sometimes a word that is no name.
        """
        spans = [
            (*match.span(1), label)
            for label, patterns in _PATTERNS.items()
            for pattern in patterns
            for match in re.finditer(pattern, text)
        ]
        spans += [
            (match.start(), match.end(), "NAME")
            for value in known
            # Not in lower case, so that a patient called White keeps their white blood cells.
            for spelling in {value, value.upper(), value.title()}
            for match in re.finditer(rf"\b{re.escape(spelling)}\b", text)
        ]
        for found in self._analyzer.analyze(text, "en"):
            if found.entity_type != "PERSON" or (
                find_names and re.fullmatch(_FULL_NAME, text[found.start : found.end])
            ):
                spans.append((found.start, found.end, _LABELS[found.entity_type]))
        return _hide(text, spans)


@dataclass
class RedactedRecords:
    """A record source that keeps identifiers to itself, so that nothing after it can leak them."""

    source: RecordSource
    redactor: Redactor

    def get(self, patient_id: str) -> PatientRecord:
        record = self.source.get(patient_id)
        known = identifiers_of(record.patient)
        patient = {key: record.patient[key] for key in _KEPT if key in record.patient}
        states = [{"state": a["state"]} for a in record.patient.get("address", []) if "state" in a]
        return PatientRecord(
            patient | {"address": states},
            [self._redact(resource, known) for resource in record.resources],
        )

    def clean(self, message: str, patient_id: str | None) -> str:
        """What a coordinator wrote about this patient, without what identifies the patient."""
        try:
            known = identifiers_of(self.source.get(patient_id).patient) if patient_id else []
        except PatientNotFoundError:
            known = []
        return self.redactor(message, known, find_names=True)

    def _redact(self, value: Any, known: list[str]) -> Any:
        if isinstance(value, dict):
            return {key: self._redact(item, known) for key, item in value.items()}
        if isinstance(value, list):
            return [self._redact(item, known) for item in value]
        # Codes, dates, URLs and references have no spaces.
        if isinstance(value, str) and (" " in value or "@" in value):
            return self.redactor(value, known)
        return value


# What the checks need from the Patient resource, besides the state.
_KEPT = ("resourceType", "id", "identifier", "birthDate", "gender")


def identifiers_of(patient: dict) -> list[str]:
    """What the FHIR Patient resource says about who this is, to look for in the notes."""
    names = [
        part
        for name in patient.get("name", [])
        for part in [name.get("family", ""), *name.get("given", [])]
    ]
    lines = [line for address in patient.get("address", []) for line in address.get("line", [])]
    contacts = [item.get("value", "") for item in patient.get("telecom", [])]
    # Initials would also hide ordinary letters.
    return [value for value in [*names, *lines, *contacts] if len(value) > 2]


def _hide(text: str, spans: list[tuple[int, int, str]]) -> str:
    parts, end = [], 0
    for start, stop, label in sorted(spans, key=lambda span: (span[0], -span[1])):
        if start >= end:
            parts += [text[end:start], f"<{label}>"]
        end = max(end, stop)
    return "".join([*parts, text[end:]])
