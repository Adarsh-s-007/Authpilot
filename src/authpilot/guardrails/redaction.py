"""Take names, addresses and numbers that identify a person out of text before a model reads it.

Only patient text goes through here: chart entries and what a coordinator types. Dates, ages and the
state stay, because the policies depend on them, so the result is not de-identified under HIPAA.

In a chart, the patient's name is known from the record. Other names are found by a cue such as
"Dr." or "daughter", because the census lists them and they stand where a name can stand, or by
AuthPilot's own trained model, which also knows names that are rare in the US.
Presidio's name finder is not used there. It took "J44.9", "L5-S1" and "Failed Levetiracetam" for
people, and hiding those removes evidence. It does read a coordinator's message, which holds none.
"""

import re
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path
from typing import Any

from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import (
    CreditCardRecognizer,
    PhoneRecognizer,
    SpacyRecognizer,
    UsSsnRecognizer,
)

from authpilot.agent.rules import STATES
from authpilot.fhir.record import PatientNotFoundError, PatientRecord, RecordSource
from authpilot.guardrails.name_finder import NameFinder

LANGUAGE_MODEL = "en_core_web_sm"

_UP, _LOW = "A-ZÀ-ÖØ-Þ", "a-zß-öø-ÿ"
# Smith, Óscar, McClure, O'Brien, Smith-Jones
_NAME = rf"[{_UP}](?:[{_LOW}]+|['’](?=[{_UP}]))(?:[-'’][{_UP}]?[{_LOW}]+|[{_UP}][{_LOW}]+)*"
_FULL_NAME = rf"{_NAME} (?:[{_UP}]\. )?{_NAME}"
_NAMES = rf"{_NAME}(?: (?:[{_UP}]\. )?{_NAME})?"
_RELATIVE = (
    r"(?:wife|husband|spouse|partner|daughter|son|mother|father|sister|brother)(?:-in-law)?|"
    r"caregiver|aunt|uncle|cousin|niece|nephew|grand(?:mother|father|son|daughter)|guardian|"
    r"friend|neighbor|roommate"
)
_STAFF = r"[Nn]urse|[Tt]herapist|[Ss]ocial worker|[Ii]nterpreter|[Tt]eacher|[Aa]ide|[Ss]urgeon"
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
        rf"\b(?:{_RELATIVE}|{_STAFF}),? "
        rf"(?!Practitioner|Aide|Assistant|Manager|Specialist)({_NAMES})",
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
        r"\b(?i:pin(?: ?code)?)[ :-]{1,3}(\d{3} ?\d{3})\b",  # India's postal code
    ],
    "PHONE": [r"(?<![\w-])((?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5})\b"],
    "BIRTH DATE": [rf"\b(?:DOB|[Dd]ate of birth|[Bb]orn(?: on)?):? ({_DAY})"],
    "ID": [
        # India: Aadhaar, the tax number PAN, the health account ABHA and the card of PM-JAY.
        r"(?i:\baadhaa?r|\buidai)[\w. ]{0,12}[ #:-]{1,3}(\d{4}[ -]?\d{4}[ -]?\d{4})\b",
        r"\b([2-9]\d{3}([ -])\d{4}\2\d{4})\b(?![ -]?\d)",
        r"\b([A-Z]{5}\d{4}[A-Z])\b",
        r"\b(\d{2}-\d{4}-\d{4}-\d{4})\b",
        r"(?i:\b(?:pm-?jay|ayushman(?: bharat)?|abha|ration) (?:card|id|number)(?: (?:no|number))?)"
        r"\.?[ #:]{1,3}((?=[\w-]*\d)[\w-]{6,})",
        r"\b(?:MRN|[Mm]edical record(?: number)?|[Mm]ember(?: ID)?|[Pp]olicy(?: number)?|"
        r"[Ss]ubscriber(?: ID)?|[Aa]ccount(?: number)?|[Ll]icense(?: number)?)"
        r"[ #:]{1,3}((?=[\w-]*\d)[\w-]{5,})",
    ],
}
# Two names in a row. The lookahead lets "Contact Maria Gonzalez" be read as two pairs.
_PAIR = re.compile(rf"\b(?=(({_NAME}) (?:[{_UP}]\. )?({_NAME}))\b)")
_LAST_FIRST = re.compile(rf"\b(({_NAME}), ({_NAME}))\b")
_ONE = re.compile(rf"(?<![\w'’-])({_NAME})\b")
# What people do, and test results, studies and treatments do not.
_ACTS = re.compile(
    r" (?:(?:also|then|often|frequently|kindly|has|had|is|was|will|would|can|who) )?(?:"
    r"sa(?:id|ys)|tells?|told|feels|felt|want(?:s|ed)|watch(?:es|ed)|drives|drove|liv(?:es|ed)|"
    r"br(?:ings|ought)|c(?:omes|ame|alled|alls)|agree[sd]|works|worked|ask(?:s|ed|ing)|den(?:ies|ied)|"
    r"(?:report|stat|not|mention|confirm|offer|visit|request|express|arriv|sign|advis|emphasiz|"
    r"document|verif|observ|explain|discuss|describ|instruct|encourag|assist|check|thank|help|"
    r"attend|accompan|translat|complain|insist|worr|review|recommend|suggest|speak|indicat|address)"
    r"(?:s|es|ed|d|ing|ies|ied))\b"
)
# After these words even a name that no list has is a name.
_ASKED = re.compile(
    r"\b(?:[Aa]ccording to|[Tt]hank(?:ed|s)?|[Aa]sk(?:ed)?|[Cc]ontact(?:ed)?|[Cc]heck with|[Tt]old|"
    r"[Hh]i|[Hh]ello|[Dd]ear|(?:notes?|letter|call|message|email|signature) from) $"
)
_CLAUSE = re.compile(r"\b(?:that|if|when|how|whether) $")
_SAYS = re.compile(
    r" (?:(?:also|then|often|frequently|kindly|has|had) )?(?:"
    r"said|says|told|asked|mentioned|visited|"
    r"requested|offered|called|arrived|agreed|lives|thanked|insisted|worries|wants)\b"
)
# "Beck Depression Inventory" and "Lawrence General" are named after people, but tell about nobody.
_NAMED_AFTER = re.compile(
    r"(?: [\w-]+)?,? (?:[Ss]igns?|[Tt]est(?:ing)?|[Dd]isease|[Ss]yndrome|[Ss]cale|[Ii]ndex|"
    r"[Ss]core|"
    r"[Cc]lass(?:ification)?|[Gg]rade|[Ss]tage|[Ii]nventory|[Cc]riteria|[Cc]yst|[Ff]racture|"
    r"[Pp]rocedure|[Mm]aneuver|[Rr]eflex|[Tt]ooth|[Cc]linic|[Hh]ospital|General|Medical|Health|"
    r"Center|University|Memorial|[Ee]sophagus|[Nn]euroma|[Pp]alsy|[Dd]eformity|[Bb]race|[Tt]able)\b"
)
# These are names only in the middle of a sentence.
_ORDINARY_AT_THE_START = frozenset({"WILL", "MARK", "GRANT", "HOPE", "BILL", "ART", "PAGE", "JOY"})
_PROCEDURE = re.compile(r"(?:scopic|scopy|tomy|plasty|gram|graphy|itis|osis)\b")
# What else the language model finds: dates, amounts, places and so on.
_OTHER_ENTITIES = "CARDINAL DATE EVENT FAC GPE LANGUAGE LAW LOC MONEY NORP ORDINAL ORG PERCENT"
_OTHER_ENTITIES += " PRODUCT QUANTITY TIME WORK_OF_ART"
# India's public insurance. Its first two words are also first names.
_SCHEMES = re.compile(r"\b(?:Ayushman Bharat|Ayushman (?=[Cc]ard)|PM-?JAY)(?: PM-?JAY)?\b", re.I)
_LABELS = {"PERSON": "NAME", "US_SSN": "SSN", "PHONE_NUMBER": "PHONE", "CREDIT_CARD": "CARD"}


@cache
def _names(file: str) -> frozenset[str]:
    lines = Path(__file__).with_name("names").joinpath(file).read_text(encoding="utf-8")
    return frozenset(line for line in lines.splitlines() if not line.startswith("#"))


def _is_first_name(word: str) -> bool:
    return _is_listed(word, "first.txt")


def _is_last_name(word: str) -> bool:
    return _is_listed(word, "last.txt")


def _is_listed(word: str, file: str) -> bool:
    return any(part in _names(file) for part in _plain(word).split("-"))


def _is_ordinary(word: str) -> bool:
    name = _plain(word)
    return name in _names("ordinary.txt") or name.title() in STATES


def _plain(word: str) -> str:
    """As the census prints it: OBRIEN for O'Brien and OSCAR for Óscar."""
    letters = unicodedata.normalize("NFKD", re.sub(r"['’]s$", "", word))
    return re.sub(r"['’\u0300-\u036f]", "", letters).upper()


def _names_in_context(text: str, strict: bool) -> Iterable[tuple[int, int]]:
    """Names from the census, and words that stand where only a name can stand.

    With `strict`, what is around a listed name must fit too: "Watson advised rest" and "with Josh
    Bechtelar", but not "Failed Allegra" or "Lawrence General".
    """
    for match in _PAIR.finditer(text):
        _, first, last = match.groups()
        start, end = match.span(1)
        if _is_ordinary(first) or not _is_first_name(first) or _NAMED_AFTER.match(text, end):
            continue
        acts = _ACTS.match(text, end)
        if not strict or _is_last_name(last) or acts or _in_a_sentence(text, start):
            yield match.span(1)
    for match in _LAST_FIRST.finditer(text):
        _, last, first = match.groups()
        if _is_ordinary(last) or _is_ordinary(first):
            continue
        if (_is_last_name(last) and _is_first_name(first)) or not strict:
            yield match.span(1)
    for match in _ONE.finditer(text):
        word, (start, end) = match[1], match.span(1)
        inside = _in_a_sentence(text, start)
        if _is_ordinary(word) or _NAMED_AFTER.match(text, end):
            continue
        if not inside and _plain(word) in _ORDINARY_AT_THE_START:
            continue
        acts = _ACTS.match(text, end) or _CLAUSE.search(text, 0, start)
        if (
            _ASKED.search(text, 0, start)
            or (inside and _SAYS.match(text, end))
            or (acts and (_is_first_name(word) or _is_last_name(word)))
            or ((inside or not strict) and _is_first_name(word))
            or (not strict and text[start:end].endswith(("'s", "’s")))
        ):
            yield match.span(1)


def _in_a_sentence(text: str, start: int) -> bool:
    """After a word in lower case, where a name still has its capital letter."""
    return bool(re.search(r"\b[a-z]+ $", text[:start]))


def _can_be_a_name(text: str, start: int, end: int) -> bool:
    """What the trained model finds, without the few things that code knows better."""
    found = text[start:end]
    after = re.compile("['’]s?").match(text, end)
    return (
        found[0].isupper()
        and not re.search(r"\d", found)
        and not _is_ordinary(found)
        and not _NAMED_AFTER.match(text, after.end() if after else end)
    )


class LanguageModelMissingError(RuntimeError):
    def __init__(self):
        super().__init__(
            f"Redaction needs the spaCy model {LANGUAGE_MODEL}. Install it with "
            f"`python -m spacy download {LANGUAGE_MODEL}`."
        )


class Redactor:
    def __init__(self, name_finder: Callable[[str], list[tuple[int, int]]] | None = None):
        """`name_finder` replaces the trained model."""
        self._name_finder = name_finder or NameFinder()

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

        `find_names` finds more names, and sometimes hides a word that is no name.
        """
        return _hide(text, self.spans(text, known, find_names=find_names))

    def spans(
        self, text: str, known: Iterable[str] = (), *, find_names: bool = False
    ) -> list[tuple[int, int, str]]:
        """Start, end and kind of everything to hide. They can overlap."""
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
        spans += [(*span, "NAME") for span in _names_in_context(text, strict=not find_names)]
        for found in self._analyzer.analyze(text, "en"):
            if found.entity_type != "PERSON" or (
                find_names
                and re.fullmatch(_FULL_NAME, text[found.start : found.end])
                and not _PROCEDURE.search(text, found.start, found.end)
            ):
                spans.append((found.start, found.end, _LABELS[found.entity_type]))
        spans += [
            (*span, "NAME") for span in self._name_finder(text) if _can_be_a_name(text, *span)
        ]
        schemes = [match.span() for match in _SCHEMES.finditer(text)]
        return [
            (start, end, label)
            for start, end, label in spans
            if label != "NAME" or not any(a <= start and end <= b for a, b in schemes)
        ]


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
