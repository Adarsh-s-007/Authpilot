"""Find the chart entries that belong on the form for a cashless stay in hospital.

The model answers two small questions: which condition the treatment is for, and which entries are
about it. It gives only labels, so it can overlook something or pick too much, but it cannot make
anything up. Whether an entry is a visit, a test or a treatment is read from its name by code.
"""

import re
from collections.abc import Sequence

from authpilot.agent.prompts import (
    FIND_REASON,
    FIND_RELATED,
    entry_labels,
    find_reason_prompt,
    find_related_prompt,
    form_entries_schema,
    form_reason_schema,
)
from authpilot.fhir.record import ChartEntry
from authpilot.rag.llm import ChatModel, Usage

MOST_ENTRIES = 60  # besides the conditions, so that a long history fits into the prompt
_VISIT = re.compile(
    r"visit|consult|clinic(?!al)|evaluation|appointment|check-?up|encounter|follow-?up|referral",
    re.I,
)
_TEST = re.compile(
    r"x-?ray|ultraso|scan|imaging|\btests?\b|examination|scopy|\w{3}gram\b|graph|biopsy|cytology|"
    r"culture|biometry|measurement|\b(?:USG|CT|NCCT|HRCT|MRI|PET|ECG|EKG|EEG)\b",
    re.I,
)


def pick_entries(
    model: ChatModel, procedure: str, chart: Sequence[ChartEntry]
) -> tuple[dict[str, list[str]], list[str], Usage]:
    """FHIR references by field, and notes for the person who checks the form."""
    labelled = dict(zip(entry_labels(chart), chart, strict=True))
    conditions = {label: entry for label, entry in labelled.items() if entry.is_condition}
    others = [
        label for label, entry in labelled.items() if label not in conditions and entry.age is None
    ]
    picked: dict[str, list[str]] = {"reason": [], "complaint": [], "findings": [], "earlier": []}
    notes, usage, illness = [], Usage(), procedure
    if conditions:
        prompt = find_reason_prompt(procedure, conditions)
        result = model.generate(FIND_REASON, prompt, form_reason_schema(list(conditions)))
        usage += result.usage
        if reason := conditions.get(result.output.reason):
            picked["reason"].append(reason.reference)
            illness = _name(reason)
    if not picked["reason"]:
        notes.append("No condition in the chart seems to be the reason for this treatment.")
    if len(others) > MOST_ENTRIES:
        others = others[-MOST_ENTRIES:]
        notes.append(f"Only the newest {MOST_ENTRIES} visits, tests and medicines were read.")
    if others:
        prompt = find_related_prompt(procedure, illness, {o: labelled[o] for o in others})
        result = model.generate(FIND_RELATED, prompt, form_entries_schema(others))
        usage += result.usage
        for label in dict.fromkeys(result.output.entries):
            picked[_field_of(labelled[label])].append(labelled[label].reference)
    return picked, notes, usage


def _field_of(entry: ChartEntry) -> str:
    if entry.reference.startswith("Observation/"):
        return "findings"
    if entry.is_treatment:
        return "earlier"
    if _VISIT.search(_name(entry)):
        return "complaint"
    return "findings" if _TEST.search(_name(entry)) else "earlier"


def _name(entry: ChartEntry) -> str:
    return entry.name or entry.text  # some charts name an entry only by its code
