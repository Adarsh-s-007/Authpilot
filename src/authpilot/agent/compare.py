"""Compare chart entries with the numbers in a criterion.

A small model that is told "lasted 40 days" and "6-week trial" often gets the comparison wrong, even
when the answer is printed next to the entry. So code compares twice: the notes on each entry help
the model to find the right one, and `shortfall` has the last word on the entries that it cites.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from authpilot.fhir.record import ChartEntry
from authpilot.schemas import Verdict

_DAYS = {"day": 1, "week": 7, "month": 365 / 12, "year": 365}
_DURATION = re.compile(
    r"(?<![\d.])(\d+)\)?[ -]?(day|week|month|year)s?\b"
    r"(?!(?: of age)? (?:old\b|(?:or|and) (?:older|younger))| of age)",
    re.I,
)
_RECENT = re.compile(
    r"\b(?:within|past|last|previous|prior|preceding)(?: the)?(?: past| last| prior)? $", re.I
)
_AFTER_EVENT = re.compile(r"(?: |-)(?:of|after|following|span)\b", re.I)
# "Up to 12 visits in 90 days" and "an initial 12-week period" do not ask for a minimum length.
_NO_MINIMUM = re.compile(
    r"(?:\b(?:up to|limited to|every|per|each|in|than|initial|this|that|first|next|after|until"
    r"|before|within|aged?)(?: an?)?(?: \d+ to)?|\baged? [≥>]|[<≤]) ?$",
    re.I,
)
_MORE_THAN = re.compile(r"\b(?:more|longer|greater) than $", re.I)
_NUMBER = r" ?(\d+(?:\.\d+)?)\b(?![ -]?(?:days?|weeks?|months?|years?)\b)"
_AT_LEAST = re.compile(
    r"(?:[≥>]|\b(?:at least|at or above|minimum of|(?:greater|more|higher) than(?: or equal to)?))"
    + _NUMBER,
    re.I,
)
_AT_MOST = re.compile(
    r"(?:[≤<]|\b(?:at most|at or below|maximum of|below|(?:less|lower) than(?: or equal to)?))"
    + _NUMBER,
    re.I,
)
_UNDER_AGE = re.compile(r"\b(?:less than|under|younger than|below) (\d+) years", re.I)
_FROM_AGE = re.compile(
    r"(?:\baged? ?[≥>]|\baged? at least) ?(\d+) years|\b(\d+) years(?: of age)? (?:or|and) older",
    re.I,
)
_OVER_AGE = re.compile(r"\b(?:over|older than|above) (\d+) years|\bage [>] ?(\d+) years", re.I)
# Eyesight of 6/24 sees at 6 metres what others see at 24, so a larger second number is worse.
_WORSE_SIGHT = re.compile(r"< ?6/(\d+)")
_SIGHT = re.compile(r"\b6/(\d+)\b")
_LARGER_THAN = re.compile(r"> ?(\d+) mm\b")
_SIZE = re.compile(r"\b(\d+(?:\.\d+)?) ?(mm|cm)\b")
_FOR_A_SUBGROUP = re.compile(r" ?\(or [^()]*\bdescent\)", re.I)
_AFTER_TREATMENT = re.compile(r"\bafter (?:the |a )?(?:treatment|trial|therapy)", re.I)


@dataclass(frozen=True)
class Limits:
    """What a criterion asks for in numbers. Names such as "6 weeks" map to days."""

    lengths: dict[str, float] = field(default_factory=dict)
    recent: dict[str, float] = field(default_factory=dict)
    at_least: list[float] = field(default_factory=list)
    at_most: list[float] = field(default_factory=list)
    ages: list[int] = field(default_factory=list)
    after_treatment: bool = False


def read_limits(criterion: str) -> Limits:
    # The chart does not record descent, so another limit in brackets for it is left to staff.
    criterion = _FOR_A_SUBGROUP.sub("", criterion)
    lengths, recent = {}, {}
    for match in _DURATION.finditer(criterion):
        count, unit = match[1], match[2].lower()
        before, after = criterion[: match.start()], criterion[match.end() :]
        name, days = f"{count} {unit}{'' if count == '1' else 's'}", int(count) * _DAYS[unit]
        if _RECENT.search(before):
            if not _AFTER_EVENT.match(after):
                recent[name] = days
        elif _MORE_THAN.search(before) or not _NO_MINIMUM.search(before):
            lengths[name] = days
    ages = [
        int(next(filter(None, match.groups())))
        for pattern in (_UNDER_AGE, _FROM_AGE, _OVER_AGE)
        for match in pattern.finditer(criterion)
    ]
    return Limits(
        lengths=lengths,
        recent=recent,
        at_least=[float(number) for number in _AT_LEAST.findall(criterion)],
        at_most=[float(number) for number in _AT_MOST.findall(criterion)],
        ages=list(dict.fromkeys(ages)),
        after_treatment=bool(_AFTER_TREATMENT.search(criterion)),
    )


def describe_entries(criterion: str, chart: Sequence[ChartEntry]) -> list[str]:
    """Each entry's text, followed by what the criterion's numbers mean for it."""
    limits = read_limits(criterion)
    courses = [entry for entry in chart if entry.is_course] if limits.after_treatment else []
    lines = []
    for entry in chart:
        notes = []
        if entry.age is not None:
            notes += [_against(entry.age, limit) for limit in limits.ages]
        if entry.value is not None and _mentions(criterion, entry):
            notes += [_against(entry.value, n) for n in (*limits.at_least, *limits.at_most)]
        for name, days in limits.lengths.items():
            if entry.is_treatment and entry.days_long is not None:
                notes.append(
                    f"lasted {'at least' if entry.days_long >= days else 'LESS THAN'} {name}"
                )
            elif entry.is_condition and entry.days_ago is not None:
                since = "at least" if entry.days_ago >= days else "LESS THAN"
                notes.append(f"began {since} {name} before the service date")
        for name, days in limits.recent.items():
            if entry.is_event and entry.days_ago is not None:
                notes.append(f"{'within' if entry.days_ago <= days else 'NOT within'} {name}")
        if courses and entry.is_event and not entry.is_course and entry.days_ago is not None:
            notes.append(_position(entry, courses[-1]))
        lines.append(f"{entry.text} [{'; '.join(notes)}]" if notes else entry.text)
    return lines


class Shortfall(NamedTuple):
    verdict: Verdict
    reason: str
    entries: list[ChartEntry]  # what shows it


def shortfall(
    criterion: str, cited: Sequence[ChartEntry], chart: Sequence[ChartEntry]
) -> Shortfall | None:
    """Why the chart cannot meet the criterion, going by its numbers alone.

    None means that the numbers do not rule it out, not that the criterion is met.
    """
    limits = read_limits(criterion)
    # An entry of the kind that the criterion names counts before others, cited or not.
    named = [entry for entry in chart if _mentions(criterion, entry)]

    courses = [entry for entry in chart if entry.is_course and entry.days_ago is not None]
    visits = [e for e in cited if e.is_event and not e.is_course and e.days_ago is not None]
    if (
        limits.after_treatment
        and courses
        and visits
        and all(_position(visit, courses[-1]) != _AFTER for visit in visits)
    ):
        reason = "No visit after the treatment ended is on record."
        return Shortfall(Verdict.MISSING_EVIDENCE, reason, visits)

    events = [e for e in named or cited if e.is_event and e.days_ago is not None]
    if limits.recent and events:
        name, days = max(limits.recent.items(), key=lambda item: item[1])
        if all(entry.days_ago > days for entry in events):
            reason = f"This was more than {name} before the date of service."
            return Shortfall(Verdict.NOT_MET, reason, events)

    if limits.lengths:
        name, days = min(limits.lengths.items(), key=lambda item: item[1])
        treatments = [e for e in cited if e.is_treatment and e.days_long is not None]
        conditions = [e for e in cited if e.is_condition and e.days_ago is not None]
        if treatments and _days_covered(treatments) < days:
            reason = f"The recorded treatment lasted less than {name}."
            return Shortfall(Verdict.NOT_MET, reason, treatments)
        if not treatments and conditions and all(e.days_ago < days for e in conditions):
            reason = f"This began less than {name} before the date of service."
            return Shortfall(Verdict.NOT_MET, reason, conditions)

    measured = [entry for entry in named if entry.value is not None]
    if measured:
        latest = measured[-1]
        if limits.at_least and latest.value < min(limits.at_least):
            reason = f"{latest.value:g} is less than {min(limits.at_least):g}."
            return Shortfall(Verdict.NOT_MET, reason, [latest])
        if limits.at_most and latest.value > max(limits.at_most):
            reason = f"{latest.value:g} is more than {max(limits.at_most):g}."
            return Shortfall(Verdict.NOT_MET, reason, [latest])
    return None


def excluded_by_age(
    rule: str, _: Sequence[ChartEntry], chart: Sequence[ChartEntry]
) -> Shortfall | None:
    """Whether a rule such as "not covered over 60 years of age" leaves the patient out."""
    limits = [int(first or second) for first, second in _OVER_AGE.findall(rule)]
    for entry in chart:
        if entry.age is not None and limits and entry.age > max(limits):
            reason = f"The patient is {entry.age}, which is over {max(limits)}."
            return Shortfall(Verdict.NOT_MET, reason, [entry])
    return None


def below_limit(question: str, cited: Sequence[ChartEntry]) -> Shortfall | None:
    """Whether eyesight or a stone does not pass the limit. 20 mm is not over 20 mm."""
    if limit := _WORSE_SIGHT.search(question):
        for entry in cited:
            sight = _SIGHT.search(entry.text)
            if sight and int(sight[1]) <= int(limit[1]):
                reason = f"6/{sight[1]} is not worse than 6/{limit[1]}."
                return Shortfall(Verdict.NOT_MET, reason, [entry])
    if limit := _LARGER_THAN.search(question):
        sizes = [
            (float(number) * (10 if unit == "cm" else 1), entry)
            for entry in cited
            for number, unit in _SIZE.findall(entry.text)
        ]
        size, entry = max(sizes, key=lambda found: found[0], default=(None, None))
        if size is not None and size <= int(limit[1]):
            reason = f"{size:g} mm is not over {limit[1]} mm."
            return Shortfall(Verdict.NOT_MET, reason, [entry])
    return None


def too_little(
    question: str, cited: Sequence[ChartEntry], chart: Sequence[ChartEntry]
) -> Shortfall | None:
    """Whether the answer to "is the patient age >55 years?" is no, going by numbers."""
    limits = [int(first or second) for first, second in _OVER_AGE.findall(question)]
    for entry in chart:
        if entry.age is not None and limits and entry.age <= min(limits):
            reason = f"The patient is {entry.age}, which is not over {min(limits)}."
            return Shortfall(Verdict.NOT_MET, reason, [entry])
    return shortfall(question, cited, chart)


_AFTER = "after the treatment ended"


def _against(value: float, limit: float) -> str:
    relation = "equal to" if value == limit else "LESS THAN" if value < limit else "more than"
    return f"{value:g} is {relation} {limit:g}"


def _position(entry: ChartEntry, course: ChartEntry) -> str:
    if entry.days_ago > course.days_ago:
        return "BEFORE the treatment began"
    if entry.days_ago > course.days_ago - course.days_long:
        return "DURING the treatment"
    return _AFTER


def _days_covered(entries: Sequence[ChartEntry]) -> int:
    """Days with any of the treatments, so two short courses in a row count together."""
    spans = sorted((-e.days_ago, e.days_long - e.days_ago) for e in entries)
    total, reached = 0, spans[0][0]
    for start, end in spans:
        total += max(0, end - max(start, reached))
        reached = max(reached, end)
    return total


def _mentions(criterion: str, entry: ChartEntry) -> bool:
    """Whether the criterion names the entry, in full or by its initials, such as BMI or HSAT."""
    words = re.findall(r"[a-z]+", entry.name.lower())
    if len(words) < 2:
        return bool(words) and words[0] in criterion.lower()
    initials = "".join(word[0] for word in words)
    plain = " ".join(re.findall(r"[a-z]+", criterion.lower()))
    return " ".join(words) in plain or bool(re.search(rf"\b{initials}s?\b", plain))
