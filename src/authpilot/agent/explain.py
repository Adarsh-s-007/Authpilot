"""Check a model's explanation against the chart, number by number.

A verdict can be right and its explanation wrong: "a visit 16 days after the therapy ended", when it
was 5 days after the therapy and 16 days before the date of service. Code cannot judge every
sentence, but it can work out every length of time. An explanation with a number that the chart does
not hold is replaced by what the cited entries say.
"""

import re
from collections.abc import Iterable, Sequence
from datetime import date

from authpilot.fhir.record import ChartEntry

_UNITS = {"day": 1, "week": 7, "month": 365 / 12, "year": 365}
_LENGTH = re.compile(
    r"(?<![\d.-])(\d+)[ -]?(day|week|month|year)s?\b(?:,? and (\d+) days?\b)?(?! of age| old|-old)"
    r"(?: \([^)]*\))?",
    re.I,
)
_AFTER = re.compile(r" (?:after|following|later than|since)\b", re.I)
_BEFORE_SERVICE = re.compile(
    r" (?:before|prior to|ahead of|preceding) (?:the |this |their )?(?:\w+ ){0,3}?"
    r"(?:service|procedure|surgery|request|imaging|scan|MRI|test|study|treatment date)\b",
    re.I,
)
_LOOSE = re.compile(r"\b(?:at least|more than|over|longer than|exceed(?:s|ing)?)(?: the)? $", re.I)
_LIMIT = re.compile(
    r"\b(?:at least|(?:more|less|fewer|longer|shorter) than|over|under|within|the)(?: the)? $", re.I
)
_LASTED = re.compile(
    r"\b(?:last(?:ed|ing|s)|completed|course of|trial of)(?: (?:a|only|about|exactly))? $", re.I
)
_WITHIN = re.compile(r"\bwithin (?:the |a )?(?:past |last |previous |preceding |required )?$", re.I)
_DENIED = re.compile(r"(?:\bnot|\bnever|n't)(?: \w+){0,2} $", re.I)
_NUMBER = re.compile(r"(?<![\w.-])\d+(?:\.\d+)?(?![\w-]|\.\d)")
_DAY = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_SENTENCE_END = re.compile(r"[.!?][\"')]*(?=\s|$)")


def finished(explanation: str) -> str:
    """Without the last sentence, if the model ran out of room in the middle of it."""
    ends = [match.end() for match in _SENTENCE_END.finditer(explanation)]
    return explanation[: ends[-1]] if ends else explanation


def wrong_number(
    explanation: str, sources: Iterable[str], chart: Sequence[ChartEntry], on: date
) -> str:
    """The first number or date that the chart and the policy do not hold, or an empty text.

    `sources` are other texts that the explanation may take numbers from, such as the criterion.
    `on` is the date of service.
    """
    texts = [*sources, on.isoformat(), *(entry.text for entry in chart)]
    known = " ".join(texts)
    for day in _DAY.findall(explanation):
        if day not in known:
            return day
    if wrong := _wrong_period(explanation, on):
        return wrong
    rest = _DAY.sub(" ", explanation)
    # An entry starts with its dates, and its note follows. "A 14-day diary" is in the note.
    notes = [entry.text.partition(". ")[2] for entry in chart]
    asked = {_days(match) for text in [*sources, *notes] for match in _LENGTH.finditer(text)}
    for match in _LENGTH.finditer(rest):
        if not _is_true(match, rest, asked, chart):
            return match[0]
    numbers = {float(number) for number in re.findall(r"\d+(?:\.\d+)?", known)}
    for number in _NUMBER.findall(_LENGTH.sub(" ", rest)):
        if float(number) not in numbers:
            return number
    return ""


def _wrong_period(explanation: str, on: date) -> str:
    """ "On 2025-10-15, within the past 12 months" is wrong if the service is 14 months later."""
    for match in _LENGTH.finditer(explanation):
        before = explanation[: match.start()]
        within = _WITHIN.search(before)
        days = _DAY.findall(before[before.rfind(". ") + 1 :])
        if not within or not days:
            continue
        is_inside = (on - date.fromisoformat(days[-1])).days <= _days(match)
        if is_inside == bool(_DENIED.search(before[: within.start()])):
            return explanation[within.start() : match.end()]
    return ""


def from_the_chart(cited: Sequence[ChartEntry]) -> str:
    """What the cited entries say, in the words and dates of the chart."""
    lines = [
        f"{entry.name} ({when})" if entry.name else when
        for entry in cited
        for when in [entry.text.split(". ", 1)[0]]
    ]
    return f"On record: {'; '.join(lines)}." if lines else ""


def _is_true(match: re.Match, text: str, asked: set[float], chart: Sequence[ChartEntry]) -> bool:
    days, slack = _days(match), 0 if match[2].lower() == "day" else _UNITS[match[2].lower()] - 1
    starts = [e.days_ago for e in chart if e.days_ago is not None]
    ends = [e.days_ago - e.days_long for e in chart if None not in (e.days_ago, e.days_long)]
    lengths = [e.days_long for e in chart if e.days_long is not None]
    moments = {*starts, *ends}
    # A medication that the patient still takes ends on day 0. Nothing happened on that day.
    moments.discard(0)
    gaps = {abs(one - other) for one in moments for other in moments if one != other}

    def fits(options: Iterable[float]) -> bool:
        return any(abs(days - option) <= slack for option in options)

    if _BEFORE_SERVICE.match(text, match.end()):
        limit = _LIMIT.search(text[: match.start()])
        return fits(moments) or bool(limit and days in asked)
    if _AFTER.match(text, match.end()):
        return fits(gaps) or days in asked
    if _LOOSE.search(text[: match.start()]) and any(days <= n for n in (*lengths, *starts)):
        return True
    if _LASTED.search(text[: match.start()]):
        # Pain has a first day and no last one. A treatment lasts until its last day.
        since = [e.days_ago for e in chart if e.is_condition and e.days_ago is not None]
        return days in asked or fits([*lengths, *since])
    return days in asked or fits([*lengths, *moments, *gaps])


def _days(match: re.Match) -> float:
    return int(match[1]) * _UNITS[match[2].lower()] + int(match[3] or 0)
