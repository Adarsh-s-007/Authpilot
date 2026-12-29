"""Read the rule for one code from a row of the payer's prior-auth list.

UnitedHealthcare words its rules the same way throughout the list, so code reads them. That is
exact and instant. A 4B model given the same rows said that Ohio was one of the exempt states, and
it cannot see that a rule marked "*" covers only the codes printed with a star.

`Rule.unread` reports wording that limits a rule and matches no pattern here, so that a person sees
it. Cigna prints dates and marks instead of sentences, and `read_dates` reads those.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import StrEnum

from authpilot.ingest.chunk import CODE_PATTERN, DIAGNOSIS_PATTERN
from authpilot.ingest.dated_list import ACA_STARTS, BASIC_PLANS, BLANK, COMMENTS, ENDS, STARTS
from authpilot.schemas import Chunk


class About(StrEnum):
    AGE = "age"
    SITE = "site of service"
    STATE = "state"
    DIAGNOSIS = "diagnosis"  # named in words
    LISTED_DIAGNOSES = "listed diagnosis codes"
    COST = "cost"
    PURPOSE = "reason for the visit"


@dataclass(frozen=True)
class Condition:
    about: About
    quote: str
    exempts: bool = False  # True if the case is exempt, False if only this case is covered
    values: frozenset[str] = frozenset()  # the ages, sites, states or diagnosis it names


@dataclass
class Rule:
    row: Chunk
    statement: str  # the row's main rule, to quote
    conditions: list[Condition] = field(default_factory=list)
    regardless: list[str] = field(default_factory=list)  # services whose cost does not matter
    # Where the row sends everybody outside the state it names.
    defers_to: str | None = None
    unread: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Dates:
    """What a list with one row per code prints beside it."""

    starts: date
    ends: date | None
    aca_starts: date | None  # for plans from the insurance marketplace
    every_plan: bool  # False if the mark for the basic type of plan is missing
    delegated: bool  # another company handles the request for some employers
    comment: str


STATES = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
    "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "Florida": "FL", "Georgia": "GA",
    "Guam": "GU", "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA",
    "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
    "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH",
    "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY", "North Carolina": "NC",
    "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
    "Puerto Rico": "PR", "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD",
    "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virgin Islands": "VI",
    "Virginia": "VA", "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI",
    "Wyoming": "WY", "District of Columbia": "DC",
}  # fmt: skip

# Checked in this order: "outpatient hospital" must not be read as any outpatient setting.
SITES = (
    ("ambulatory surgery center", re.compile(r"ambulatory surg|surgery center|\bASC\b", re.I)),
    ("home", re.compile(r"\bhome\b", re.I)),
    ("outpatient hospital", re.compile(r"outpatient hospital|hospital outpatient", re.I)),
    ("office", re.compile(r"\boffice\b|\bclinic\b", re.I)),
    ("inpatient", re.compile(r"\binpatient\b", re.I)),
    ("outpatient", re.compile(r"\boutpatient\b", re.I)),
)
OUTPATIENT = frozenset({"ambulatory surgery center", "home", "outpatient hospital", "office"})
# CMS place-of-service codes 19 and 22 are off-campus and on-campus outpatient hospital.
_HOSPITAL_POS = re.compile(r"\bPOS 19 and 22 only\b")

_REQUIREMENT = re.compile(r"\brequire[sd]?\b|\bexcludes\b", re.I)
_MAIN_RULE = re.compile(r"^(?:Prior|Notification|Advance)\b.*\brequired\b", re.I)
# What happens after a request is made. It exempts nobody.
_NOT_A_LIMIT = re.compile(r"site of service will be reviewed|\bencouraged\b", re.I)
_EXEMPTS = re.compile(r"\bnot required\b|^no prior authorization|\bexcludes\b", re.I)
_LIMITS = re.compile(r"\bonly\b|\bexcept\b|\bunless\b|\bexcludes\b|\bnot required\b", re.I)
_AGE = re.compile(r"\bages? (\d+) and older", re.I)
_COST = re.compile(r"\bcost of more than \$", re.I)
_ANY_COST = re.compile(r"^(.+?) require prior authorization regardless of the cost", re.I)
_DIAGNOSIS_LIST = re.compile(
    r"following (?:combination of .*|ICD-10-CM )?(?:diagnosis )?codes|"
    r"with a diagnosis code [A-Z]\d|DX code is",
    re.I,
)
_NAMED_DIAGNOSIS = re.compile(
    r"\b(?:with|for)(?: an?)? (?!all |the |both )([\w ]{3,40}?) diagnosis\b(?! code)", re.I
)
_DEFERS = re.compile(r"For all other members see .+")
_ICD_LIST = re.compile(r"In combination with the following ICD-10-CM codes:?")
# A code for an ordinary visit does not say what the visit is for.
_VISIT = re.compile(r"99[234]\d\d")
_PURPOSE = re.compile(r"\bfor ([\w -]+ services)\b")
_SETTING = re.compile(
    r"(?:in|at|for)(?: an?| the)?(?: participating)? "
    r"((?:outpatient|inpatient|ASC\b|home\b)[\w ]*)",
    re.I,
)
_MARKED = re.compile(r"^(\*+) ?")
_SENTENCE_END = re.compile(r"(?<=[.;]) +(?=[A-Z*a])|(?<=older) (?=Excludes)|(?<=required) (?=Excl)")


def read_rule(row: Chunk, code: str) -> Rule:
    lines = row.text.split("\n")[1:]  # the first line is the row's heading
    printed = re.search(rf"\b{code}\b ?(\**)", "\n".join(lines))
    stars = printed[1] if printed else ""
    rule = Rule(row, statement="")
    if deferred := _DEFERS.search(row.text):
        rule.defers_to = deferred[0]
    for sentence in _sentences_about(lines, code, stars):
        if _NOT_A_LIMIT.search(sentence):
            continue
        if any_cost := _ANY_COST.search(sentence):
            rule.regardless.append(any_cost[1])
            continue
        found = list(_conditions(sentence))
        if _VISIT.fullmatch(code) and (purpose := _PURPOSE.search(sentence)):
            found.append(
                Condition(
                    About.PURPOSE,
                    sentence,
                    values=frozenset({purpose[1].removeprefix("all members for ")}),
                )
            )
        rule.conditions += [condition for condition in found if condition not in rule.conditions]
        if not rule.statement and _MAIN_RULE.search(sentence):
            rule.statement = sentence
        if not found and _LIMITS.search(sentence) and _REQUIREMENT.search(sentence):
            rule.unread.append(sentence)
    return rule


def read_dates(row: Chunk, code: str) -> Dates | None:
    """None if the row belongs to a list that states its rules in sentences."""
    printed = dict(line.split(": ", 1) for line in row.text.split("\n") if ": " in line)
    if STARTS not in printed:
        return None

    def day(name: str) -> date | None:
        return datetime.strptime(printed[name], "%m/%d/%Y").date() if name in printed else None

    return Dates(
        starts=day(STARTS),
        ends=day(ENDS),
        aca_starts=day(ACA_STARTS),
        every_plan=printed[BASIC_PLANS] != BLANK,
        delegated=bool(re.search(rf"\b{code}\*", row.text)),
        comment=printed.get(COMMENTS, ""),
    )


def exclusions(row: Chunk) -> list[str]:
    """What the row says it leaves out, such as "sleep studies performed in the home"."""
    return re.findall(r"\bExcludes ([^.\n]+)", row.text)


def sites_in(text: str) -> frozenset[str]:
    for name, pattern in SITES:
        if pattern.search(text):
            return OUTPATIENT if name == "outpatient" else frozenset({name})
    return frozenset()


def state_code(name: str) -> str:
    name = name.strip()
    return STATES.get(name.title(), name.upper())


def _sentences_about(lines: list[str], code: str, stars: str) -> Iterator[str]:
    """The sentences that apply to this code.

    A row can hold several groups of codes, each below its own line, and notes that cover only the
    codes with the same number of stars or the codes they name.
    """
    heading = None  # the line that introduces the current group of codes
    for line in lines:
        is_codes = _only_codes(line)
        if is_codes:
            if re.search(rf"\b{code}\b", line) and heading:
                yield from _split(heading)
            continue
        if listed := _ICD_LIST.search(line):
            yield listed[0]
            line = line[: listed.start()]
        marked = _MARKED.match(line)
        named = CODE_PATTERN.findall(line)
        if marked or named:
            if code in named or (marked and marked[1] == stars):
                yield from _split(line)
            continue
        if _introduces_codes(line):
            heading = line
            continue
        if not _REQUIREMENT.search(line):
            heading = None  # a subject such as "Neurostimulator" starts another group
            continue
        yield from _split(line)


def _introduces_codes(line: str) -> bool:
    about_diagnoses = re.search(r"following (?:combination|diagnosis)", line, re.I)
    follows = line.rstrip().endswith(":") and "following" in line and not about_diagnoses
    return follows or bool(_HOSPITAL_POS.search(line))


def _split(line: str) -> list[str]:
    line = re.sub(r"^\d (?=[A-Z])", "", line)  # the number of a footnote
    return [part.strip(" *") for part in _SENTENCE_END.split(line) if part.strip(" *")]


def _conditions(sentence: str) -> Iterator[Condition]:
    if _HOSPITAL_POS.search(sentence):
        yield Condition(About.SITE, sentence, values=frozenset({"outpatient hospital"}))
        return
    if _ICD_LIST.search(sentence):
        yield Condition(About.LISTED_DIAGNOSES, sentence)
        return
    if not _REQUIREMENT.search(sentence):
        return
    exempts = bool(_EXEMPTS.search(sentence))
    if age := _AGE.search(sentence):
        yield Condition(About.AGE, sentence, exempts, frozenset({age[1]}))
    if _COST.search(sentence):
        yield Condition(About.COST, sentence, exempts)
    if _DIAGNOSIS_LIST.search(sentence):
        yield Condition(About.LISTED_DIAGNOSES, sentence, exempts)
    elif diagnosis := _NAMED_DIAGNOSIS.search(sentence):
        yield Condition(About.DIAGNOSIS, sentence, exempts, frozenset({diagnosis[1]}))
    if states := [short for name, short in STATES.items() if re.search(rf"\b{name}\b", sentence)]:
        yield Condition(About.STATE, sentence, exempts, frozenset(states))
    elif setting := _SETTING.search(sentence):
        yield Condition(About.SITE, sentence, exempts, sites_in(setting[1]))


def _only_codes(line: str) -> bool:
    rest = DIAGNOSIS_PATTERN.sub("", CODE_PATTERN.sub("", line))
    return bool(line.strip()) and not re.search(r"[A-Za-z]", rest)
