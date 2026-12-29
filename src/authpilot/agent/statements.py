"""Number the statements of policy excerpts, so that a model can point at a criterion.

The model answers with numbers and this module supplies the policy's own words, so a criterion
cannot be invented or reworded. The policy's structure decides what counts as one criterion.
"""

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from enum import Enum, auto

from authpilot.schemas import Chunk

_ITEM = re.compile(r"^( *)- (.*)$")
_CONNECTOR = re.compile(r"(?:and|or|and/or)[ .;,]*", re.I)
_ENDS_WITH_OR = re.compile(r"\bor[ .;,]*$", re.I)
_ENDS_WITH_AND = re.compile(r"\band[ .;,]*$", re.I)
_JOINED = re.compile(r"[ ;,]*(?:\b(?:and|or|and/or))?[ ;,]*$", re.I)
_ALL = re.compile(r"\ball (?:of )?(?:the |these )?follow", re.I)
_ALTERNATIVES = re.compile(
    r"\b(?:one(?: or more)?|any(?: one)?|either|at least one) of (?:the |these )?follow"
    r"|\bexamples of what\b",
    re.I,
)
# These sections explain a procedure or its terms. They never say when it is covered.
_EXPLAINS = re.compile(r"(?:Item/Service Description|Definitions)\b")
# Licensed criteria that a policy only refers to. There is no text to check a chart against.
_PUBLISHED_ELSEWHERE = re.compile(r"\b(?:InterQual|MCG Care)", re.I)
_DATE = r"([A-Z][a-z]+ \d{1,2}, \d{4})"
_PERIOD = re.compile(rf"\bfrom {_DATE} (?:through|to|until) {_DATE}")
_EXCLUDES = re.compile(
    r"\bnon-?covered\b|\bnot (?:covered|reasonable|medically necessary)|\bunproven\b"
    r"|\bare excluded\b",
    re.I,
)
_FOR_A_CASE = re.compile(r"(?:When|If|Once)\b[^:]*(?:,|\bthen\b)")
_INDICATION = re.compile(r"[^.]*\b(?:is|are) (?:covered|reasonable and necessary) for\b")
# A line that only sends the reader elsewhere, says what a term means, or promises criteria.
_EXPLAINS_A_TERM = re.compile(
    r"(?:See|Refer to|Also, refer to)\b[^.]*\.?$"
    r"|After (?:the )?above criteria are met\b.*"
    r"|[A-Z]{2}\.[A-Z]{2}\.[\w.]+ v[\d.]+$"
    r"|[^.]*\b(?:in|under) certain circumstances\.?$"
    r"|[^,.:]{1,60} (?:is|are) (?:defined as|calculated)\b",
    re.I,
)
# A paragraph that introduces others, or speaks to somebody else than the clinic.
_NOT_FOR_STAFF = re.compile(
    r"[^|]*:$"
    r"|[^.]*\bas (?:defined|described|listed) below\b"
    r"|[^.]*\bcriteria\b[^.]*\blisted in Section [A-Z]\b"
    r"|.*\b(?:MACs?|Medicare Administrative Contractors?|principal investigator)\b",
    re.S,
)
# Limits for the time after the procedure starts.
_LATER = re.compile(
    r"No more than \d+ [\w -]+ may be\b|.*\b(?:must|should) be discontinued\b", re.S
)
# Lists that name what is covered, not when, that warn against a procedure in general, or that are
# about studies.
_NOT_CRITERIA = re.compile(
    r"Conditions that (?:would |may )?contraindicate\b"
    r"|.*\b(?:Each study must|review studies|research questions)\b"
    r"|The following\b[^.:]*\b(?:procedures|services|studies|tests|devices|items) are "
    r"(?:proven and |considered )?(?:medically necessary|covered)\b",
    re.I | re.S,
)
# "All other uses are not covered" only repeats that the covered uses are the only ones.
_ALL_OTHER = re.compile(r"\ball other\b", re.I)
_ORDER = re.compile(r"CPT\u00ae|\bwith(?:out)?(?: and with)? contrast\b", re.I)
_ORDERS_COLUMN = " | Advanced Diagnostic Imaging"
_AGE_GROUP = re.compile(
    r"\b(?:In|For) \w+ (?:aged )?(\d+) (?:to (\d+) years|years (?:or|and) older)"
)
_CHILDREN = re.compile(r"\bchildren\b[^.]{0,40}\b(?:younger|less) than (\d+) (month|year)s")
_UNLESS = re.compile(r"(.+?)\bunless (.+)", re.S)
# "patients who have A, have B, and have C" states three requirements.
_NEXT_HAVE = re.compile(r", (?:and )?(?=ha(?:ve|s) )")
# "MRI is medically necessary when A" asks for A. The MRI has not taken place yet.
_NECESSARY_WHEN = re.compile(r"[^.]*\b(?:is|are) medically necessary (?:when|if) ([^.]+)\.?")
_DEFINED_IN = re.compile(r"\bdefined in\b[^()]*\(([A-Z]{2,}-\d+(?:\.\d+)?)\)")


class Asks(Enum):
    """What a treatment guideline wants to know, if the statement comes from one."""

    DOCUMENT = auto()  # is this document in the chart?
    YES = auto()  # a question whose expected answer is yes
    NO = auto()
    POINTERS = auto()  # typical diagnoses and signs


_EXPECTED_ANSWER = re.compile(r" ?[–-]? ?(?:Yes|No)\b[^?]*$")


@dataclass
class Statement:
    text: str
    chunk: Chunk
    depth: int = 0  # 0 for a paragraph, 1 for a top-level list item, and so on
    parent: "Statement | None" = None
    children: list["Statement"] = field(default_factory=list)
    number: int | None = None  # set if a model may choose this statement
    bullet: str = ""  # the mark, if it is a bullet inside a table cell
    # From a section that says what is not covered. Reported only if it excludes the patient.
    is_aside: bool = False
    asks: Asks | None = None

    @property
    def context(self) -> list[str]:
        """The lead-ins that this statement sits under, outermost first."""
        node, found = self.parent, []
        while node:
            found.insert(0, node.text)
            node = node.parent
        return found

    @property
    def with_lead_in(self) -> str:
        """The text with its lead-in, because "the following for 4 weeks" limits each item."""
        return f"{self.parent.text}\n{self.render()}" if self.parent else self.render()

    @property
    def needs_all(self) -> bool:
        """Whether every item of the list is needed."""
        if self.names_procedures or not self.children:
            return False
        joined_by_and = any(_ENDS_WITH_AND.search(child.render()) for child in self.children[:-1])
        return bool(_ALL.search(self.text)) or (joined_by_and and not self.is_alternatives)

    @property
    def is_alternatives(self) -> bool:
        """Whether one item of the list is enough."""
        if self.names_procedures:
            return False
        # The connector follows the whole item, so it can stand at the end of a nested list.
        joined_by_or = any(_ENDS_WITH_OR.search(child.render()) for child in self.children[:-1])
        return bool(_ALTERNATIVES.search(self.text)) or (
            joined_by_or and not _ALL.search(self.text)
        )

    @property
    def names_procedures(self) -> bool:
        """Whether the items are what to order. Then only the lead-in is a criterion."""
        return sum(bool(_ORDER.search(i.text)) for i in self.children) * 2 > len(self.children)

    @property
    def ways_to_meet(self) -> "list[list[Statement]]":
        """The items by the ways to meet the list: "A; and B; or C" gives [[A, B], [C]]."""
        if _ALTERNATIVES.search(self.text):
            return [[child] for child in self.children]
        if self.needs_all:
            return [list(self.children)]
        ways: list[list[Statement]] = [[]]
        for child in self.children:
            ways[-1].append(child)
            if not _ENDS_WITH_AND.search(child.render()):
                ways.append([])
        return [way for way in ways if way]

    @property
    def defined_in(self) -> list[str]:
        """Sections that define a term of this criterion, such as "SP-1.2"."""
        return _DEFINED_IN.findall(self.render())

    @property
    def is_exclusion(self) -> bool:
        """Whether the statement says who is not covered, instead of who is."""
        return any(_EXCLUDES.search(text) for text in (self.text, *self.context))

    @property
    def is_indication(self) -> bool:
        """Whether the statement says which patients are covered."""
        return self.depth == 0 and bool(_INDICATION.match(self.text)) and not self.is_exclusion

    @property
    def is_conditional(self) -> bool:
        """Whether the statement starts with the case that it is for."""
        return bool(_FOR_A_CASE.match(self.text))

    @property
    def claim(self) -> str:
        """What the chart has to show, without the connector that joins it to the next item."""
        if self.asks in (Asks.YES, Asks.NO):
            return _EXPECTED_ANSWER.sub("", self.text)
        if self.asks:
            return self.render()
        if self.names_procedures:
            return self.text
        if self.is_indication and not self.children:
            covered = self.text[_INDICATION.match(self.text).end() :].split(".")[0]
            return f"The patient is one of those covered:{covered}"
        found = None if self.children else _NECESSARY_WHEN.fullmatch(self.text)
        return found[1] if found else _JOINED.sub("", self.render())

    def without_exception(self) -> "tuple[Statement, Statement | None]":
        """ "A unless B" as A and B. Each is easier to check than both together."""
        found = None if self.children else _UNLESS.fullmatch(self.text)
        if not found:
            return self, None
        return replace(self, text=found[1].rstrip(" ,;")), replace(self, text=found[2])

    def render(self, numbered: bool = False, depth: int = 0) -> str:
        mark = f"[s{self.number}] " if numbered and self.number else ("- " if depth else "")
        lines = [f"{'  ' * depth}{mark}{self.text}"]
        lines += [child.render(numbered, depth + 1) for child in self.children]
        return "\n".join(lines)


def read_exclusions(
    chunks: Iterable[Chunk], on: date, age: int | None = None
) -> list[list[Statement]]:
    """The sections of a policy that only say what is not covered."""
    found = []
    for section in read_sections(chunks, on, age):
        if only_excludes(section):
            found.append(section)
    return found


def only_excludes(section: Iterable[Statement]) -> bool:
    numbered = [s for p in section for s in (p, *p.children) if s.number]
    return bool(numbered) and all(statement.is_exclusion for statement in numbered)


def read_sections(
    chunks: Iterable[Chunk], on: date, age: int | None = None
) -> list[list[Statement]]:
    """The paragraphs of each policy section, with their lists below them, numbered for a model.

    A list whose items belong together gets one number. Otherwise each item gets its own.

    Text that states its own period, such as "from May 16, 2006 through August 13, 2007", is left
    out when the date of service is outside it. So is a list for an age group that the patient is
    not in.
    """
    sections: list[list[Statement]] = []
    number = 0
    for parts in _by_section(chunk for chunk in chunks if not _EXPLAINS.match(chunk.section)):
        found = [
            paragraph
            for paragraph in read_paragraphs(parts)
            if _applies(paragraph.text, on)
            and _covers_age(paragraph, age)
            and not _PUBLISHED_ELSEWHERE.search(paragraph.render())
            and not _says_nothing_about_patients(paragraph)
        ]
        if not found:
            continue
        sections.append(found)
        for paragraph in found:
            is_unit = (
                not paragraph.children
                or paragraph.is_alternatives
                or paragraph.needs_all
                or paragraph.names_procedures
            )
            for statement in [paragraph] if is_unit else paragraph.children:
                if not _says_nothing_about_patients(statement):
                    number += 1
                    statement.number = number
    return sections


def uses_licensed_criteria(chunks: Iterable[Chunk]) -> list[str]:
    """Titles of the policies that refer to criteria which AuthPilot cannot show or check."""
    titles = [c.policy.title for c in chunks if _PUBLISHED_ELSEWHERE.search(c.text)]
    return list(dict.fromkeys(titles))


def to_criteria(paragraphs: Iterable[Statement], numbers: Iterable[int]) -> list[Statement]:
    """Turn the numbers a model chose into criteria. A list that needs every item gives several."""
    wanted = set(numbers)
    criteria = [
        criterion
        for paragraph in paragraphs
        for statement in (paragraph, *paragraph.children)
        if statement.number in wanted
        for criterion in _split(statement)
    ]
    return list({_key(criterion): criterion for criterion in criteria}.values())


def _split(statement: Statement) -> Iterator[Statement]:
    """Each requirement on its own, if the list needs every item.

    Otherwise the statement stays whole: its items are alternatives, or explain it.
    """
    clauses = [] if statement.children else _NEXT_HAVE.split(statement.text)
    if len(clauses) > 2:
        clauses[0] = re.sub(r"^.*?\b(?=ha(?:ve|s) )", "", clauses[0], flags=re.S)
        for clause in clauses:
            yield replace(statement, text=clause.strip(" .,;"), depth=1, parent=statement)
        return
    if not statement.needs_all or statement.is_alternatives:
        yield statement
        return
    if _ENDS_WITH_AND.search(statement.text):  # the first item was printed without a bullet
        yield replace(statement, children=[])
    for child in statement.children:
        yield from _split(child)


def _key(statement: Statement) -> str:
    # Guidelines repeat a criterion on several pages, with small differences in punctuation.
    return re.sub(r"[^a-z0-9]", "", statement.render().lower())


def _by_section(chunks: Iterable[Chunk]) -> list[list[Chunk]]:
    """Chunks of one section in reading order. Sections keep the order of their best chunk."""
    sections: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        sections.setdefault(chunk.section_id, []).append(chunk)
    return [
        sorted(parts, key=lambda c: int(c.chunk_id.rsplit(".", 1)[1]))
        for parts in sections.values()
    ]


def read_paragraphs(chunks: list[Chunk]) -> list[Statement]:
    paragraphs: dict[str, Statement] = {}
    for chunk in chunks:
        path: list[Statement] = []  # the open paragraph and list items
        last: Statement | None = None
        for line in _without_orders(chunk.text.split("\n")[1:]):  # the first line is the heading
            # Neither a lone "or" nor a bullet inside a table cell starts a new statement.
            if last and _CONNECTOR.fullmatch(line.strip()):
                last.text += f" {line.strip()}"
                continue
            item = _ITEM.match(line)
            bullet = line[0] if last and line[:2] in ("\u00b7 ", "\u25e6 ") else ""
            if bullet:  # a list inside a table cell, where "\u25e6" is one level below "\u00b7"
                is_back = bullet == "\u00b7" and last.bullet == "\u25e6"
                step = -1 if is_back else 0 if bullet == last.bullet else 1
                depth, text = last.depth + step, line[2:]
            else:
                depth, text = (len(item[1]) // 2 + 1, item[2]) if item else (0, line)
            path = [statement for statement in path if statement.depth < depth]
            parent = path[-1] if path else None
            siblings = {s.text: s for s in parent.children} if parent else paragraphs
            last = siblings.get(text)  # a split section repeats its lead-ins
            if last is None:
                last = Statement(text, chunk, depth, parent, bullet=bullet)
                if parent:
                    parent.children.append(last)
                else:
                    paragraphs[text] = last
            path.append(last)
    return list(paragraphs.values())


def _without_orders(lines: list[str]) -> Iterator[str]:
    """Leave out the second column of red-flag tables. It says which scan to order, not when."""
    if not any(line.endswith(_ORDERS_COLUMN) for line in lines):
        yield from lines
        return
    in_orders = False
    for line in lines:
        in_orders = in_orders and line[:2] == "\u00b7 "
        if in_orders:
            continue
        findings, _, orders = line.partition(" | ")
        in_orders = orders.endswith(":")
        yield findings


def _says_nothing_about_patients(statement: Statement) -> bool:
    if statement.children:
        return bool(_NOT_CRITERIA.match(statement.text))
    if statement.is_exclusion and _ALL_OTHER.search(statement.text):
        return True
    is_paragraph = statement.depth == 0
    return bool(_EXPLAINS_A_TERM.match(statement.text) or _LATER.match(statement.text)) or (
        is_paragraph and bool(_NOT_FOR_STAFF.match(statement.text))
    )


def _covers_age(paragraph: Statement, age: int | None) -> bool:
    if age is None:
        return True
    limits = [
        int(n) / (12 if unit == "month" else 1) for n, unit in _CHILDREN.findall(paragraph.text)
    ]
    if limits and age >= max(limits) and "adult" not in paragraph.text.lower():
        return False
    group = _AGE_GROUP.match(paragraph.text) if paragraph.children else None
    if not group:
        return True
    return int(group[1]) <= age <= int(group[2] or 200)


def _applies(text: str, on: date) -> bool:
    period = _PERIOD.search(text)
    if not period:
        return True
    try:
        start, end = (datetime.strptime(day, "%B %d, %Y").date() for day in period.groups())
    except ValueError:
        return True
    return start <= on <= end
