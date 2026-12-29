"""Find the policy's criteria for a request and check each one against the chart.

The model points at policy statements and chart entries by number. Code turns the numbers into
quotes, citations and FHIR references, so none of those can be made up.
"""

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace

from authpilot.agent.compare import below_limit, excluded_by_age, shortfall, too_little
from authpilot.agent.explain import finished, from_the_chart, wrong_number
from authpilot.agent.prompts import (
    CHECK_DOCUMENT,
    CHECK_EXCLUSION,
    CHECK_POINTERS,
    CHECK_QUESTION,
    FIND_DENIALS,
    FIND_EXCLUSIONS,
    JUDGE_CRITERION,
    LABEL_STATEMENTS,
    NAME_SUBJECTS,
    PICK_SECTION,
    ExclusionCheck,
    Judgement,
    Label,
    denials_prompt,
    denials_schema,
    entry_labels,
    exclusions_prompt,
    exclusions_schema,
    judge_prompt,
    label_statements_prompt,
    labels_schema,
    only_labels_of,
    pick_section_prompt,
    section_schema,
    subjects_schema,
)
from authpilot.agent.statements import Asks, Statement, to_criteria
from authpilot.fhir.record import ChartEntry
from authpilot.rag.llm import ChatModel, Usage
from authpilot.schemas import CriterionResult, PARequest, PolicyCitation, Verdict

# A longer list names examples of one thing, such as symptoms, and is judged in one call.
MAX_PARTS = 3
_GUIDELINE_PROMPTS = {
    Asks.DOCUMENT: CHECK_DOCUMENT,
    Asks.YES: CHECK_QUESTION,
    Asks.NO: CHECK_QUESTION,
    Asks.POINTERS: CHECK_POINTERS,
}
_OPPOSITE = {Verdict.MET: Verdict.NOT_MET, Verdict.NOT_MET: Verdict.MET}
# "It does not mention a test" means that the test is missing, not that it was failed.
_NOT_MENTIONED = re.compile(
    r"\b(?:does|do|did) not (?:mention|include|contain|document|record)\b"
    r"|\bno (?:mention|record|entry|entries|documentation) of\b",
    re.I,
)
# The model refers to entries by label in its explanations, but staff never see the labels.
_LABEL = re.compile(
    r"\b(?:Entry )?\[?((?:patient|condition|procedure|medication|observation)-\d+)\b\]?", re.I
)


@dataclass
class CriteriaChecker:
    model: ChatModel

    def pick_section(
        self,
        request: PARequest,
        chart: Sequence[ChartEntry],
        sections: Sequence[Sequence[Statement]],
    ) -> tuple[Sequence[Statement] | None, Usage]:
        """The section whose criteria fit this patient and procedure best."""
        if len(sections) < 2:
            return next(iter(sections), None), Usage()
        pick = self.model.generate(
            PICK_SECTION,
            pick_section_prompt(request, chart, sections),
            section_schema(len(sections)),
        )
        return sections[pick.output.section - 1], pick.usage

    def select(
        self,
        request: PARequest,
        patient: str,
        conditions: Sequence[str],
        section: Sequence[Statement],
    ) -> tuple[list[Statement], Usage]:
        """The statements of a section that staff must check for this patient."""
        numbers = [s.number for p in section for s in (p, *p.children) if s.number]
        if not numbers:
            return [], Usage()
        about = (request, patient, conditions, section)
        first = self.model.generate(
            LABEL_STATEMENTS, label_statements_prompt(*about), labels_schema(numbers)
        )
        labels = {number: getattr(first.output, f"s{number}") for number in numbers}
        # The model often takes "is covered for patients with ..." for an introduction.
        for paragraph in section:
            if paragraph.is_indication and labels[paragraph.number] is Label.BACKGROUND:
                labels[paragraph.number] = Label.CRITERION
        chosen = [number for number, label in labels.items() if label is Label.CRITERION]
        if len(chosen) < 2:
            return to_criteria(section, chosen), first.usage
        second = self.model.generate(
            NAME_SUBJECTS, label_statements_prompt(*about, only=chosen), subjects_schema(chosen)
        )
        relevant = [
            number
            for number in chosen
            if getattr(second.output, f"s{number}").label is not Label.OTHER_CASE
        ]
        return to_criteria(section, relevant or chosen), first.usage + second.usage

    def exclusions(
        self,
        request: PARequest,
        chart: Sequence[ChartEntry],
        sections: Sequence[Sequence[Statement]],
    ) -> tuple[list[Statement], Usage]:
        """Rules elsewhere in the policy that may exclude this patient, for a closer look.

        Policies often list what they do not cover in a section of its own, such as an MRI for a
        patient with a metal aneurysm clip.
        """
        rules = {s.number: s for sec in sections for p in sec for s in (p, *p.children) if s.number}
        if not rules:
            return [], Usage()
        result = self.model.generate(
            FIND_EXCLUSIONS, exclusions_prompt(request, chart, sections), exclusions_schema(rules)
        )
        found = [rule for n, rule in rules.items() if getattr(result.output, f"s{n}").fits != "no"]
        return [replace(rule, is_aside=True) for rule in found], result.usage

    def disputed(self, chart: Sequence[ChartEntry]) -> tuple[dict[str, str], Usage]:
        """Treatments, visits and tests that a later note says never took place.

        The model quotes the denial. Code checks the quote and finds the entry that it denies.
        """
        result = self.model.generate(FIND_DENIALS, denials_prompt(chart), denials_schema(chart))
        labels = entry_labels(chart)
        found = {}
        for denial in result.output.denials:
            position = labels.index(denial.entry)
            note = chart[position]
            if not denial.words or _plain(denial.words) not in _plain(note.text):
                continue
            for entry in chart[1:position]:
                if entry.is_named_in(denial.words):
                    found[entry.reference] = (
                        f"{entry.reference} is on record, but {note.reference} says "
                        f'"{denial.words.strip()}".'
                    )
        return found, result.usage

    def judge(
        self,
        request: PARequest,
        criterion: Statement,
        chart: Sequence[ChartEntry],
        definitions: str = "",
        disputed: Mapping[str, str] | None = None,
    ) -> tuple[CriterionResult, bool, Usage]:
        """The result, whether the criterion applies to this patient, and the tokens used."""
        finding = self._evaluate(request, criterion, chart, definitions)
        doubts = [disputed[ref] for ref in finding.evidence if ref in (disputed or {})]
        if doubts and finding.verdict is not Verdict.MISSING_EVIDENCE:
            rationale = " ".join([*doubts, finding.rationale])
            finding = replace(finding, verdict=Verdict.MISSING_EVIDENCE, rationale=rationale)
        checked = CriterionResult(
            criterion=criterion.render(),
            verdict=finding.verdict,
            rationale=finding.rationale,
            citations=[PolicyCitation.of(criterion.chunk)],
            evidence=finding.evidence,
        )
        # "Once a syrinx is identified, ..." is for patients whose chart shows the syrinx.
        applies = not (criterion.is_conditional and finding.verdict is Verdict.MISSING_EVIDENCE)
        return checked, applies, finding.usage

    def _evaluate(
        self,
        request: PARequest,
        criterion: Statement,
        chart: Sequence[ChartEntry],
        definitions: str,
        lead_in: str = "",
    ) -> "_Finding":
        """Code combines lists and exceptions, and the model judges one simple claim at a time."""
        if criterion.asks:
            finding = self._ask(request, criterion, chart, "", "")
            if criterion.asks is Asks.NO:  # the model said whether the answer is yes
                opposite = _OPPOSITE.get(finding.verdict, finding.verdict)
                return replace(finding, verdict=opposite)
            return finding
        main, exception = criterion.without_exception()
        if exception:
            finding = self._ask(request, main, chart, "", lead_in)
            if finding.verdict is Verdict.MET:
                return finding
            excepted = self._ask(request, exception, chart, definitions, "")
            usage = finding.usage + excepted.usage
            if excepted.verdict is Verdict.MET:
                rationale = f"The policy's exception applies. {excepted.rationale}"
                return replace(excepted, rationale=rationale, usage=usage)
            return replace(finding, usage=usage)
        is_list = criterion.is_alternatives or criterion.needs_all
        if not is_list or not 2 <= len(criterion.children) <= MAX_PARTS:
            return self._ask(request, criterion, chart, definitions, lead_in)

        lead_in = f"{lead_in}{criterion.text}\n"

        def check(parts: Iterable[Statement]) -> Iterator[_Finding]:
            return (self._evaluate(request, part, chart, definitions, lead_in) for part in parts)

        if criterion.is_exclusion:  # one item that fits the patient is enough to exclude them
            return _all_of(check(criterion.children))
        return _any_of(_all_of(check(way)) for way in criterion.ways_to_meet)

    def _ask(
        self,
        request: PARequest,
        criterion: Statement,
        chart: Sequence[ChartEntry],
        definitions: str,
        lead_in: str,
    ) -> "_Finding":
        prompt = judge_prompt(request, criterion, chart, definitions, lead_in)
        system, schema = _GUIDELINE_PROMPTS.get(criterion.asks, JUDGE_CRITERION), Judgement
        if criterion.is_exclusion:
            system, schema = CHECK_EXCLUSION, ExclusionCheck
        result = self.model.generate(system, prompt, only_labels_of(chart, schema))
        verdict, rationale = result.output.verdict, finished(result.output.shows.strip())
        by_label = dict(zip(entry_labels(chart), chart, strict=True))
        cited = [by_label[label] for label in dict.fromkeys(result.output.entries)]
        says_not_mentioned = bool(_NOT_MENTIONED.search(rationale))
        sources = [lead_in, criterion.with_lead_in, *criterion.context, definitions]
        if wrong := wrong_number(rationale, sources, chart, request.date_of_service):
            rationale = (
                f"{from_the_chart(cited)} The model's own explanation is left out, because "
                f'"{wrong}" does not fit the chart.'
            ).strip()
        rationale = _LABEL.sub(
            lambda m: by_label[m[1].lower()].reference if m[1].lower() in by_label else m[0],
            rationale,
        )
        # The model finds the entries. Whether the numbers add up is not left to it.
        if criterion.asks is Asks.YES and (found := below_limit(criterion.text, cited)):
            verdict, reason, cited = found
            rationale = f"{reason} {rationale}"
        elif verdict is Verdict.MET:
            limits = criterion.text if criterion.children else criterion.with_lead_in
            check = excluded_by_age if criterion.is_exclusion else shortfall
            if criterion.asks:  # the pointers list many numbers, and no patient needs them all
                check = too_little if criterion.asks is Asks.YES else _nothing
            if found := check(limits, cited, chart):
                verdict, reason, proof = found
                rationale = f"{reason} {rationale}"
                cited = proof or cited
        elif verdict is Verdict.NOT_MET and says_not_mentioned:
            verdict = Verdict.MISSING_EVIDENCE
        if verdict is not Verdict.MISSING_EVIDENCE and not cited:
            verdict = Verdict.MISSING_EVIDENCE
            rationale = f"{rationale} No chart entry was cited, so this counts as missing evidence."
        return _Finding(verdict, rationale, [entry.reference for entry in cited], result.usage)


@dataclass(frozen=True)
class _Finding:
    verdict: Verdict
    rationale: str
    evidence: list[str]
    usage: Usage

    @property
    def is_attempt(self) -> bool:
        """The chart shows the right kind of thing, but it falls short."""
        return self.verdict is Verdict.NOT_MET and any(
            not reference.startswith("Patient/") for reference in self.evidence
        )


def _any_of(findings: Iterable[_Finding]) -> _Finding:
    """One alternative is enough, so stop at the first that is met.

    If none is met, an attempt that fell short, such as three weeks of treatment instead of four,
    says more than the alternatives that the chart does not mention.
    """
    seen = []
    for finding in findings:
        seen.append(finding)
        if finding.verdict is Verdict.MET:
            return replace(finding, usage=_total(seen))
    attempts = [finding for finding in seen if finding.is_attempt]
    if attempts:
        return replace(_merge(attempts, Verdict.NOT_MET), usage=_total(seen))
    is_open = any(finding.verdict is Verdict.MISSING_EVIDENCE for finding in seen)
    return _merge(seen, Verdict.MISSING_EVIDENCE if is_open else Verdict.NOT_MET)


def _all_of(findings: Iterable[_Finding]) -> _Finding:
    seen = list(findings)
    for verdict in (Verdict.NOT_MET, Verdict.MISSING_EVIDENCE):
        short = [finding for finding in seen if finding.verdict is verdict]
        if short:
            return replace(_merge(short, verdict), usage=_total(seen))
    return _merge(seen, Verdict.MET)


def _merge(findings: Sequence[_Finding], verdict: Verdict) -> _Finding:
    return _Finding(
        verdict=verdict,
        rationale=" ".join(finding.rationale for finding in findings),
        evidence=list(dict.fromkeys(ref for finding in findings for ref in finding.evidence)),
        usage=_total(findings),
    )


def _total(findings: Iterable[_Finding]) -> Usage:
    return sum((finding.usage for finding in findings), Usage())


def _nothing(*_) -> None:
    return None


def _plain(text: str) -> str:
    return re.sub(r"\W+", " ", text).strip().lower()
