"""The agent: a fixed plan that reads, checks and drafts, and stops for a person.

    read the request -> read the chart -> read the payer's list -> is authorization required?
        -> search the policies -> find the criteria -> check each criterion -> draft the request

The chart comes before the search because the diagnosis helps to find the right section. A question
without a patient ends after the payer's list. Private insurers in India publish no criteria, but
share one form for a cashless stay. For them the plan is shorter:

    read the request -> read the chart -> pick the entries for the form

Data comes only through the MCP servers. There is no step or tool that submits anything.
"""

import asyncio
import operator
from dataclasses import dataclass
from datetime import date
from typing import Annotated, NamedTuple, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from authpilot.agent.criteria import CriteriaChecker
from authpilot.agent.form import pick_entries
from authpilot.agent.guideline import guideline_criteria
from authpilot.agent.intake import Intake, codes_in, patient_numbers, read_request
from authpilot.agent.requirement import Facts, RequirementChecker
from authpilot.agent.rules import sites_in
from authpilot.agent.statements import (
    Statement,
    only_excludes,
    read_exclusions,
    read_sections,
    uses_licensed_criteria,
)
from authpilot.cache import Question, SemanticCache
from authpilot.cashless import CashlessForm, Picked, without_sensitive
from authpilot.codes import UnknownProcedureError
from authpilot.drafting import RequestDraft
from authpilot.fhir.record import PatientNotFoundError, PatientRecord, reference_of
from authpilot.guardrails.injection import WARNING, was_screened
from authpilot.ops import metrics
from authpilot.ops.tracing import traced
from authpilot.payers import Payer, PayerDirectory
from authpilot.rag.llm import ChatModel, Usage
from authpilot.schemas import (
    CheckResult,
    CriterionResult,
    DocKind,
    LineOfBusiness,
    PARequest,
    RequirementAnswer,
    RequirementStatus,
    Retrieval,
    Verdict,
)
from authpilot.tools.client import Toolbox
from authpilot.tools.servers import Chart, CleanText, CodeAnswer, PolicyText

NEEDS_REQUEST = (RequirementStatus.REQUIRED, RequirementStatus.CONDITIONAL)


class AgentResult(BaseModel):
    """A question for the person, an answer with a draft if one is needed, or a cashless form."""

    question: str | None = None
    check: CheckResult | None = None
    draft: RequestDraft | None = Field(
        default=None, description="Only when authorization is, or may be, required"
    )
    cashless: CashlessForm | None = Field(
        default=None, description="For a private insurer in India, instead of a check"
    )
    # What the form is made from. The last step fills it in, where no model reads it.
    picked: Picked | None = Field(default=None, exclude=True)


class Checked(NamedTuple):
    position: int
    result: CriterionResult
    applies: bool


class State(TypedDict, total=False):
    text: str
    cleaned: str  # the text without identifiers
    question: str
    request: PARequest
    dated: bool
    record: PatientRecord | None
    picked: Picked
    retrieval: Retrieval
    requirement: RequirementAnswer
    criteria: list[Statement]
    disputed: dict[str, str]
    # Criteria are checked in parallel, so each result carries its position.
    results: Annotated[list[Checked], operator.add]
    draft: RequestDraft
    warnings: Annotated[list[str], operator.add]
    usage: Annotated[Usage, operator.add]


class CriterionTask(TypedDict):
    position: int
    criterion: Statement
    request: PARequest
    record: PatientRecord
    disputed: dict[str, str]


@dataclass
class PriorAuthAgent:
    tools: Toolbox
    model: ChatModel
    payers: PayerDirectory
    model_name: str = "unknown"
    cache: SemanticCache | None = None

    def __post_init__(self):
        self._requirement = RequirementChecker(self.model)
        self._criteria = CriteriaChecker(self.model)
        self._graph = self._build()

    def check(self, request: PARequest) -> CheckResult:
        """Check a structured request."""
        return asyncio.run(self.run(request)).check

    async def run(self, request: PARequest | str) -> AgentResult:
        """Check a structured request or a sentence, and draft the request if one is needed."""
        if isinstance(request, str):
            start = {"text": request, "cleaned": await self._clean(request)}
        else:
            start = {"request": request}
        question = self._cacheable(**start) if self.cache else None
        if question:
            answer = await asyncio.to_thread(self.cache.find, question)
            metrics.ANSWER_CACHE.labels("hit" if answer else "miss").inc()
            if answer:
                return AgentResult(check=answer)
        state = await self._graph.ainvoke(start)
        if back := state.get("question"):
            return AgentResult(question=back)
        if picked := state.get("picked"):
            return AgentResult(picked=picked)
        check = self._result(state)
        if question:
            await asyncio.to_thread(self.cache.store, question, check)
        return AgentResult(check=check, draft=state.get("draft"))

    def read(self, text: str) -> Intake:
        """Only the first step: what a message asks for."""
        cleaned = asyncio.run(self._clean(text))
        return read_request(text, cleaned, self.payers, self.model, date.today())

    async def _clean(self, text: str) -> str:
        """The message without identifiers. Only this version goes to a model or the cache."""
        numbers = patient_numbers(text)
        cleaned = await self.tools.call(
            "fhir",
            "hide_identifiers",
            CleanText,
            message=text,
            patient_id=next(iter(numbers)) if len(numbers) == 1 else None,
        )
        return cleaned.text

    def _cacheable(
        self, request: PARequest | None = None, text: str = "", cleaned: str = ""
    ) -> Question | None:
        """A question about one code and no patient. Its answer can be used again."""
        if request:
            if request.patient_id or not request.code:
                return None
            words = f"{request.procedure}, {request.site_of_service or ''}, {request.state or ''}"
            day = request.date_of_service
            return Question(request.payer, request.lob, request.code, day, words, kind="form")
        payer, codes = self.payers.find(text), codes_in(text)
        if patient_numbers(text) or not isinstance(payer, Payer) or len(codes) != 1:
            return None
        return Question(payer.payer, payer.lob, codes[0], date.today(), cleaned)

    def _build(self):
        graph = StateGraph(State)
        for name, step in (
            ("read_request", self._read_request),
            ("resolve_code", self._resolve_code),
            ("read_chart", self._read_chart),
            ("read_list", self._read_list),
            ("check_requirement", self._check_requirement),
            ("search_policies", self._search_policies),
            ("find_criteria", self._find_criteria),
            ("check_criterion", self._check_criterion),
            ("draft_request", self._draft_request),
            ("pick_entries", self._pick_entries),
        ):
            graph.add_node(name, traced(name, step))
        graph.add_conditional_edges(
            START,
            lambda state: "read_request" if "text" in state else _second_step(state),
            ["read_request", "resolve_code", "read_chart"],
        )
        graph.add_conditional_edges(
            "read_request",
            lambda state: END if state.get("question") else _second_step(state),
            ["resolve_code", "read_chart", END],
        )
        graph.add_edge("resolve_code", "read_chart")
        graph.add_conditional_edges(
            "read_chart",
            lambda state: "pick_entries" if _is_private(state) else "read_list",
            ["pick_entries", "read_list"],
        )
        graph.add_edge("pick_entries", END)
        graph.add_edge("read_list", "check_requirement")
        graph.add_conditional_edges(
            "check_requirement",
            lambda state: "search_policies" if _has_criteria_to_check(state) else END,
            ["search_policies", END],
        )
        graph.add_edge("search_policies", "find_criteria")
        graph.add_conditional_edges(
            "find_criteria", _fan_out, ["check_criterion", "draft_request", END]
        )
        graph.add_conditional_edges("check_criterion", _after_criteria, ["draft_request", END])
        graph.add_edge("draft_request", END)
        return graph.compile()

    async def _read_request(self, state: State) -> State:
        intake = await asyncio.to_thread(
            read_request, state["text"], state["cleaned"], self.payers, self.model, date.today()
        )
        if intake.question:
            return {"question": intake.question, "usage": intake.usage}
        return {
            "request": intake.request,
            "dated": intake.dated,
            "warnings": intake.warnings,
            "usage": intake.usage,
        }

    async def _resolve_code(self, state: State) -> State:
        request = state["request"]
        if request.code:
            return {}
        found = await self.tools.call(
            "code-lookup", "find_code", CodeAnswer, procedure=request.procedure, payer=request.payer
        )
        if not found.info:
            raise UnknownProcedureError(request.procedure, request.payer)
        return {
            "request": request.model_copy(update={"code": found.info.code}),
            "warnings": [f"Code {found.info.code} was taken from the procedure name. Confirm it."],
        }

    async def _read_chart(self, state: State) -> State:
        request = state["request"]
        if not request.patient_id:
            return {"record": None}
        chart = await self.tools.call(
            "fhir",
            "get_chart",
            Chart,
            patient_id=request.patient_id,
            as_of=request.date_of_service,
        )
        if chart.patient is None:
            raise PatientNotFoundError(request.patient_id)
        changed = [reference_of(r) for r in chart.resources if was_screened(r)]
        return {
            "record": chart.to_record(),
            "warnings": [WARNING.format(where=reference) for reference in changed],
        }

    async def _pick_entries(self, state: State) -> State:
        request, record = state["request"], state["record"]
        if not record:
            return {"question": "Which patient is it? The form is filled in from the chart."}
        chart = without_sensitive(record).entries(request.date_of_service)
        picked, notes, usage = await asyncio.to_thread(
            pick_entries, self.model, request.procedure, chart
        )
        insurer = self.payers.name_of(request)
        note = f"AuthPilot does not know the rules of {insurer}, so it cannot say what they pay."
        return {
            "picked": Picked(
                request=request,
                insurer=insurer,
                admission=request.date_of_service if state.get("dated", True) else None,
                **picked,
                warnings=[*state["warnings"], *notes, note],
                model=self.model_name,
                calls=[*state["usage"].calls, *usage.calls],
            )
        }

    async def _read_list(self, state: State) -> State:
        return {"retrieval": await self._search("read_list", state)}

    async def _search_policies(self, state: State) -> State:
        rows = state["retrieval"]
        chart = state["record"].entries(state["request"].date_of_service)
        # What the chart takes back does not depend on the policies, so the model can read on.
        found, (disputed, usage) = await asyncio.gather(
            self._search("search_policy", state),
            asyncio.to_thread(self._criteria.disputed, chart),
        )
        return {
            "retrieval": rows.model_copy(update={"results": rows.results + found.results}),
            "disputed": disputed,
            "usage": usage,
        }

    async def _search(self, tool: str, state: State) -> Retrieval:
        record = state["record"]
        return await self.tools.call(
            "policy-search",
            tool,
            Retrieval,
            request=state["request"],
            diagnoses=record.diagnoses if record else None,
        )

    async def _check_requirement(self, state: State) -> State:
        request, record = state["request"], state["record"]
        facts = Facts(site=request.site_of_service, state=request.state)
        if record:
            facts.age = record.age(request.date_of_service)
            facts.conditions = record.conditions
        answer, notes, usage = await asyncio.to_thread(
            self._requirement.check, request, facts, state["retrieval"]
        )
        return {"requirement": answer, "warnings": notes, "usage": usage}

    async def _find_criteria(self, state: State) -> State:
        request, record = state["request"], state["record"]
        on = request.date_of_service
        age, chart = record.age(on), record.entries(on)
        excerpts = [
            item.chunk
            for item in state["retrieval"].results
            if item.chunk.policy.kind is not DocKind.PA_LIST
        ]
        if not excerpts:
            payer = self.payers.name_of(request)
            return {
                "criteria": [],
                "warnings": [
                    f"AuthPilot has no coverage policies of {payer} for this, only its list. "
                    "Look up the criteria yourself."
                ],
            }
        if excerpts[0].policy.kind is DocKind.TREATMENT_GUIDELINE:
            changed = {c.policy.title: c for c in excerpts if was_screened(c.text)}
            return {
                "criteria": guideline_criteria(excerpts, request.code),
                "warnings": [
                    *(WARNING.format(where=title) for title in changed),
                    *state["disputed"].values(),
                ],
            }
        sections, licensed = read_sections(excerpts, on, age), uses_licensed_criteria(excerpts)
        if licensed:  # what is left of such a policy often only says what it does not cover
            sections = [section for section in sections if not only_excludes(section)]
        picked, usage = await asyncio.to_thread(
            self._criteria.pick_section, request, chart, sections
        )
        # Search returns parts of long sections. The rest of the policy may hold more criteria.
        source = picked[0].chunk if picked else excerpts[0]
        policy = await self.tools.call(
            "policy-search", "get_policy", PolicyText, doc_id=source.policy.doc_id, on=on
        )
        section = []
        changed = {c.policy.title: c for c in policy.chunks if was_screened(c.text)}
        notes = [WARNING.format(where=title) for title in changed]
        others = policy.chunks
        if picked:
            whole = [chunk for chunk in policy.chunks if chunk.section_id == source.section_id]
            others = [chunk for chunk in policy.chunks if chunk.section_id != source.section_id]
            [section] = read_sections(whole, on, age)
        patient, conditions = record.describe_patient(on), record.conditions
        # Questions that do not need each other's answer are asked at the same time.
        (criteria, used), (excluding, more) = await asyncio.gather(
            asyncio.to_thread(self._criteria.select, request, patient, conditions, section),
            asyncio.to_thread(
                self._criteria.exclusions, request, chart, read_exclusions(others, on, age)
            ),
        )
        usage += used + more
        if not criteria:
            notes += [
                f"{title} refers to InterQual or MCG criteria. They are licensed, so AuthPilot "
                "cannot check them. Check them yourself."
                for title in licensed
            ]
        criteria += excluding
        if not criteria:
            return {"criteria": [], "warnings": notes, "usage": usage}
        return {
            "criteria": criteria,
            "warnings": [*notes, *state["disputed"].values()],
            "usage": usage,
        }

    async def _check_criterion(self, task: CriterionTask) -> State:
        request, criterion = task["request"], task["criterion"]
        on = request.date_of_service
        definitions = []
        for section in criterion.defined_in:
            found = await self.tools.call(
                "policy-search",
                "get_section",
                PolicyText,
                doc_id=criterion.chunk.policy.doc_id,
                on=on,
                section=section,
            )
            definitions += [chunk.text for chunk in found.chunks]
        result, applies, usage = await asyncio.to_thread(
            self._criteria.judge,
            request,
            criterion,
            task["record"].entries(on),
            "\n\n".join(definitions),
            task["disputed"],
        )
        if criterion.is_aside and result.verdict is not Verdict.NOT_MET:
            return {"usage": usage}
        return {"results": [Checked(task["position"], result, applies)], "usage": usage}

    async def _draft_request(self, state: State) -> State:
        request = state["request"]
        code = await self.tools.call("code-lookup", "describe_code", CodeAnswer, code=request.code)
        sites = sites_in(request.site_of_service or "")
        draft = await self.tools.call(
            "request-drafter",
            "draft",
            RequestDraft,
            check=self._result(state),
            chart=Chart.of(state["record"]),
            code=code.info,
            payer_name=self.payers.name_of(request),
            site=next(iter(sites)) if len(sites) == 1 else None,
        )
        return {"draft": draft}

    def _result(self, state: State) -> CheckResult:
        in_order = sorted(state["results"], key=lambda checked: checked.position)
        # A policy can cover several conditions. If none is this patient's, staff must see that.
        relevant = [checked for checked in in_order if checked.applies] or in_order
        return CheckResult(
            request=state["request"],
            requirement=state["requirement"],
            criteria=[checked.result for checked in relevant],
            retrieved=[item.chunk.chunk_id for item in state["retrieval"].results],
            facts=state["retrieval"].facts,
            warnings=state["warnings"],
            model=self.model_name,
            input_tokens=state["usage"].input_tokens,
            output_tokens=state["usage"].output_tokens,
            calls=list(state["usage"].calls),
        )


def _is_private(state: State) -> bool:
    return state["request"].lob is LineOfBusiness.PRIVATE


def _second_step(state: State) -> str:
    return "read_chart" if _is_private(state) else "resolve_code"  # that form needs no code


def _has_criteria_to_check(state: State) -> bool:
    is_settled = state["requirement"].status is RequirementStatus.NOT_REQUIRED
    return bool(state["record"]) and not is_settled


def _fan_out(state: State) -> list[Send] | str:
    if not state["criteria"]:
        return _after_criteria(state)
    return [
        Send(
            "check_criterion",
            CriterionTask(
                position=position,
                criterion=criterion,
                request=state["request"],
                record=state["record"],
                disputed=state["disputed"],
            ),
        )
        for position, criterion in enumerate(state["criteria"])
    ]


def _after_criteria(state: State) -> str:
    return "draft_request" if state["requirement"].status in NEEDS_REQUEST else END
