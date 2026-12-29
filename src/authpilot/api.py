"""HTTP API. Every request is logged, and an answer that cannot be logged is not given."""

import asyncio
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from sqlalchemy import Engine

from authpilot import __version__
from authpilot.agent.graph import AgentResult, PriorAuthAgent
from authpilot.agent.intake import patient_numbers
from authpilot.cashless import CashlessDesk, Picked
from authpilot.codes import UnknownProcedureError
from authpilot.config import get_settings
from authpilot.fhir.record import PatientNotFoundError
from authpilot.ops import metrics
from authpilot.ops.access import NOBODY, AccessKeys, Budgets, Caller
from authpilot.ops.audit import AuditError, AuditLog, Entry
from authpilot.ops.database import open_database
from authpilot.ops.tracing import describe, span, start_tracing, trace_id
from authpilot.rag.llm import LLMNotConfiguredError, LLMOutputError, LLMUnavailableError
from authpilot.rag.pipeline import RAGPipeline
from authpilot.schemas import CheckResult, LineOfBusiness, PARequest, Retrieval
from authpilot.services import build_agent, build_cache, build_desk, build_rag


class RequestText(BaseModel):
    text: str = Field(
        max_length=2000,
        examples=["Lumbar spine MRI (CPT 72148) for patient #1042, payer: UnitedHealthcare"],
    )


class Plan(BaseModel):
    payer: str
    lob: LineOfBusiness = Field(description="`private` means only the cashless form, no policies")
    name: str
    aliases: list[str]


# The page for staff. The browser runs only our own files and talks only to this server.
_WEB = Path(__file__).with_name("web")
_PAGE = {"/": "index.html", "/app.js": "app.js", "/app.css": "app.css"}
_PAGE |= {
    f"/{file.parent.name}/{file.name}": f"{file.parent.name}/{file.name}"
    for kind in ("fonts/*.woff2", "images/*.webp")
    for file in _WEB.glob(kind)
}
# Windows does not know these types.
_TYPES = {".woff2": "font/woff2", ".webp": "image/webp"}
_ONLY_OURS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; "
        "img-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
}


class OverBudgetError(RuntimeError):
    pass


# What each failure means to the caller. The text of the error is the message.
STATUS = {
    UnknownProcedureError: 422,
    OverBudgetError: 429,
    LLMOutputError: 502,
    AuditError: 503,
    LLMNotConfiguredError: 503,
    LLMUnavailableError: 503,
}


def create_app(
    rag: RAGPipeline | None = None,
    agent: PriorAuthAgent | None = None,
    database: Engine | None = None,
    desk: CashlessDesk | None = None,
) -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        tracing = start_tracing(settings)
        engine = database or open_database(settings.audit_url)
        app.state.log = AuditLog(engine)
        app.state.keys = AccessKeys(engine)
        app.state.budgets = Budgets.load(settings.budgets_path)
        app.state.rag = rag or build_rag(settings)
        app.state.agent = agent or build_agent(settings, app.state.rag.retriever)
        app.state.desk = desk or build_desk(settings)
        if not agent:
            app.state.agent.cache = build_cache(settings, app.state.rag.retriever.index)
        yield
        if tracing:
            tracing.shutdown()  # sends what is still waiting

    app = FastAPI(
        title="AuthPilot",
        version=__version__,
        description="Cited prior-authorization answers. A person reviews every request.",
        lifespan=lifespan,
    )

    def find_caller(
        request: Request,
        given: Annotated[
            HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))
        ],
    ) -> Caller:
        caller = request.app.state.keys.find(given.credentials) if given else NOBODY
        if caller is None or (caller is NOBODY and settings.require_key):
            metrics.REQUESTS.labels(request.url.path.rsplit("/", 1)[-1], "refused").inc()
            raise HTTPException(401, "Send your access key as a bearer token")
        return caller

    def page(request: Request) -> FileResponse:
        file = _WEB / _PAGE[request.url.path]
        return FileResponse(file, media_type=_TYPES.get(file.suffix), headers=_ONLY_OURS)

    for path in _PAGE:
        app.add_api_route(path, page, include_in_schema=False)

    @app.get("/v1/payers")
    def payers(request: Request) -> list[Plan]:
        """The plans that AuthPilot has policies for, and the insurers with the cashless form."""
        known = request.app.state.agent.payers
        return [Plan(**dict(plan)) for plan in [*known.payers, *known.cashless]]

    @app.get("/health")
    def health(request: Request) -> dict:
        chunks = request.app.state.rag.retriever.index.count()
        return {"status": "ok" if chunks else "empty_index", "chunks": chunks}

    @app.get("/metrics", include_in_schema=False)
    def read_metrics(request: Request) -> Response:
        state = request.app.state
        metrics.look_at_stores(state.rag.retriever.index.count, state.log.last_index_run)
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.exception_handler(PatientNotFoundError)
    def no_patient(_: Request, error: PatientNotFoundError) -> JSONResponse:
        return JSONResponse(
            {"detail": f"No patient, or more than one, has the number {error}"}, 404
        )

    for kind, status in STATUS.items():
        app.add_exception_handler(kind, _failure(status))

    # Plain functions, so FastAPI runs each in a thread and a slow search or database blocks nobody.
    @app.post("/v1/search")
    def search(
        body: PARequest, request: Request, caller: Annotated[Caller, Depends(find_caller)]
    ) -> Retrieval:
        with _logged(request, caller, "search") as entry:
            entry.about(body)
            found = request.app.state.rag.retrieve(body)
            entry.searched(body, found)
        return found

    @app.post("/v1/check")
    def check(
        body: PARequest, request: Request, caller: Annotated[Caller, Depends(find_caller)]
    ) -> CheckResult:
        """Check a structured request."""
        if body.lob is LineOfBusiness.PRIVATE:
            raise HTTPException(422, "No policies to check. Use /v1/requests for the form")
        return _run(request, caller, "check", body).check

    @app.post("/v1/requests")
    def draft(
        body: RequestText | PARequest,
        request: Request,
        caller: Annotated[Caller, Depends(find_caller)],
    ) -> AgentResult:
        """Check a request, as a sentence or a form, and draft it for a person to review.

        For a private insurer in India, the answer is the cashless form, filled in from the chart.

        Nothing is submitted. If the text leaves out the payer or the procedure, the answer is a
        question.
        """
        return _run(request, caller, "requests", getattr(body, "text", body))

    return app


def _failure(status: int) -> Callable[[Request, Exception], JSONResponse]:
    def answer(_: Request, error: Exception) -> JSONResponse:
        unusable = "The model gave an unusable answer: " if status == 502 else ""
        return JSONResponse({"detail": f"{unusable}{error}"}, status)

    return answer


def _run(request: Request, caller: Caller, route: str, question: PARequest | str) -> AgentResult:
    state = request.app.state
    with _logged(request, caller, route) as entry:
        if isinstance(question, PARequest):
            entry.about(question)
        elif len(numbers := patient_numbers(question)) == 1:
            [entry.patient_id] = numbers
        limit = state.budgets.of(caller.team)
        if limit is not None and state.log.tokens_today(caller.team) >= limit:
            raise OverBudgetError(
                f"The team {caller.team!r} has used its {limit:,} model tokens for today (UTC)."
            )
        result = asyncio.run(state.agent.run(question))
        if result.check:
            entry.answer(result.check)
        elif result.picked:
            _log_form(entry, result.picked)
            form = state.desk.fill(result.picked)
            result = result.model_copy(update={"cashless": form})
        else:
            entry.outcome = "question"
    if result.check:
        metrics.checked(result.check)
    return result


def _log_form(entry: Entry, picked: Picked) -> None:
    """That a form was made, for whom and with which model, but nothing that is in it."""
    entry.about(picked.request)
    entry.outcome, entry.model = "form", picked.model
    entry.tokens = sum(c.input_tokens + c.output_tokens for c in picked.calls if not c.cached)


@contextmanager
def _logged(request: Request, caller: Caller, route: str) -> Iterator[Entry]:
    """Time, trace, count and log a request, also if it fails."""
    entry = Entry(caller.user, caller.team, route)
    started = time.perf_counter()
    with metrics.IN_PROGRESS.track_inprogress(), span(f"POST /v1/{route}") as current:
        entry.trace_id = trace_id()
        try:
            yield entry
        except Exception as error:
            entry.outcome = type(error).__name__
            raise
        finally:
            entry.seconds = round(time.perf_counter() - started, 3)
            try:
                request.app.state.log.record(entry)
            except AuditError:
                entry.outcome = AuditError.__name__
                raise
            finally:
                metrics.REQUESTS.labels(route, entry.outcome).inc()
                describe(
                    current,
                    team=entry.team,
                    payer=entry.payer,
                    code=entry.code,
                    outcome=entry.outcome,
                    requirement=entry.requirement,
                    from_cache=entry.from_cache,
                )
    metrics.REQUEST_SECONDS.labels(_kind(entry)).observe(entry.seconds)


def _kind(entry: Entry) -> str:
    if entry.route == "search":
        return "search"
    if entry.outcome in ("question", "form"):
        return entry.outcome
    if entry.from_cache:
        return "cached"
    return "full_check" if entry.patient_id else "lookup"
