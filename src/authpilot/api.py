"""HTTP API."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from authpilot import __version__
from authpilot.agent.graph import AgentResult, PriorAuthAgent
from authpilot.codes import UnknownProcedureError
from authpilot.config import get_settings
from authpilot.fhir.record import PatientNotFoundError
from authpilot.rag.llm import LLMNotConfiguredError, LLMOutputError, LLMUnavailableError
from authpilot.rag.pipeline import RAGPipeline
from authpilot.schemas import CheckResult, PARequest, Retrieval
from authpilot.services import build_agent, build_cache, build_rag


class RequestText(BaseModel):
    text: str = Field(
        max_length=2000,
        examples=["Lumbar spine MRI (CPT 72148) for patient #1042, payer: UnitedHealthcare"],
    )


def create_app(rag: RAGPipeline | None = None, agent: PriorAuthAgent | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = get_settings()
        app.state.rag = rag or build_rag(settings)
        app.state.agent = agent or build_agent(settings, app.state.rag.retriever)
        if not agent:
            app.state.agent.cache = build_cache(settings, app.state.rag.retriever.index)
        yield

    app = FastAPI(
        title="AuthPilot",
        version=__version__,
        description="Cited prior-authorization answers. A person reviews every request.",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(request: Request) -> dict:
        chunks = request.app.state.rag.retriever.index.count()
        return {"status": "ok" if chunks else "empty_index", "chunks": chunks}

    @app.exception_handler(PatientNotFoundError)
    def no_patient(_: Request, error: PatientNotFoundError) -> JSONResponse:
        return JSONResponse(
            {"detail": f"No patient, or more than one, has the number {error}"}, 404
        )

    @app.exception_handler(UnknownProcedureError)
    def no_code(_: Request, error: UnknownProcedureError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, 422)

    @app.exception_handler(LLMNotConfiguredError)
    @app.exception_handler(LLMUnavailableError)
    def no_model(_: Request, error: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, 503)

    @app.exception_handler(LLMOutputError)
    def unusable_answer(_: Request, error: LLMOutputError) -> JSONResponse:
        return JSONResponse({"detail": f"The model gave an unusable answer: {error}"}, 502)

    # A plain function, so FastAPI runs it in a thread and a slow search blocks nobody.
    @app.post("/v1/search")
    def search(body: PARequest, request: Request) -> Retrieval:
        return request.app.state.rag.retrieve(body)

    @app.post("/v1/check")
    async def check(body: PARequest, request: Request) -> CheckResult:
        """Check a structured request."""
        return (await request.app.state.agent.run(body)).check

    @app.post("/v1/requests")
    async def draft(body: RequestText, request: Request) -> AgentResult:
        """Check a request written as a sentence, and draft it for a person to review.

        Nothing is submitted. If the text leaves out the payer or the procedure, the answer is a
        question.
        """
        return await request.app.state.agent.run(body.text)

    return app
