"""HTTP API."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from authpilot import __version__
from authpilot.config import get_settings
from authpilot.fhir.record import PatientNotFoundError
from authpilot.rag.llm import LLMNotConfiguredError, LLMOutputError
from authpilot.rag.pipeline import RAGPipeline, UnknownProcedureError
from authpilot.schemas import CheckResult, PARequest, Retrieval
from authpilot.services import build_rag


def create_app(rag: RAGPipeline | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.rag = rag or build_rag(get_settings())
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
        return JSONResponse({"detail": f"No patient {error}"}, 404)

    @app.exception_handler(UnknownProcedureError)
    def no_code(_: Request, error: UnknownProcedureError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, 422)

    # These are plain functions, so FastAPI runs them in a thread and a slow model call does not
    # block other requests.
    @app.post("/v1/search")
    def search(body: PARequest, request: Request) -> Retrieval:
        return request.app.state.rag.retrieve(body)

    @app.post("/v1/check")
    def check(body: PARequest, request: Request) -> CheckResult:
        try:
            return request.app.state.rag.check(body)
        except LLMNotConfiguredError as error:
            raise HTTPException(503, str(error)) from error
        except LLMOutputError as error:
            raise HTTPException(502, f"The model gave an unusable answer: {error}") from error

    return app
