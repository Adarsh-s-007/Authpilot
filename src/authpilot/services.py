"""Wire the pieces together from settings. Used by the CLI and the API."""

from importlib.metadata import version

from mcp.server.mcpserver import MCPServer
from redis import Redis

from authpilot.agent.graph import PriorAuthAgent
from authpilot.cache import SemanticCache
from authpilot.cashless import CashlessDesk, FormSpec
from authpilot.codes import CodeBook, load_hcpcs
from authpilot.config import Settings
from authpilot.fhir.record import BundleRecordSource, HapiRecordSource, RecordSource
from authpilot.guardrails.redaction import RedactedRecords, Redactor
from authpilot.payers import PayerDirectory
from authpilot.rag.llm import ChatModel, LLMNotConfiguredError, OpenAICompatibleModel
from authpilot.rag.pipeline import RAGPipeline
from authpilot.retrieval.factory import build_retriever
from authpilot.retrieval.retriever import Retriever
from authpilot.retrieval.rewrite import Glossary
from authpilot.retrieval.store import PolicyIndex, Scope
from authpilot.routing import RoutedModel, Tier, load_routes
from authpilot.tools.client import Toolbox
from authpilot.tools.servers import (
    code_lookup_server,
    fhir_server,
    policy_search_server,
    request_drafter_server,
)

SERVERS = ("fhir", "policy-search", "code-lookup", "request-drafter")


class _UnconfiguredModel:
    """Lets search and retrieval evals run without a model. Asking for an answer fails clearly."""

    def __init__(self, error: LLMNotConfiguredError):
        self._error = error

    def generate(self, *_args, **_kwargs):
        raise self._error


def build_model(settings: Settings) -> ChatModel:
    try:
        model = OpenAICompatibleModel(settings)
    except LLMNotConfiguredError as error:
        return _UnconfiguredModel(error)
    if not settings.llm_large_model:
        return model
    large = OpenAICompatibleModel(settings, settings.llm_large_model)
    return RoutedModel({Tier.SMALL: model, Tier.LARGE: large}, load_routes(settings.routing_path))


def _open_charts(settings: Settings) -> RecordSource:
    if settings.fhir_base_url:
        return HapiRecordSource(settings.fhir_base_url)
    return BundleRecordSource(settings.patients_dir)


def build_records(settings: Settings) -> RecordSource:
    return RedactedRecords(_open_charts(settings), Redactor())


def build_desk(settings: Settings) -> CashlessDesk:
    """Reads the charts with the identifiers, so nothing that it returns may go to a model."""
    return CashlessDesk(_open_charts(settings), FormSpec.load(settings.cashless_path))


def build_rag(settings: Settings) -> RAGPipeline:
    return RAGPipeline(build_retriever(settings), build_model(settings), build_records(settings))


def build_server(name: str, settings: Settings) -> MCPServer:
    """One MCP server, with only what it needs."""
    match name:
        case "fhir":
            return fhir_server(build_records(settings))
        case "policy-search":
            return policy_search_server(build_retriever(settings))
        case "code-lookup":
            codes = CodeBook(Glossary.load(settings.glossary_path), load_hcpcs(settings.hcpcs_path))
            return code_lookup_server(codes)
        case "request-drafter":
            return request_drafter_server()
    raise ValueError(f"No MCP server is called {name!r}. Choose one of: {', '.join(SERVERS)}.")


def build_agent(
    settings: Settings, retriever: Retriever | None = None, model: ChatModel | None = None
) -> PriorAuthAgent:
    """`retriever` shares an open index, because the embedded Qdrant allows one client."""
    servers = {name: build_server(name, settings) for name in SERVERS if name != "policy-search"}
    servers["policy-search"] = policy_search_server(retriever or build_retriever(settings))
    return PriorAuthAgent(
        tools=Toolbox(servers),
        model=model or build_model(settings),
        payers=PayerDirectory.load(settings.payers_path),
        model_name=settings.llm_model or "none",
    )


def build_cache(settings: Settings, index: PolicyIndex) -> SemanticCache | None:
    """For the API only. Evals must not score an answer that was kept from an earlier run."""
    if not settings.redis_url:
        return None
    routes = settings.routing_path.read_text(encoding="utf-8")
    return SemanticCache(
        # A slow cache is worse than none.
        redis=Redis.from_url(settings.redis_url, socket_timeout=1, socket_connect_timeout=1),
        embedder=index.embedder,
        policies=lambda payer, lob, day: index.fingerprint(Scope(payer, lob, day)),
        models=f"{version('authpilot')} {settings.llm_model} {settings.llm_large_model} {routes}",
    )
