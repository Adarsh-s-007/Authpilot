"""Wire the pieces together from settings. Used by the CLI and the API."""

from authpilot.config import Settings
from authpilot.fhir.record import BundleRecordSource, HapiRecordSource, RecordSource
from authpilot.rag.baseline import BaselineRAG
from authpilot.rag.llm import ChatModel, LLMNotConfiguredError, OpenAICompatibleModel
from authpilot.retrieval.factory import open_index


class _UnconfiguredModel:
    """Lets search and retrieval evals run without a model. Asking for an answer fails clearly."""

    def __init__(self, error: LLMNotConfiguredError):
        self._error = error

    def generate(self, *_args, **_kwargs):
        raise self._error


def build_model(settings: Settings) -> ChatModel:
    try:
        return OpenAICompatibleModel(settings)
    except LLMNotConfiguredError as error:
        return _UnconfiguredModel(error)


def build_records(settings: Settings) -> RecordSource:
    if settings.fhir_base_url:
        return HapiRecordSource(settings.fhir_base_url)
    return BundleRecordSource(settings.patients_dir)


def build_rag(settings: Settings) -> BaselineRAG:
    return BaselineRAG(
        index=open_index(settings),
        model=build_model(settings),
        records=build_records(settings),
        top_k=settings.top_k,
    )
