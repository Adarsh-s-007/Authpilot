"""Build the policy index and the retriever from settings."""

from authpilot.config import Chunking, Settings
from authpilot.retrieval.embed import BM25Encoder, CrossEncoderReranker, FastEmbedEmbedder
from authpilot.retrieval.retriever import Retriever
from authpilot.retrieval.rewrite import Glossary
from authpilot.retrieval.store import PolicyIndex, open_client


def open_index(
    settings: Settings, chunking: Chunking = Chunking.SECTIONS, client=None
) -> PolicyIndex:
    return PolicyIndex(
        client or open_client(settings),
        f"{settings.collection}__{chunking}",
        FastEmbedEmbedder(settings.embedding_model, settings.model_cache_dir),
        BM25Encoder(settings.model_cache_dir),
    )


def build_retriever(settings: Settings) -> Retriever:
    return Retriever(
        index=open_index(settings),
        reranker=CrossEncoderReranker(
            settings.reranker_model, settings.model_cache_dir, settings.reranker_threads
        ),
        glossary=Glossary.load(settings.glossary_path),
        top_k=settings.top_k,
    )
