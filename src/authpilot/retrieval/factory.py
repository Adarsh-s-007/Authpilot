"""Build the policy index from settings."""

from authpilot.config import Settings
from authpilot.retrieval.embed import FastEmbedEmbedder
from authpilot.retrieval.store import PolicyIndex, open_client


def open_index(settings: Settings) -> PolicyIndex:
    embedder = FastEmbedEmbedder(settings.embedding_model, settings.model_cache_dir)
    return PolicyIndex(open_client(settings), settings.collection, embedder)
