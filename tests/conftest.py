"""Shared fakes. No test needs the network, a model download or the real policies."""

import hashlib
from datetime import date

import pytest
from qdrant_client import QdrantClient

from authpilot.ingest.chunk import chunk_pages
from authpilot.rag.llm import LLMResult
from authpilot.rag.pipeline import RAGPipeline
from authpilot.retrieval.embed import SparseVector
from authpilot.retrieval.retriever import Retriever
from authpilot.retrieval.rewrite import Glossary
from authpilot.retrieval.store import PolicyIndex
from authpilot.schemas import DocKind, LineOfBusiness, Page, PolicyVersion


class HashEmbedder:
    """Deterministic bag-of-words vectors: texts that share words score higher."""

    name = "test/hash"
    dimension = 256

    def __init__(self):
        self.embedded: list[str] = []

    def embed_documents(self, texts):
        self.embedded += texts
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)

    def _vector(self, text):
        vector = [0.0] * self.dimension
        for word in text.lower().split():
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension] += 1.0
        return vector


class WordCounts:
    """Sparse vectors with one dimension per word."""

    def encode_documents(self, texts):
        return [self.encode_query(text) for text in texts]

    def encode_query(self, text):
        words = sorted({_word_id(word) for word in text.lower().split()})
        return SparseVector(words, [1.0] * len(words))


def _word_id(word):
    return int(hashlib.md5(word.encode()).hexdigest(), 16) % 2**31


class SharedWordReranker:
    name = "test/shared-words"

    def score(self, query, texts):
        wanted = set(query.lower().split())
        return [float(len(wanted & set(text.lower().split()))) for text in texts]


class FakeModel:
    """Returns a prepared draft and records the prompt it was given."""

    def __init__(self, draft=None):
        self.draft = draft
        self.prompts: list[str] = []

    def generate(self, system, user, schema):
        self.prompts.append(user)
        return LLMResult(schema.model_validate(self.draft), "fake", 10, 5)


def make_policy(version="v2", start=date(2026, 12, 1), end=None, **changes) -> PolicyVersion:
    return PolicyVersion(
        **{
            "doc_id": "uhc/pa-list",
            "version": version,
            "title": "PA list",
            "payer": "uhc",
            "lob": LineOfBusiness.COMMERCIAL,
            "kind": DocKind.PA_LIST,
            "effective_date": start,
            "effective_end": end,
            "source_url": "https://payer.example/list.pdf",
            **changes,
        }
    )


@pytest.fixture
def embedder():
    return HashEmbedder()


@pytest.fixture
def index(embedder):
    """Two versions of one UHC list, plus one Medicare policy."""
    store = PolicyIndex(QdrantClient(":memory:"), "chunks", embedder, WordCounts())
    old = make_policy("v1", date(2026, 11, 1), date(2026, 11, 30))
    new = make_policy("v2")
    ncd = make_policy(
        "3",
        date(2008, 3, 13),
        doc_id="cms/ncd",
        payer="cms",
        lob=LineOfBusiness.MEDICARE,
        kind=DocKind.NCD,
    )
    for policy, text in (
        (old, "Panniculectomy 15830 prior authorization required"),
        (new, "Lumbar MRI 72148 prior authorization required"),
        (ncd, "CPAP coverage criteria for sleep apnea"),
    ):
        store.upsert(chunk_pages(policy, [Page(locator="p. 1", number=1, text=text)]))
    return store


@pytest.fixture
def make_rag(index):
    def build(model, records) -> RAGPipeline:
        glossary = Glossary(procedures={"72148": ["lumbar MRI"]})
        retriever = Retriever(index, SharedWordReranker(), glossary, top_k=5)
        return RAGPipeline(retriever, model, records)

    return build
