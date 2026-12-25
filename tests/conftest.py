"""Shared fakes. No test needs the network, a model download or the real policies."""

import hashlib
import json
from datetime import date

import pytest
from qdrant_client import QdrantClient

from authpilot.agent.graph import PriorAuthAgent
from authpilot.codes import CodeBook
from authpilot.config import get_settings
from authpilot.fhir.record import BundleRecordSource
from authpilot.fhir.scenarios import build_bundle
from authpilot.guardrails.redaction import RedactedRecords, Redactor
from authpilot.ingest.chunk import chunk_pages, chunk_sections
from authpilot.ingest.sections import Block, Section
from authpilot.payers import PayerDirectory
from authpilot.rag.llm import LLMResult, Usage
from authpilot.rag.pipeline import RAGPipeline
from authpilot.retrieval.embed import SparseVector
from authpilot.retrieval.retriever import Retriever
from authpilot.retrieval.rewrite import Glossary
from authpilot.retrieval.store import PolicyIndex
from authpilot.schemas import DocKind, LineOfBusiness, ModelCall, Page, PolicyVersion
from authpilot.tools.client import Toolbox
from authpilot.tools.servers import (
    code_lookup_server,
    fhir_server,
    policy_search_server,
    request_drafter_server,
)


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
        return LLMResult(schema.model_validate(self.draft), "fake", Usage(10, 5))


class ScriptedModel:
    """Answers by the name of the schema. An answer can be a function of the prompt."""

    def __init__(self, **answers):
        self.answers = answers
        self.calls: list[tuple[str, str]] = []

    def generate(self, system, user, schema):
        self.calls.append((schema.__name__, user))
        answer = self.answers[schema.__name__]
        output = schema.model_validate(answer(user) if callable(answer) else answer)
        call = ModelCall(
            task=schema.__name__, model="fake", input_tokens=10, output_tokens=5, seconds=0.1
        )
        return LLMResult(output, "fake", Usage(10, 5, (call,)))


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


CHART = {
    "gender": "female",
    "born": date(1979, 12, 23),
    "state": "OH",
    "conditions": {"lbp": {"text": "Low back pain", "icd10": "M54.50", "onset": "2026-10-01"}},
    "procedures": {
        "pt": {
            "text": "Physical therapy",
            "from": "2026-10-05",
            "to": "2026-11-20",
            "note": "Done.",
        },
        "later": {"text": "Follow-up visit", "date": "2027-01-05"},
    },
    "observations": {
        "bmi": {"text": "BMI", "date": "2026-12-01", "value": 31.2, "unit": "kg/m2"},
        "motor": {"text": "Strength", "date": "2026-12-01", "value": "5 of 5"},
    },
}


@pytest.fixture
def make_agent(index, tmp_path):
    """An agent on real MCP servers, with patient 1042 and made-up policies.

    The list names 72148 (always needs authorization) and 99998 (only in an outpatient hospital).
    """
    hospital_only = (
        "Prior authorization only required when requesting service in an outpatient hospital "
        "setting."
    )
    rows = [
        Section(
            path=[code],
            blocks=[Block(text=rule, page=1, kind="note"), Block(text=code, page=1, kind="codes")],
            group=code,
        )
        for code, rule in (("72148", "Prior authorization required"), ("99998", hospital_only))
    ]
    criteria = Section(
        path=["Coverage"],
        blocks=[
            Block(text="Covered when all of the following are met:"),
            Block(text="Failure of a 6-week trial of therapy", kind="list_item", level=1),
            Block(text="Lumbar x-ray", kind="list_item", level=1),
        ],
    )
    spine = make_policy("1", doc_id="uhc/spine", title="Spine", kind=DocKind.MEDICAL_POLICY)
    index.upsert(chunk_sections(make_policy(), rows))
    index.upsert(chunk_sections(spine, [criteria]))
    (tmp_path / "patient.json").write_text(json.dumps(build_bundle("1042", CHART)), "utf-8")
    glossary = Glossary(procedures={"72148": ["lumbar MRI"]})

    def build(model) -> PriorAuthAgent:
        servers = {
            "fhir": fhir_server(RedactedRecords(BundleRecordSource(tmp_path), Redactor())),
            "policy-search": policy_search_server(
                Retriever(index, SharedWordReranker(), glossary, top_k=5)
            ),
            "code-lookup": code_lookup_server(CodeBook(glossary)),
            "request-drafter": request_drafter_server(),
        }
        payers = PayerDirectory.load(get_settings().payers_path)
        return PriorAuthAgent(Toolbox(servers), model, payers, "fake")

    return build
