"""Versioned policy index on Qdrant, embedded or remote."""

import hashlib
import uuid
from dataclasses import dataclass
from datetime import date
from typing import NamedTuple

from qdrant_client import QdrantClient, models

from authpilot.config import Settings
from authpilot.retrieval.embed import Embedder, SparseEncoder, SparseVector
from authpilot.schemas import Chunk, DocKind, LineOfBusiness, PolicyVersion, RetrievedChunk

# Qdrant range filters need a value, so versions still in force get a far-future end date.
_OPEN_END = date(9999, 12, 31).toordinal()

DENSE = "dense"
BM25 = "bm25"
FUSION_DEPTH = 50  # results each search passes to reciprocal rank fusion


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def open_client(settings: Settings) -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url)
    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.qdrant_path))


class Stored(NamedTuple):
    """How many chunks were embedded, and how many took the vectors of a chunk with their text."""

    embedded: int = 0
    reused: int = 0


class PolicyIndex:
    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        embedder: Embedder,
        sparse_encoder: SparseEncoder,
    ):
        self.client = client
        self.embedder = embedder
        self._sparse_encoder = sparse_encoder
        # One collection per embedding model: vectors from different models are not comparable.
        self._collection = f"{collection}__{embedder.name.replace('/', '_')}"
        if not client.collection_exists(self._collection):
            client.create_collection(
                self._collection,
                vectors_config={
                    DENSE: models.VectorParams(
                        size=embedder.dimension, distance=models.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    BM25: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )

    def count(self) -> int:
        return self.client.count(self._collection).count

    def upsert(self, chunks: list[Chunk]) -> "Stored":
        """Store chunks. Only text that no stored chunk has, in any version, is embedded.

        A chunk that is only looked up by code gets no vectors.
        """
        if not chunks:
            return Stored()
        ids = [_point_id(chunk.chunk_id) for chunk in chunks]
        existing = {
            str(point.id): point.payload
            for point in self.client.retrieve(self._collection, ids=ids, with_payload=True)
        }
        changed = []
        for point_id, chunk in zip(ids, chunks, strict=True):
            stored = existing.get(point_id)
            if stored is None or stored["chunk"]["content_hash"] != chunk.content_hash:
                changed.append((point_id, chunk))
            elif stored != (payload := _payload(chunk)):
                # Same text, but dates or metadata changed.
                self.client.overwrite_payload(self._collection, payload=payload, points=[point_id])
        if not changed:
            return Stored()
        searched = [chunk for _, chunk in changed if not chunk.lookup_only]
        vectors = self._vectors_of({chunk.content_hash for chunk in searched}) if searched else {}
        new = {c.content_hash: c.search_text for c in searched if c.content_hash not in vectors}
        if new:
            texts = list(new.values())
            dense = self.embedder.embed_documents(texts)
            sparse = self._sparse_encoder.encode_documents(texts)
            for content_hash, vector, terms in zip(new, dense, sparse, strict=True):
                vectors[content_hash] = {DENSE: vector, BM25: _sparse_vector(terms)}
        self.client.upsert(
            self._collection,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector={} if chunk.lookup_only else vectors[chunk.content_hash],
                    payload=_payload(chunk),
                )
                for point_id, chunk in changed
            ],
        )
        return Stored(embedded=len(new), reused=len(searched) - len(new))

    def _vectors_of(self, hashes: set[str]) -> dict[str, dict]:
        """Vectors of stored chunks with the same text, usually from an earlier policy version."""
        same_text = models.FieldCondition(
            key="chunk.content_hash", match=models.MatchAny(any=sorted(hashes))
        )
        found: dict[str, dict] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                self._collection,
                scroll_filter=models.Filter(must=[same_text]),
                limit=1000,
                offset=offset,
                with_payload=["chunk.content_hash"],
                with_vectors=True,
            )
            found |= {point.payload["chunk"]["content_hash"]: point.vector for point in points}
            if offset is None:
                return found

    def delete_except(self, chunk_ids: set[str]) -> int:
        """Remove chunks that are no longer in the corpus."""
        keep = {_point_id(chunk_id) for chunk_id in chunk_ids}
        stale: list[str] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                self._collection, limit=1000, offset=offset, with_payload=False
            )
            stale += [str(point.id) for point in points if str(point.id) not in keep]
            if offset is None:
                break
        if stale:
            self.client.delete(self._collection, points_selector=models.PointIdsList(points=stale))
        return len(stale)

    def search(
        self, query: str, *, limit: int, scope: "Scope | None" = None, hybrid: bool = False
    ) -> list[RetrievedChunk]:
        """Closest chunks by meaning or, with `hybrid`, by meaning and shared terms together."""
        condition = scope.to_filter() if scope else None
        dense = self.embedder.embed_query(query)
        if hybrid:
            terms = _sparse_vector(self._sparse_encoder.encode_query(query))
            depth = max(limit, FUSION_DEPTH)
            response = self.client.query_points(
                self._collection,
                prefetch=[
                    models.Prefetch(query=dense, using=DENSE, filter=condition, limit=depth),
                    models.Prefetch(query=terms, using=BM25, filter=condition, limit=depth),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
        else:
            response = self.client.query_points(
                self._collection,
                query=dense,
                using=DENSE,
                query_filter=condition,
                limit=limit,
                with_payload=True,
            )
        return [
            RetrievedChunk(chunk=Chunk.model_validate(point.payload["chunk"]), score=point.score)
            for point in response.points
        ]

    def fingerprint(self, scope: "Scope") -> str:
        """Changes when any text in the scope does."""
        texts = sorted(f"{chunk.chunk_id}\n{chunk.text}" for chunk in self.find(scope))
        return hashlib.sha256("\n".join(texts).encode()).hexdigest()

    def policies(self, scope: "Scope") -> list[PolicyVersion]:
        """The policies that have a chunk in the scope."""
        found: dict[str, PolicyVersion] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                self._collection,
                scroll_filter=scope.to_filter(),
                limit=1000,
                offset=offset,
                with_payload=["chunk.policy"],
            )
            for policy in (point.payload["chunk"]["policy"] for point in points):
                if policy["doc_id"] not in found:
                    found[policy["doc_id"]] = PolicyVersion.model_validate(policy)
            if offset is None:
                return [found[doc_id] for doc_id in sorted(found)]

    def find(self, scope: "Scope") -> list[Chunk]:
        """Every chunk in the scope, in document order. This is a lookup, not a search."""
        chunks = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                self._collection,
                scroll_filter=scope.to_filter(),
                limit=1000,
                offset=offset,
                with_payload=True,
            )
            chunks += [Chunk.model_validate(point.payload["chunk"]) for point in points]
            if offset is None:
                return sorted(chunks, key=lambda chunk: (chunk.pages, chunk.chunk_id))


@dataclass(frozen=True)
class Scope:
    """Which chunks a search or lookup may return."""

    payer: str | None = None
    lob: LineOfBusiness | None = None
    in_force_on: date | None = None
    kinds: tuple[DocKind, ...] = ()
    doc_ids: tuple[str, ...] = ()
    code_table: bool | None = None
    code: str | None = None
    diagnoses: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()
    specialty: str | None = None

    def to_filter(self) -> models.Filter:
        must: list[models.Condition] = []
        for key, value in (
            ("chunk.policy.payer", self.payer),
            ("chunk.policy.lob", self.lob and self.lob.value),
            ("chunk.codes", self.code),
            ("chunk.code_table", self.code_table),
            ("chunk.specialty", self.specialty),
        ):
            if value is not None:
                must.append(models.FieldCondition(key=key, match=models.MatchValue(value=value)))
        for key, values in (
            ("chunk.policy.kind", [kind.value for kind in self.kinds]),
            ("chunk.policy.doc_id", self.doc_ids),
            ("chunk.diagnoses", self.diagnoses),
            ("chunk.group", self.groups),
        ):
            if values:
                must.append(models.FieldCondition(key=key, match=models.MatchAny(any=list(values))))
        if self.in_force_on:
            day = self.in_force_on.toordinal()
            must.append(models.FieldCondition(key="from_day", range=models.Range(lte=day)))
            must.append(models.FieldCondition(key="to_day", range=models.Range(gte=day)))
        return models.Filter(must=must)


def _sparse_vector(vector: SparseVector) -> models.SparseVector:
    return models.SparseVector(indices=vector.indices, values=vector.values)


def _payload(chunk: Chunk) -> dict:
    policy = chunk.policy
    end = policy.effective_end.toordinal() if policy.effective_end else _OPEN_END
    return {
        "chunk": chunk.model_dump(mode="json"),
        "from_day": policy.effective_date.toordinal(),
        "to_day": end,
    }
