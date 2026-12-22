"""Versioned policy index on Qdrant, embedded or remote."""

import uuid
from datetime import date

from qdrant_client import QdrantClient, models

from authpilot.config import Settings
from authpilot.retrieval.embed import Embedder
from authpilot.schemas import Chunk, LineOfBusiness, RetrievedChunk

# Qdrant range filters need a value, so versions still in force get a far-future end date.
_OPEN_END = date(9999, 12, 31).toordinal()


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def open_client(settings: Settings) -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url)
    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.qdrant_path))


class PolicyIndex:
    def __init__(self, client: QdrantClient, collection: str, embedder: Embedder):
        self._client = client
        self._embedder = embedder
        # One collection per embedding model: vectors from different models are not comparable.
        self._collection = f"{collection}__{embedder.name.replace('/', '_')}"
        if not client.collection_exists(self._collection):
            client.create_collection(
                self._collection,
                vectors_config=models.VectorParams(
                    size=embedder.dimension, distance=models.Distance.COSINE
                ),
            )

    def count(self) -> int:
        return self._client.count(self._collection).count

    def upsert(self, chunks: list[Chunk]) -> int:
        """Store chunks and return how many had to be embedded."""
        if not chunks:
            return 0
        ids = [_point_id(chunk.chunk_id) for chunk in chunks]
        existing = {
            str(point.id): point.payload
            for point in self._client.retrieve(self._collection, ids=ids, with_payload=True)
        }
        to_embed = []
        for point_id, chunk in zip(ids, chunks, strict=True):
            stored = existing.get(point_id)
            if stored is None or stored["chunk"]["content_hash"] != chunk.content_hash:
                to_embed.append((point_id, chunk))
            elif stored != (payload := _payload(chunk)):
                # Same text, but dates or titles changed in the manifest.
                self._client.overwrite_payload(self._collection, payload=payload, points=[point_id])
        if to_embed:
            vectors = self._embedder.embed_documents([chunk.text for _, chunk in to_embed])
            self._client.upsert(
                self._collection,
                points=[
                    models.PointStruct(id=point_id, vector=vector, payload=_payload(chunk))
                    for (point_id, chunk), vector in zip(to_embed, vectors, strict=True)
                ],
            )
        return len(to_embed)

    def delete_except(self, chunk_ids: set[str]) -> int:
        """Remove chunks that are no longer in the corpus."""
        keep = {_point_id(chunk_id) for chunk_id in chunk_ids}
        stale: list[str] = []
        offset = None
        while True:
            points, offset = self._client.scroll(
                self._collection, limit=1000, offset=offset, with_payload=False
            )
            stale += [str(point.id) for point in points if str(point.id) not in keep]
            if offset is None:
                break
        if stale:
            self._client.delete(self._collection, points_selector=models.PointIdsList(points=stale))
        return len(stale)

    def search(
        self,
        query: str,
        *,
        limit: int,
        payer: str | None = None,
        lob: LineOfBusiness | None = None,
        in_force_on: date | None = None,
    ) -> list[RetrievedChunk]:
        must: list[models.Condition] = []
        if payer:
            must.append(_equals("chunk.policy.payer", payer))
        if lob:
            must.append(_equals("chunk.policy.lob", lob.value))
        if in_force_on:
            day = in_force_on.toordinal()
            must.append(models.FieldCondition(key="from_day", range=models.Range(lte=day)))
            must.append(models.FieldCondition(key="to_day", range=models.Range(gte=day)))
        response = self._client.query_points(
            self._collection,
            query=self._embedder.embed_query(query),
            query_filter=models.Filter(must=must) if must else None,
            limit=limit,
            with_payload=True,
        )
        return [
            RetrievedChunk(chunk=Chunk.model_validate(point.payload["chunk"]), score=point.score)
            for point in response.points
        ]


def _equals(key: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def _payload(chunk: Chunk) -> dict:
    policy = chunk.policy
    end = policy.effective_end.toordinal() if policy.effective_end else _OPEN_END
    return {
        "chunk": chunk.model_dump(mode="json"),
        "from_day": policy.effective_date.toordinal(),
        "to_day": end,
    }
