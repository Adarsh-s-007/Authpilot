"""Text embedding and reranking behind small interfaces, so tests need no model download."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class Embedder(Protocol):
    name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


@dataclass(frozen=True)
class SparseVector:
    indices: list[int]
    values: list[float]


class SparseEncoder(Protocol):
    def encode_documents(self, texts: list[str]) -> list[SparseVector]: ...

    def encode_query(self, text: str) -> SparseVector: ...


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list[str]) -> list[float]: ...


class FastEmbedEmbedder:
    """Open-weight model on CPU through ONNX Runtime. The first use downloads it."""

    def __init__(self, model: str, cache_dir: Path):
        from fastembed import TextEmbedding

        cache_dir.mkdir(parents=True, exist_ok=True)
        self.name = model
        self._model = TextEmbedding(model, cache_dir=str(cache_dir))
        self.dimension = len(self.embed_query("dimension probe"))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.passage_embed(texts, batch_size=16)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


class BM25Encoder:
    """BM25 term weights. Qdrant adds the inverse document frequency when it searches."""

    def __init__(self, cache_dir: Path):
        from fastembed import SparseTextEmbedding

        cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = SparseTextEmbedding("Qdrant/bm25", cache_dir=str(cache_dir))

    def encode_documents(self, texts: list[str]) -> list[SparseVector]:
        return [_sparse(vector) for vector in self._model.passage_embed(texts)]

    def encode_query(self, text: str) -> SparseVector:
        return _sparse(next(iter(self._model.query_embed(text))))


def _sparse(vector) -> SparseVector:
    return SparseVector(vector.indices.tolist(), vector.values.tolist())


class CrossEncoderReranker:
    """Reads the query and a passage together, which is slower and more accurate than vectors."""

    def __init__(self, model: str, cache_dir: Path, threads: int | None = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        cache_dir.mkdir(parents=True, exist_ok=True)
        self.name = model
        self._model = TextCrossEncoder(model, cache_dir=str(cache_dir), threads=threads)

    def score(self, query: str, texts: list[str]) -> list[float]:
        # A batch takes as long as its longest text, so texts of similar length go together.
        order = sorted(range(len(texts)), key=lambda number: len(texts[number]))
        ranked = self._model.rerank(query, [texts[number] for number in order], batch_size=8)
        scores = dict(zip(order, ranked, strict=True))
        return [scores[number] for number in range(len(texts))]
