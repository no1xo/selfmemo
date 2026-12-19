"""Built-in RAG orchestration over pluggable lexical and semantic stores."""
from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real

from .chunking import chunk_document
from .external import normalize_external_results
from .models import Document, IngestReport, SearchResult, VectorRecord
from .ports import EmbeddingProvider, RAGProvider, StorageProvider, VectorStore


def _validated_embedding_batch(
    values: object, *, expected_count: int, dimensions: int
) -> tuple[tuple[float, ...], ...]:
    """Validate untrusted provider output before constructing vector records."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("embedding provider must return a sequence of vectors")
    if len(values) != expected_count:
        raise ValueError("embedding provider returned an unexpected number of vectors")

    batch: list[tuple[float, ...]] = []
    for index, vector in enumerate(values):
        if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
            raise TypeError(f"embedding vector at index {index} must be a sequence")
        if len(vector) != dimensions:
            raise ValueError(
                f"embedding vector at index {index} has dimension {len(vector)}; "
                f"expected {dimensions}"
            )

        converted: list[float] = []
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError("embedding values must be real numbers")
            try:
                finite = math.isfinite(value)
            except (OverflowError, TypeError, ValueError):
                finite = False
            if not finite:
                raise ValueError("embedding values must be finite")
            converted.append(float(value))

        if not any(value != 0.0 for value in converted):
            raise ValueError("zero vectors cannot be returned")
        batch.append(tuple(converted))
    return tuple(batch)


class RAGEngine:
    def __init__(
        self,
        store: StorageProvider,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        if (embedding_provider is None) != (vector_store is None):
            raise ValueError(
                "embedding_provider and vector_store must be configured together"
            )
        self.store = store
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store

    def add_document(
        self,
        document: Document,
        *,
        chunk_size: int = 800,
        overlap: int = 120,
    ) -> IngestReport:
        chunks = chunk_document(document, chunk_size=chunk_size, overlap=overlap)

        # The local document store is authoritative. Persist it before optional
        # embedding/vector work so an optional provider outage cannot lose content.
        self.store.upsert_document(document, chunks)
        succeeded = ["local"]
        errors: dict[str, str] = {}

        if self.embedding_provider is not None and self.vector_store is not None:
            try:
                embedded = self.embedding_provider.embed([chunk.text for chunk in chunks])
                vectors = _validated_embedding_batch(
                    embedded,
                    expected_count=len(chunks),
                    dimensions=self.embedding_provider.space.dimensions,
                )
                records = [
                    VectorRecord(
                        chunk.document_id,
                        chunk.id,
                        self.embedding_provider.space,
                        vector,
                        chunk.metadata,
                        chunk.text,
                    )
                    for chunk, vector in zip(chunks, vectors)
                ]
            except Exception as exc:
                errors["embedding"] = f"{type(exc).__name__}: {exc}"
            else:
                try:
                    self.vector_store.upsert_vectors(records)
                    succeeded.append("vector")
                except Exception as exc:
                    errors["vector"] = f"{type(exc).__name__}: {exc}"

        return IngestReport(
            document.id,
            len(chunks),
            providers_succeeded=tuple(succeeded),
            provider_errors=errors,
        )

    def get_document(self, document_id: str) -> Document | None:
        return self.store.get_document(document_id)

    def delete_document(self, document_id: str) -> bool:
        deleted = self.store.delete_document(document_id)
        if self.vector_store is not None:
            self.vector_store.delete_document(document_id)
        return deleted

    def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        return self.store.search(query, limit=limit)

    def search_semantic(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        if self.embedding_provider is None or self.vector_store is None:
            raise RuntimeError(
                "semantic search requires an embedding provider and vector store"
            )
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")

        vectors = _validated_embedding_batch(
            self.embedding_provider.embed([query]),
            expected_count=1,
            dimensions=self.embedding_provider.space.dimensions,
        )
        return self.vector_store.search_vectors(
            vectors[0],
            space=self.embedding_provider.space,
            limit=limit,
        )

    @staticmethod
    def search_external(
        provider: RAGProvider, query: str, *, limit: int = 5
    ) -> list[SearchResult]:
        return normalize_external_results(provider.retrieve(query, limit=limit))
