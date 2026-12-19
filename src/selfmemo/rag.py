"""Built-in RAG orchestration over pluggable lexical and semantic stores."""
from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real

from .chunking import chunk_document
from .external import normalize_external_results
from .models import Chunk, Document, IngestReport, SearchResult, VectorRecord
from .ports import EmbeddingProvider, RAGProvider, StorageProvider, VectorStore


def _validated_embedding_batch(values: object, *, expected_count: int, dimensions: int) -> tuple[tuple[float, ...], ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("embedding provider must return a sequence of vectors")
    if len(values) != expected_count:
        raise ValueError("embedding provider returned an unexpected number of vectors")
    batch: list[tuple[float, ...]] = []
    for index, vector in enumerate(values):
        if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
            raise TypeError(f"embedding vector at index {index} must be a sequence")
        if len(vector) != dimensions:
            raise ValueError(f"embedding vector at index {index} has dimension {len(vector)}; expected {dimensions}")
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
    def __init__(self, store: StorageProvider, *, embedding_provider: EmbeddingProvider | None = None,
                 vector_store: VectorStore | None = None) -> None:
        if (embedding_provider is None) != (vector_store is None):
            raise ValueError("embedding_provider and vector_store must be configured together")
        self.store = store
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store

    def _build_vector_records(self, chunks: Sequence[Chunk]) -> list[VectorRecord]:
        assert self.embedding_provider is not None
        embedded = self.embedding_provider.embed([chunk.text for chunk in chunks])
        vectors = _validated_embedding_batch(embedded, expected_count=len(chunks),
                                             dimensions=self.embedding_provider.space.dimensions)
        return [VectorRecord(chunk.document_id, chunk.id, self.embedding_provider.space,
                             vector, chunk.metadata, chunk.text)
                for chunk, vector in zip(chunks, vectors)]

    def add_document(self, document: Document, *, chunk_size: int = 800,
                     overlap: int = 120) -> IngestReport:
        chunks = chunk_document(document, chunk_size=chunk_size, overlap=overlap)
        succeeded = ["local"]
        errors: dict[str, str] = {}
        if self.embedding_provider is None or self.vector_store is None:
            self.store.upsert_document(document, chunks)
            return IngestReport(document.id, len(chunks), tuple(succeeded), errors)

        enqueue = getattr(self.store, "upsert_document_with_outbox", None)
        complete = getattr(self.store, "complete_vector_sync", None)
        fail = getattr(self.store, "fail_vector_sync", None)
        durable = callable(enqueue) and callable(complete) and callable(fail)
        item_id = revision = None
        if durable:
            item_id, revision = enqueue(document, chunks, self.embedding_provider.space)
        else:
            self.store.upsert_document(document, chunks)
        try:
            records = self._build_vector_records(chunks)
        except Exception as exc:
            errors["embedding"] = f"{type(exc).__name__}: {exc}"
            if durable:
                fail(item_id, revision, errors["embedding"])
        else:
            try:
                self.vector_store.upsert_vectors(records)
            except Exception as exc:
                errors["vector"] = f"{type(exc).__name__}: {exc}"
                if durable:
                    fail(item_id, revision, errors["vector"])
            else:
                succeeded.append("vector")
                if durable:
                    complete(item_id, revision)
        return IngestReport(document.id, len(chunks), tuple(succeeded), errors)

    def get_document(self, document_id: str) -> Document | None:
        return self.store.get_document(document_id)

    def delete_document(self, document_id: str) -> bool:
        if self.embedding_provider is None or self.vector_store is None:
            return self.store.delete_document(document_id)
        enqueue = getattr(self.store, "delete_document_with_outbox", None)
        complete = getattr(self.store, "complete_vector_sync", None)
        fail = getattr(self.store, "fail_vector_sync", None)
        if callable(enqueue) and callable(complete) and callable(fail):
            deleted, item_id, revision = enqueue(document_id, self.embedding_provider.space)
            try:
                self.vector_store.delete_document(document_id, space=self.embedding_provider.space)
            except Exception as exc:
                fail(item_id, revision, f"{type(exc).__name__}: {exc}")
            else:
                complete(item_id, revision)
            return deleted
        deleted = self.store.delete_document(document_id)
        self.vector_store.delete_document(document_id)
        return deleted

    def reconcile_pending(self, *, limit: int = 100) -> dict[str, int]:
        """Replay durable vector-sync intents with at-least-once delivery semantics."""
        if self.embedding_provider is None or self.vector_store is None:
            raise RuntimeError("reconciliation requires an embedding provider and vector store")
        pending = getattr(self.store, "pending_vector_sync", None)
        complete = getattr(self.store, "complete_vector_sync", None)
        fail = getattr(self.store, "fail_vector_sync", None)
        if not all(callable(method) for method in (pending, complete, fail)):
            raise RuntimeError("the configured document store does not provide a durable outbox")
        report = {"attempted": 0, "succeeded": 0, "failed": 0, "superseded": 0}
        for item in pending(limit=limit):
            report["attempted"] += 1
            try:
                if item["space"] != self.embedding_provider.space:
                    raise ValueError("outbox embedding space does not match configured provider")
                if item["operation"] == "delete":
                    self.vector_store.delete_document(item["document_id"], space=item["space"])
                elif item["operation"] == "upsert":
                    chunks = [Chunk(id=entry["id"], document_id=entry["document_id"],
                                    text=entry["text"], ordinal=entry["ordinal"],
                                    metadata=entry.get("metadata", {}))
                              for entry in item["payload"]["chunks"]]
                    records = self._build_vector_records(chunks)
                    self.vector_store.upsert_vectors(records)
                else:
                    raise ValueError(f"unsupported outbox operation: {item['operation']}")
            except Exception as exc:
                fail(item["id"], item["revision"], f"{type(exc).__name__}: {exc}")
                report["failed"] += 1
            else:
                if complete(item["id"], item["revision"]):
                    report["succeeded"] += 1
                else:
                    report["superseded"] += 1
        return report

    def vector_sync_status(self) -> dict[str, int]:
        status = getattr(self.store, "vector_sync_status", None)
        if not callable(status):
            raise RuntimeError("the configured document store does not provide a durable outbox")
        return status()

    def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        return self.store.search(query, limit=limit)

    def search_semantic(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        if self.embedding_provider is None or self.vector_store is None:
            raise RuntimeError("semantic search requires an embedding provider and vector store")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        vectors = _validated_embedding_batch(self.embedding_provider.embed([query]),
                                             expected_count=1,
                                             dimensions=self.embedding_provider.space.dimensions)
        return self.vector_store.search_vectors(vectors[0], space=self.embedding_provider.space,
                                                limit=limit)

    @staticmethod
    def search_external(provider: RAGProvider, query: str, *, limit: int = 5) -> list[SearchResult]:
        return normalize_external_results(provider.retrieve(query, limit=limit))
