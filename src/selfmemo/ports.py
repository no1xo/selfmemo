"""Ports (interfaces) for replaceable storage, embedding, and retrieval providers."""
from __future__ import annotations
from typing import Protocol, Sequence, runtime_checkable
from .models import Chunk, Document, EmbeddingSpace, MemoryRecord, SearchResult, VectorRecord

class DocumentStore(Protocol):
    def upsert_document(self, document: Document, chunks: Sequence[Chunk]) -> None: ...
    def get_document(self, document_id: str) -> Document | None: ...
    def delete_document(self, document_id: str) -> bool: ...

class RetrievalStore(Protocol):
    def search(self, query: str, *, limit: int = 5) -> list[SearchResult]: ...

class StorageProvider(DocumentStore, RetrievalStore, Protocol):
    """Provider implementing both document persistence and lexical retrieval."""

class EmbeddingProvider(Protocol):
    """Produces vectors in one explicitly identified embedding coordinate space."""
    @property
    def space(self) -> EmbeddingSpace: ...
    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...

class VectorStore(Protocol):
    """Persist and search vectors without an embedding-SDK dependency.

    Search methods return at most ``limit`` backend-selected candidates. The
    adapter may deterministically order candidates it receives, but callers
    must not assume deterministic membership among equal-score candidates at
    the backend top-k cutoff unless that adapter explicitly documents an
    exact tie-selection guarantee.
    """
    def upsert_vectors(self, records: Sequence[VectorRecord]) -> None: ...
    def search_vectors(self, query_vector: Sequence[float], *, space: EmbeddingSpace,
                       limit: int = 5) -> list[SearchResult]: ...
    def delete_document(self, document_id: str, *,
                        space: EmbeddingSpace | None = None) -> int: ...

@runtime_checkable
class BatchVectorStore(Protocol):
    """Optional capability for vector stores that retrieve multiple queries in one call."""
    def search_vectors_batch(
        self, query_vectors: Sequence[Sequence[float]], *, space: EmbeddingSpace,
        limit: int = 5,
    ) -> list[list[SearchResult]]: ...

class VectorStoreInspection(Protocol):
    """Optional capability for migration and full-index consistency audits."""
    def list_vectors(self, *, space: EmbeddingSpace) -> list[dict[str, object]]: ...


class RAGProvider(Protocol):
    """Adapter contract for LlamaIndex, Haystack, or another RAG framework."""
    def retrieve(self, query: str, *, limit: int = 5) -> Sequence[object]: ...

class MemoryStore(Protocol):
    """Persistence and lexical search contract for long-term memory records."""
    def upsert_memory(self, memory: MemoryRecord) -> None: ...
    def get_memory(self, memory_id: str) -> MemoryRecord | None: ...
    def search_memories(self, query: str, *, memory_type: str | None = None,
                        limit: int = 5, now: str | None = None) -> list[tuple[MemoryRecord, float]]: ...
    def touch_memory(self, memory_id: str, *, accessed_at: str | None = None) -> MemoryRecord | None: ...
    def delete_memory(self, memory_id: str) -> bool: ...
    def purge_expired(self, *, now: str | None = None) -> int: ...
