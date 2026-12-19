"""Ports (interfaces) for replaceable storage and retrieval providers."""
from __future__ import annotations

from typing import Protocol, Sequence

from .models import Chunk, Document, SearchResult


class DocumentStore(Protocol):
    def upsert_document(self, document: Document, chunks: Sequence[Chunk]) -> None: ...
    def get_document(self, document_id: str) -> Document | None: ...
    def delete_document(self, document_id: str) -> bool: ...


class RetrievalStore(Protocol):
    def search(self, query: str, *, limit: int = 5) -> list[SearchResult]: ...


class StorageProvider(DocumentStore, RetrievalStore, Protocol):
    """Provider implementing both document persistence and retrieval."""


class RAGProvider(Protocol):
    """Adapter contract for LlamaIndex, Haystack, or another RAG framework."""

    def retrieve(self, query: str, *, limit: int = 5) -> Sequence[object]: ...
