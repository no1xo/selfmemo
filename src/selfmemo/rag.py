"""Built-in RAG orchestration over pluggable stores."""
from __future__ import annotations

from typing import Sequence

from .chunking import chunk_document
from .external import normalize_external_results
from .models import Document, IngestReport, SearchResult
from .ports import RAGProvider
from .sqlite_store import SQLiteStore


class RAGEngine:
    def __init__(self, store: SQLiteStore) -> None:
        self.store = store

    def add_document(self, document: Document, *, chunk_size: int = 800, overlap: int = 120) -> IngestReport:
        chunks = chunk_document(document, chunk_size=chunk_size, overlap=overlap)
        self.store.upsert_document(document, chunks)
        return IngestReport(document.id, len(chunks))

    def get_document(self, document_id: str) -> Document | None:
        return self.store.get_document(document_id)

    def delete_document(self, document_id: str) -> bool:
        return self.store.delete_document(document_id)

    def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        return self.store.search(query, limit=limit)

    @staticmethod
    def search_external(provider: RAGProvider, query: str, *, limit: int = 5) -> list[SearchResult]:
        return normalize_external_results(provider.retrieve(query, limit=limit))
