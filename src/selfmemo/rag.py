"""Built-in RAG orchestration over pluggable lexical and semantic stores."""
from __future__ import annotations
from .chunking import chunk_document
from .external import normalize_external_results
from .models import Document, IngestReport, SearchResult, VectorRecord
from .ports import EmbeddingProvider, RAGProvider, StorageProvider, VectorStore

class RAGEngine:
    def __init__(self, store: StorageProvider, *,
                 embedding_provider: EmbeddingProvider | None = None,
                 vector_store: VectorStore | None = None) -> None:
        if (embedding_provider is None) != (vector_store is None):
            raise ValueError("embedding_provider and vector_store must be configured together")
        self.store = store
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store

    def add_document(self, document: Document, *, chunk_size: int = 800,
                     overlap: int = 120) -> IngestReport:
        chunks = chunk_document(document, chunk_size=chunk_size, overlap=overlap)
        vectors: list[VectorRecord] = []
        if self.embedding_provider is not None:
            embedded = self.embedding_provider.embed([chunk.text for chunk in chunks])
            if len(embedded) != len(chunks):
                raise ValueError("embedding provider returned an unexpected number of vectors")
            vectors = [VectorRecord(chunk.document_id, chunk.id,
                self.embedding_provider.space, tuple(float(value) for value in vector),
                chunk.metadata, chunk.text) for chunk, vector in zip(chunks, embedded)]
        self.store.upsert_document(document, chunks)
        if self.vector_store is not None and vectors: self.vector_store.upsert_vectors(vectors)
        providers = ("local", "vector") if vectors else ("local",)
        return IngestReport(document.id, len(chunks), providers_succeeded=providers)

    def get_document(self, document_id: str) -> Document | None:
        return self.store.get_document(document_id)

    def delete_document(self, document_id: str) -> bool:
        deleted = self.store.delete_document(document_id)
        if self.vector_store is not None: self.vector_store.delete_document(document_id)
        return deleted

    def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        return self.store.search(query, limit=limit)

    def search_semantic(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        if self.embedding_provider is None or self.vector_store is None:
            raise RuntimeError("semantic search requires an embedding provider and vector store")
        if limit <= 0: raise ValueError("limit must be positive")
        vectors = self.embedding_provider.embed([query])
        if len(vectors) != 1: raise ValueError("embedding provider must return exactly one query vector")
        return self.vector_store.search_vectors(vectors[0], space=self.embedding_provider.space, limit=limit)

    @staticmethod
    def search_external(provider: RAGProvider, query: str, *, limit: int = 5) -> list[SearchResult]:
        return normalize_external_results(provider.retrieve(query, limit=limit))
