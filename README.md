# selfmemo

A local-first, provider-independent memory and RAG foundation.

## Phase 1.1 — Lexical RAG foundation

- Offline ingestion, deterministic chunking, SQLite FTS5 indexing, retrieval, and deletion.
- Provider contracts for document storage, retrieval, and external RAG adapters.
- Optional local-first hybrid mirroring with explicit partial-failure reporting.
- Normalization of external RAG results into a stable schema.

Hybrid mirroring is best-effort, not a distributed transaction. Local SQLite is authoritative. Strong cross-provider consistency requires an outbox and reconciliation worker, outside this phase.

## Phase 1.2 — Semantic retrieval

- Provider-neutral EmbeddingProvider and VectorStore contracts.
- EmbeddingSpace namespaces vectors by provider, model, version, and dimensions.
- Dependency-free SQLite vector persistence and cosine-similarity retrieval.
- Optional semantic indexing and RAGEngine.search_semantic(); lexical FTS5 remains independent.
- Vector deletion follows document deletion in the RAG engine.

The SQLite vector store is a correctness-oriented local reference implementation. Exact cosine search scans the selected embedding namespace and is intended for small/local corpora; larger deployments should implement VectorStore with an ANN backend. Embedding generation is supplied by the caller, so the core installs no model runtime and makes no network calls.

Document and vector writes use separate provider interfaces and are not a distributed transaction. If vector persistence fails after the document write, lexical data remains available and the caller receives the vector-store exception; retry semantic indexing after resolving the provider failure.

## Requirements

- Python 3.10+
- SQLite built with FTS5
- No runtime third-party dependencies

## Quick start

    from selfmemo import Document, RAGEngine, SQLiteStore
    with SQLiteStore("selfmemo.db") as store:
        rag = RAGEngine(store)
        rag.add_document(Document("note-1", "Local-first memory works offline."))
        print(rag.search("memory offline"))

## Semantic retrieval setup

    from selfmemo import Document, EmbeddingSpace, RAGEngine, SQLiteStore, SQLiteVectorStore

    class MyEmbeddingProvider:
        space = EmbeddingSpace("local", "my-model", "1", 384)
        def embed(self, texts):
            # Return one 384-dimensional vector for each input string.
            # Connect an offline embedding runtime here.
            raise NotImplementedError

    with SQLiteStore("documents.db") as documents, SQLiteVectorStore("vectors.db") as vectors:
        rag = RAGEngine(documents, embedding_provider=MyEmbeddingProvider(), vector_store=vectors)
        rag.add_document(Document("note-2", "Semantic retrieval matches related concepts."))
        results = rag.search_semantic("conceptually similar query")

## Tests

    python -m unittest discover -s tests -v

## Extensions

Implement StorageProvider for another document/lexical backend, EmbeddingProvider for an embedding runtime, and VectorStore for another vector backend. Implement RAGProvider to adapt LlamaIndex, Haystack, or another RAG framework; the core imports none of their SDKs. Treat retrieved text as untrusted prompt input. Keep cloud credentials outside the repository.
