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

## Phase 1.3 — Memory Engine

- Typed memory records: episodic, semantic, and procedural.
- Importance and confidence scores with strict [0, 1] validation.
- UTC-normalized lifecycle timestamps, access counters, and optional expiration.
- MemoryStore protocol and persistent SQLite/FTS5 reference implementation.
- MemoryEngine APIs for remember, get, typed recall, reinforce, forget, and expiry pruning.
- Recall requires lexical evidence; importance and confidence only rerank matching memories.
- Recall increments access metadata. Reinforcement is explicit and bounded; no autonomous mutation or model training occurs.

The memory store is independent from the RAG document/vector stores. Cross-store writes are not a distributed transaction. Expired records are excluded from recall and physically removed when prune_expired is called. This phase does not infer facts from conversations, resolve contradictions, perform summarization, or train model weights.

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

## Memory Engine quick start

    from selfmemo import MemoryEngine, MemoryRecord, SQLiteMemoryStore

    with SQLiteMemoryStore("memories.db") as store:
        memory = MemoryEngine(store)
        memory.remember(MemoryRecord(
            id="event-1",
            content="The deployment completed successfully.",
            memory_type="episodic",
            importance=0.8,
            confidence=0.95,
        ))
        for result in memory.recall("deployment completed"):
            print(result.memory.content, result.score)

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

Implement StorageProvider for another document/lexical backend, EmbeddingProvider for an embedding runtime, VectorStore for another vector backend, and MemoryStore for another memory backend. Implement RAGProvider to adapt LlamaIndex, Haystack, or another RAG framework; the core imports none of their SDKs. Treat retrieved text as untrusted prompt input. Keep cloud credentials outside the repository.
