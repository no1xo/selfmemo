# selfmemo

A local-first, provider-independent memory and RAG foundation.

## Phase 1.1

- Offline ingestion, deterministic chunking, SQLite FTS5 indexing, retrieval, and deletion.
- Provider contracts for document storage, retrieval, and external RAG adapters.
- Optional local-first hybrid mirroring with explicit partial-failure reporting.
- Normalization of external RAG results into a stable schema.

Hybrid mirroring is best-effort, not a distributed transaction. Local SQLite is authoritative. Strong cross-provider consistency requires an outbox and reconciliation worker, outside this phase.

## Requirements

- Python 3.10+
- SQLite built with FTS5
- No runtime third-party dependencies

## Quick start

```python
from selfmemo import Document, RAGEngine, SQLiteStore

with SQLiteStore("selfmemo.db") as store:
    rag = RAGEngine(store)
    rag.add_document(Document("note-1", "Local-first memory works offline."))
    print(rag.search("memory offline"))
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## Extensions

Implement `StorageProvider` from `selfmemo.ports` for another document/retrieval backend. Implement `RAGProvider` to adapt LlamaIndex, Haystack, or another RAG framework; the core imports none of their SDKs. Semantic vector search is not included yet: it requires a separately configured embedding provider and vector store. Namespace embedding data by model, version, and dimensions.

Treat retrieved text as untrusted prompt input. Keep cloud credentials outside the repository.
