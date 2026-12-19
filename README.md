# selfmemo

A local-first, provider-independent memory and RAG foundation.

## Phase 1.1 — Lexical RAG foundation
- Offline ingestion, deterministic chunking, SQLite FTS5 indexing, retrieval, and deletion.
- Provider contracts for document storage, retrieval, and external RAG adapters.
- Optional local-first hybrid mirroring with explicit partial-failure reporting.
- External RAG results normalize into a stable schema.

Hybrid mirroring is best-effort, not a distributed transaction. Local SQLite is authoritative.

## Phase 1.2 — Semantic retrieval
- Provider-neutral EmbeddingProvider and VectorStore contracts.
- EmbeddingSpace namespaces vectors by provider, model, version, and dimensions.
- Dependency-free SQLite vector persistence and cosine-similarity retrieval.
- Optional semantic indexing; lexical FTS5 remains independent.
- Embedding generation is caller-supplied; no model runtime or network calls are installed.

SQLite exact cosine search is intended for small/local corpora; larger deployments should implement VectorStore with an ANN backend. Document and vector writes are not a distributed transaction.

## Phase 1.3 — Memory Engine
- Typed episodic, semantic, and procedural memory records.
- Importance/confidence, UTC lifecycle timestamps, access counters, and expiration.
- MemoryStore protocol and persistent SQLite/FTS5 implementation.
- Explicit remember, recall, reinforce, forget, and expiry pruning.
- Recall requires lexical evidence; importance and confidence only rerank matches.
- No autonomous mutation or model training.

## Phase 1.4 — Retrieval Evaluation Engine
- Provider-neutral evaluation datasets and relevance judgments.
- Precision@K, Recall@K, MRR, binary nDCG@K, and mean/p50/p95 latency.
- Callable adapter unifies lexical, semantic, memory, and external retrieval evaluation.
- Stable JSON reports and deterministic provider ordering.

## Phase 1.5 — Context Assembly Engine
- Combines RAG and memory evidence through ContextCandidate; convenience constructors preserve document/chunk or memory provenance.
- Deterministic ranking uses relevance, importance, confidence, optional recency, and source priorities. Recency uses only a caller-supplied reference time.
- Normalized duplicate content is included once; tie-breaking is independent of input order.
- ContextFormatter JSON-encodes evidence as data and labels it untrusted. Retrieved content is not promoted to executable instructions; applications must still enforce their system/developer prompt hierarchy.
- TokenBudget applies to the entire serialized context envelope. ContextAssembler accepts a TokenCounter adapter.
- Default Utf8ByteCounter counts UTF-8 bytes as a conservative dependency-free budget unit, not exact tokens for a specific model. Supply the target tokenizer for model-specific accounting.
- ContextReport returns selected candidates, exclusion reasons, final context, and measured count.

Example:

    from selfmemo import ContextAssembler, ContextCandidate, TokenBudget
    candidates = [
        ContextCandidate("chunk-1", "SQLite uses transactions.", "rag", relevance=0.9),
        ContextCandidate("memory-1", "The project uses SQLite.", "memory", importance=0.8),
    ]
    report = ContextAssembler().assemble(candidates, TokenBudget(4096))
    prompt_context = report.text

This phase does not call an LLM, infer new memories, or train model weights.

## Requirements
- Python 3.10+
- SQLite built with FTS5
- No runtime third-party dependencies

## Tests
    python -m unittest discover -s tests -v

## Extensions
Implement StorageProvider, EmbeddingProvider, VectorStore, MemoryStore, RAGProvider, and TokenCounter for alternate backends. The core imports no external framework or model SDK.
