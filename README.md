# selfmemo

A local-first, provider-independent memory, RAG, context assembly, and multimodal foundation.

## Current quickstart

Install the dependency-free core with `python -m pip install .` from a repository checkout, then run:

```bash
python examples/quickstart.py --database ./selfmemo-learning.db
```

This records explicit corrective feedback, closes the SQLite store, reopens it, and retrieves the durable guidance. It requires no model download, API key, network access, or optional backend. For optional local semantic embeddings, install `.[fastembed]` and explicitly download/activate the multilingual model from the local Web Console. See [the quickstart guide](docs/quickstart.md) for setup, generation, and evidence/calibration requirements.

## Local factuality evaluation

The two-stage local runner freezes baseline/augmented outputs, exports blind
review queues, then replays the exact responses against imported independent
reviews and the predeclared quality gate. It uses a loopback llama.cpp server
and verifies model/runtime and context-store artifacts. See the
[operator guide](docs/local-factuality-evaluation.md) and
[example config](docs/local-factuality-evaluation.example.json). Capture-only
outputs are not factuality scores; reviewer authentication remains out of band.

## Phase 2.0 — Model-independent learning core

The learning core records model interactions as provider-neutral experiences,
accepts explicit feedback, and turns supplied corrections into durable,
searchable guidance. Provider/model identifiers are retained only as provenance:
rule retrieval is task-based and does not depend on the model that produced the
original experience. The implementation has no runtime dependencies and makes
no model/API calls.

```python
from selfmemo import LearningEngine, SQLiteLearningStore

with SQLiteLearningStore("./learning.db") as store:
    learning = LearningEngine(store)
    experience = learning.observe(
        task="write unit tests",
        input_text="Test the parser",
        output_text="Initial test omitted malformed input",
        provider="local",
        model="qwen",
    )
    learning.feedback(
        experience.id,
        score=-1.0,
        correction="Include malformed-input and boundary cases.",
    )
    reusable_guidance = learning.recall("write unit tests")
```

Experiences and feedback are retained as an auditable ledger. A numeric rating
alone is evidence, not an instruction; only an explicit correction becomes a
reusable rule. Corrections become durable, provider-independent guidance, but they do
not automatically become verified world knowledge or update base-model weights.
The current package also provides explicit rule lifecycle controls, evidence-
gated knowledge, contradiction handling, calibrated abstention, provider-neutral
generation, and reproducible factuality evaluation. Applications supply a
generation provider and decide when to apply recalled guidance.


## Phase 2.1 — Evidence-grounded knowledge and contradiction safety

The knowledge ledger stores source references and excerpts separately from
claims. Evidence records can include a SHA-256 digest of the captured excerpt; when supplied, the digest is verified against the exact UTF-8 excerpt bytes at construction.
Every claim must reference one or more existing evidence records and begins as
`unverified`; model output is never promoted automatically.

A claim becomes `verified` or `rejected` only through an explicit assessment
that records the assessor, rationale, and timestamp. The store exposes verified
claims only when no opposite-polarity claim shares the same caller-supplied
`proposition_key`. This contradiction check is deterministic and intentionally
limited: it does not perform semantic inference or establish source truth.
Applications must assign stable proposition keys and make the assessment
decision using their own review/verification process.

```python
from selfmemo import EvidenceSource, KnowledgeClaim, SQLiteKnowledgeStore

with SQLiteKnowledgeStore("./knowledge.db") as knowledge:
    evidence = EvidenceSource.from_content(
        source_uri="https://example.org/spec",
        source_type="documentation",
        content="The protocol requires signed requests.",
    )
    knowledge.add_evidence(evidence)
    claim = KnowledgeClaim(
        id="claim-1",
        statement="The protocol requires signed requests.",
        proposition_key="protocol signed requests",
        polarity=True,
        evidence_ids=(evidence.id,),
    )
    knowledge.add_claim(claim)  # unverified by default
    knowledge.assess_claim(
        claim.id,
        status="verified",
        assessed_by="reviewer",
        rationale="The cited specification directly supports the claim.",
    )
    usable = knowledge.usable_claims()
```

A verified claim involved in an explicit opposite-polarity conflict is withheld
from `usable_claims()` until the conflict is resolved by changing the claim
assessment or the conflicting claim set. This phase does not assign
probabilistic truth confidence, automatically browse sources, or use an LLM
as its own verifier.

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

An optional bounded NumPy exact-search cache is available for SQLite vector
stores. It preserves exact cosine top-k retrieval and deterministic chunk-ID
tie-breaking while keeping the default dependency-free path unchanged:

```bash
pip install "selfmemo[vector-numpy]"
```

```python
from selfmemo import SQLiteVectorStore

# Cache budget is per store instance; zero (the default) disables NumPy.
vectors = SQLiteVectorStore(
    "./vectors.db",
    numpy_cache_max_bytes=256 * 1024 * 1024,
)
```

The cache is built lazily per embedding space, bounded by the configured
aggregate NumPy-array byte budget, and invalidated after local mutations or
commits observed from other SQLite connections. Oversized spaces fall back to
the dependency-free exact scan. The optional path requires additional memory
for its float64 matrix and is not enabled by default.

## Phase 1.12 — Durable semantic-index synchronization

When using `SQLiteStore` with semantic indexing, document writes/deletes and
their vector-sync intent are committed together in a SQLite outbox transaction.
Embedding or vector-store failures leave a durable pending operation instead of
silently losing synchronization work. Newer writes coalesce older pending work
for the same document and embedding space; revision-checked acknowledgements
avoid deleting a newer queued intent.

Call `RAGEngine.reconcile_pending()` to replay pending upserts and deletion
tombstones after a provider/store outage. `vector_sync_status()` reports the
pending count and accumulated failed attempts. Delivery is at-least-once:
vector upserts and deletes must be idempotent. The outbox is durable in the
document SQLite database; it does not create a distributed transaction with
the vector backend. Applications should run reconciliation during startup or
as a scheduled background task and monitor persistent failures.

```python
report = rag.add_document(document)
if report.provider_errors:
    print(rag.vector_sync_status())  # pending work remains durable

# Optional: batch adjacent upserts (default 1 preserves single-item retries).
# Deletion tombstones remain ordering barriers between upsert batches.
sync_report = rag.reconcile_pending(limit=100, batch_size=16)
print(sync_report)  # attempted / succeeded / failed / superseded
```

The durable vector outbox is provided by `SQLiteStore` and the PostgreSQL,
MySQL, and MariaDB SQL adapters. These built-in stores claim pending rows with
database-clock leases and per-row fencing tokens, preventing concurrent workers
from acknowledging work claimed by a newer worker. Other `StorageProvider`
implementations retain their existing behavior unless they implement the
outbox claim/renew/release/fenced-ack methods; deployments using those custom stores
must enforce single-worker ownership. Reconciliation requires the same
embedding-space identity (provider, model, version, dimensions) used when the
intent was recorded. A database fencing token cannot fence a late side effect
inside a generic remote vector backend that lacks conditional-write support.

## Phase 1.16 — Multi-instance SQL and vector backend registry

`BackendRegistry` stores multiple caller-created SQL (`StorageProvider`) and
vector (`VectorStore`) adapter instances at the same time. Each registration
has a stable ID, backend type, local/remote location, role, priority, optional
namespace, and non-secret metadata. IDs are unique within a backend kind.

Roles are explicit: `primary` is eligible for implicit default resolution,
`replica` is not selected implicitly, and `independent` represents a separate
dataset. If multiple primary backends share the best priority, resolution
fails as ambiguous rather than guessing. Applications can always resolve a
specific backend ID. No automatic failover or replication is performed.

```python
from selfmemo import BackendDescriptor, BackendRegistry, SQLiteStore

registry = BackendRegistry()
local_sql = SQLiteStore("./data/local.db")
registry.register(
    BackendDescriptor(
        backend_id="sql-local",
        kind="sql",
        backend_type="sqlite",
        location="local",
        role="primary",
        priority=10,
    ),
    local_sql,
)

primary_sql = registry.resolve("sql")
all_sql_backends = registry.list(kind="sql")
```

The registry validates the required adapter methods and is thread-safe. It
does not create connections, parse connection URLs, store credentials, or
own provider lifecycles by default. Construct adapters with secrets supplied
by the application or a dedicated secret manager, then register the adapter
instance. `unregister(..., close=True)` explicitly requests adapter closure.

**Scope boundary:** this phase establishes multi-instance registration and
deterministic backend selection. Existing `RAGEngine` still receives one
`StorageProvider` and one optional `VectorStore`; multi-backend query fan-out,
replication, health checks, connection factories, and cross-backend RRF are
not yet implemented. They are subsequent orchestration phases. SQL and
vector backends are independent resources; this registry does not imply a
distributed transaction across them.

## Phase 1.15 — Hybrid retrieval with weighted reciprocal-rank fusion

`RAGEngine.search_hybrid()` combines the lexical `StorageProvider.search()`
ranking with semantic `VectorStore.search_vectors()` results using weighted
Reciprocal Rank Fusion (RRF). RRF uses rank positions rather than comparing
raw FTS/BM25 scores with cosine similarities, whose scales are not directly
comparable. Results are deduplicated by document and chunk identity, and the
returned score is the fused RRF score.

Lexical and semantic weights are independently configurable. An optional
`weight_resolver(query)` can supply query-dependent weights; the application
owns that policy and should validate it against a relevance-judgment dataset.
The core does not claim an unvalidated heuristic is universally adaptive.

By default, the lexical and semantic branches execute sequentially to preserve
compatibility with thread-affine providers. Set `parallel=True` to run the
lexical branch concurrently with the embedding-plus-vector branch. This is
opt-in: the configured storage provider, embedding provider, and vector store
must all support concurrent calls. In particular, do not enable it for an
adapter that uses a SQLite connection created on another thread. The executor
is bounded to two workers and scoped to one query.

```python
results = rag.search_hybrid(
    "SQLite vector retrieval",
    limit=10,
    lexical_weight=1.0,
    semantic_weight=1.0,
    rrf_k=60,
)

# Optional application-defined query-dependent weighting:
results = rag.search_hybrid(
    "exact error code UCLF-104",
    weight_resolver=lambda query: (3.0, 1.0),
)
```

### Local and cloud vector database extensions

The `VectorStore` protocol is the backend boundary. An adapter for a local
database, self-hosted vector service, or managed cloud database can implement
`upsert_vectors`, `search_vectors`, and `delete_document` without changing
the RAG core or the embedding provider. The core does not import vendor SDKs,
hold credentials, or assume a network transport. Each optional adapter should
own its connection lifecycle, authentication, timeouts, retries, pagination,
and provider-specific error normalization.

The document store and durable synchronization outbox can remain local
(`SQLiteStore`) while vectors live in a remote backend. This is an
eventually-consistent architecture, not a distributed transaction; remote
upserts and deletes must be idempotent and applications should run
`reconcile_pending()` after outages.

`VectorStoreInspection` is an optional capability for full inventory
inspection. Migration and consistency-audit operations require it; ordinary
hybrid search does not. Remote implementations should document the cost and
consistency semantics of listing an entire namespace.

No third-party vector database adapter is bundled by this phase. Concrete
local and cloud integrations are separate optional adapters and must pass
the provider contract, failure/retry, namespace-isolation, persistence, and
license checks before being advertised as supported.

## Phase 1.14 — Embedding-space migration and verified cutover

`RAGEngine.migrate_embedding_space(target_provider, dry_run=True)` plans a
migration from the currently configured embedding space into a separate
target namespace. The default dry-run is read-only. Set `dry_run=False` to
embed the authoritative local chunks and write them into the target space.
Migration is idempotent per document and can be rerun after partial failure;
the source namespace remains untouched.

The migration report includes source/target identities, document and chunk
counts, per-document errors, and a full target-space consistency verification.
`cutover_embedding_space(target_provider)` changes the active provider only
when the target namespace has no missing, orphaned, stale, or corrupt vectors
and no pending outbox work. SQLite persists the active embedding-space identity;
a new RAGEngine instance must be configured with that exact provider identity.
The old namespace remains available for rollback.

`rollback_embedding_space(previous_provider)` verifies the previous namespace
against the current local corpus before switching back. Do not delete the old
namespace until the new space has been observed in production and rollback is
no longer required. Use `compare_embedding_spaces(dataset, source_provider, target_provider)`
to benchmark both consistent namespaces against the same
`EvaluationDataset`. It returns the existing precision@k, recall@k, MRR,
nDCG@k, and latency reports. Structural consistency does not imply equivalent
retrieval quality; review representative relevance judgments and latency
before cutover.

```python
plan = rag.migrate_embedding_space(target_provider)  # dry-run only
migration = rag.migrate_embedding_space(target_provider, dry_run=False)
if migration.successful:
    rag.cutover_embedding_space(target_provider)

# If required, restore the retained source namespace:
rag.rollback_embedding_space(source_provider)
```

## Phase 1.13 — Vector consistency audit and self-healing

`RAGEngine.audit_vector_consistency()` compares the authoritative SQLite
chunk inventory with vector records in one explicit `EmbeddingSpace`. It
detects missing vectors, orphan vectors, stale document/text/metadata copies,
and malformed vector or metadata payloads. The default is read-only.

Pass `repair=True` to replay pending outbox work first, then reindex affected
local documents and remove orphaned vector documents. Repairs are verified by
a second inventory scan and failures are returned per document. Repair is
refused when the selected embedding space differs from the configured
embedding provider, preventing vectors from being written into the wrong
coordinate system. If outbox operations remain unresolved, repair is withheld
to avoid racing queued writes.

```python
audit = rag.audit_vector_consistency()  # read-only
print(audit.is_consistent, audit.missing_vectors, audit.orphan_vectors)

# Composite identities disambiguate reused chunk IDs across documents.
print(audit.missing_vector_identities, audit.orphan_vector_identities)

verified = rag.audit_vector_consistency(repair=True)
print(verified.is_consistent, verified.repair_errors)
print(verified.remaining_missing_vector_identities)
```

The legacy `*_vectors` fields remain tuples of chunk IDs for compatibility;
when IDs repeat across documents, those values may repeat. The corresponding
`*_vector_identities` fields expose exact `(document_id, chunk_id)` pairs,
including the `remaining_*` fields after repair.

The audit compares the document and vector stores independently; it does not
assume they share a database or transaction. The SQLite implementations expose
raw inventory inspection without requiring a third-party dependency.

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
- ContextFormatter JSON-encodes evidence as data and labels it untrusted. Applications must still enforce their system/developer prompt hierarchy.
- TokenBudget applies to the entire serialized context envelope. ContextAssembler accepts a TokenCounter adapter.
- Default Utf8ByteCounter counts UTF-8 bytes, not exact tokens for a specific model. Supply the target tokenizer for model-specific accounting.
- ContextReport returns selected candidates, exclusion reasons, final context, and measured count.

## Phase 1.6 — Multimodal core contracts
- MediaReference preserves an opaque reference to the original source, with optional checksum, size, and metadata.
- MediaMetadata represents known image, audio, video, and document properties without guessing missing values.
- ExtractedArtifact separates OCR text, document parsing, ASR transcription, and vision/model interpretation.
- ArtifactSegment can anchor text to page numbers, bounding boxes, coordinate spaces, and media timestamps.
- Provenance records provider, operation, provider version, source media identity, timestamp, and parameters.
- GenerationProvider, MultimodalProvider, OCRProvider, and DocumentProcessor are independent provider protocols.
- Fake providers support deterministic tests and integration development without model or OCR dependencies.
- No real OCR engine, ASR model, vision model, file decoder, or model runtime is installed by this phase.

The original media reference remains distinct from derived artifacts. OCR output is not treated as a vision model's interpretation; both can coexist and be traced to the same source. Coordinates are provider-defined and must declare their coordinate space (for example, pixels or normalized units).

## Phase 1.7 — Multimodal ingestion pipeline
- MediaPipeline coordinates explicitly selected DocumentProcessor and OCRProvider stages.
- Provider outputs are checked to ensure every artifact references the submitted source media.
- Independent stage failures are isolated; successful artifacts are retained and the combined result is marked partial when appropriate.
- All-stage failures produce a failed ProcessingResult with normalized stage errors.
- Stage selection is explicit; the core does not infer processing from MIME types or perform file I/O, decoding, model loading, or network access.
- The pipeline remains dependency-free; concrete OCR/document engines are separate optional adapters.

### Pipeline usage

    from selfmemo import (
        FakeOCRProvider, MediaPipeline, MediaPipelineRequest, MediaReference,
    )

    media = MediaReference("page-1", "file:///data/page.png", "image/png")
    pipeline = MediaPipeline(ocr_provider=FakeOCRProvider("recognized text"))
    result = pipeline.process(MediaPipelineRequest(media, ocr=True))
    print(result.status, result.artifacts[0].content)

The fake OCR provider is for tests and examples only; it does not perform OCR.

## Phase 1.8 — Provider registry, adapter lifecycle, and protocol bridges
- ProviderCapability describes an operation, modalities, supported media types, and optional model identifiers.
- ProviderDescriptor gives each adapter a stable provider ID, display name, version, and declared capabilities.
- ProviderRegistry supports explicit registration, replacement, lookup, removal, and deterministic capability queries.
- Capability discovery can filter by operation, modality, media type, and model ID. Empty media/model constraints mean no advertised restriction, not guaranteed runtime compatibility.
- The registry is thread-safe and never invokes, loads, downloads, or automatically selects a provider.
- ProviderAdapterBase supplies a synchronous execution boundary, explicit close lifecycle, bounded retries, timeout propagation, and normalized errors.
- TimeoutError and ConnectionError are classified as retryable; unknown exceptions are non-retryable unless an adapter raises ProviderExecutionError with an explicit classification.
- Closing waits for in-flight calls to finish, then releases adapter-owned resources once. Calls after closing begins are rejected.
- A timeout is passed to the backend; concrete adapters must enforce it in their HTTP client, subprocess, or model runtime.
- OCRProviderAdapter implements the extract interface, DocumentProcessorAdapter implements process, and MultimodalProviderAdapter implements analyze. Each validates request/result types and artifact source identities.
- These are integration bridges, not bundled engines. No real OCR, ASR, vision model, file decoder, or model runtime is installed.

### Protocol bridge usage

    from selfmemo import (
        MediaPipeline, MediaPipelineRequest, OCRProviderAdapter,
        ProviderCapability, ProviderDescriptor,
    )

    class LocalOCR(OCRProviderAdapter):
        def __init__(self, backend):
            super().__init__(ProviderDescriptor(
                "local.ocr", "Local OCR", "1",
                (ProviderCapability("ocr.extract"),),
            ))
            self.backend = backend

        def _invoke(self, operation, request, *, timeout_seconds):
            return self.backend.extract(request, timeout=timeout_seconds)

    ocr = LocalOCR(backend)
    pipeline = MediaPipeline(ocr_provider=ocr)
    result = pipeline.process(MediaPipelineRequest(media, ocr=True))

The backend in this example is application-supplied. The core does not install or select an OCR engine.

## Minimal usage

    from selfmemo import MediaReference, OCRRequest, FakeOCRProvider

    image = MediaReference("img-1", "file:///data/page.png", "image/png")
    result = FakeOCRProvider("recognized text").extract(OCRRequest(image, languages=("eng",)))
    artifact = result.artifacts[0]
    print(artifact.content, artifact.provenance.provider)

The fake provider demonstrates the contract only; it does not perform OCR.

## Requirements
- Python 3.10+
- SQLite built with FTS5 for the local stores
- No runtime third-party dependencies

## Tests
    python -m unittest discover -s tests -v

## Extensions
Implement StorageProvider, EmbeddingProvider, VectorStore, MemoryStore, RAGProvider, TokenCounter, GenerationProvider, MultimodalProvider, OCRProvider, and DocumentProcessor for alternate backends. Concrete engines belong in optional adapters, not in the core package.


## llama.cpp generation adapter (Phase 1.8)

`LlamaCppGenerationProvider` implements the `GenerationProvider` contract against the OpenAI-compatible HTTP API exposed by `llama.cpp`'s server. It uses only the Python standard library; no model is downloaded or loaded by selfmemo.

Start a compatible server, for example with `llama-server` listening on `127.0.0.1:8080`, then:

```python
from selfmemo import GenerationRequest, LlamaCppGenerationProvider

provider = LlamaCppGenerationProvider(
    base_url="http://127.0.0.1:8080",
    model="local-model",
)
response = provider.generate(GenerationRequest(
    prompt="Summarize the supplied evidence.",
    system_prompt="Be precise and cite evidence.",
    context=("Evidence item one", "Evidence item two"),
))
print(response.text)
provider.close()
```

The adapter maps generation settings to `/v1/chat/completions`, supports an optional bearer API key, enforces the configured HTTP timeout, and uses the shared bounded retry policy for timeouts, connection failures, rate limits, and server errors. Client errors and malformed responses are not retried. `config.extra` may add server-specific fields but cannot override standard request fields. Context is sent as a separate system message marked as untrusted reference material; consuming applications must still enforce their own prompt hierarchy and input-trust boundaries.

Tests use a local mock HTTP server and do not require a running model. This adapter provides text generation only; it is not an OCR, speech, or vision integration.

### Interactive model chat in the local test console

Start the console from the repository checkout:

```bash
selfmemo-web --host 127.0.0.1 --port 8765 --data-dir ~/.local/share/selfmemo
```

Open `http://127.0.0.1:8765` and use **Live Model Chat**. Enter an OpenAI-compatible API base URL (for example `http://127.0.0.1:8080/v1`), an optional API key, and the model ID exposed by the server. The console sends multi-turn messages to `/v1/chat/completions`; the API key and conversation history are held in the browser/server process memory for the session and are not written to the Selfmemo SQLite stores. Clear the conversation to discard the browser-side history.

The console also exposes the backend operation `generation.chat_augmented`. It preserves conversation history, assembles learned guidance and evidence-gated knowledge, and retrieves matching persistent memories plus lexical, semantic, or hybrid RAG chunks (`retrieval_mode`; lexical is the default). Learning and retrieved context share the configured context budget; retrieved memory/RAG records are explicitly marked unverified and are never promoted to factual evidence. Semantic and hybrid retrieval require a configured local embedding provider. The factual path abstains unless verified claims pass the configured confidence policy; guidance-only generation requires explicit opt-in and an applicable learned rule. When this operation is invoked, selected memory/RAG snippets are sent to the configured model endpoint. Chat transcripts and API keys are not automatically persisted; durable correction learning remains an explicit feedback operation.

The direct chat panel validates model connectivity and multi-turn text generation. The augmented operation composes existing backend stores and safety gates; neither path, by itself, establishes empirical hallucination reduction.


## Optional FastEmbed backend (Phase 1.10)

Install the optional CPU embedding runtime with `pip install "selfmemo[fastembed]"`.
The core package remains dependency-free. FastEmbed uses ONNX Runtime and yields
NumPy vectors; `FastEmbedBackend` converts them to ordinary Python sequences
without L2 normalization. The adapter validates batch size, dimensions, finite
values, and non-zero vectors.

```python
from selfmemo import (
    EmbeddingProviderAdapter, EmbeddingSpace, FastEmbedBackend,
    ProviderCapability, ProviderDescriptor, ProviderExecutionPolicy,
)

model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
backend = FastEmbedBackend(model_name=model_name, cache_dir="~/.cache/fastembed")
space = EmbeddingSpace(
    provider="fastembed",
    model=model_name,
    version="configured",
    dimensions=backend.embedding_size,
)
provider = EmbeddingProviderAdapter(
    ProviderDescriptor(
        "fastembed", "FastEmbed", "1",
        (ProviderCapability("embedding.generate"),),
    ),
    space,
    backend,
    # FastEmbed's synchronous API cannot cancel an in-flight inference call.
    execution_policy=ProviderExecutionPolicy(timeout_seconds=None),
)
vectors = provider.embed(["A local-first memory system."])
provider.close()
```

FastEmbed model files are downloaded on first initialization unless
`local_files_only=True` is supplied. The caller owns the backend/model lifecycle.
FastEmbed's inference API does not expose cancellable timeouts; configure
`timeout_seconds=None` rather than relying on a timeout the backend cannot enforce.
The optional real-model smoke test runs in a dedicated GitHub Actions job;
ordinary unit tests use a fake model and do not download model weights.


### Proprietary source-code license

The selfmemo source code is proprietary and all rights are reserved.
Public repository visibility permits inspection only; it does not grant
permission to use, copy, modify, redistribute, sublicense, or create
derivative works. Any permitted use requires a separate written agreement
from the copyright holder.

This notice applies to revisions distributed under the current proprietary
notice. Earlier revisions that were expressly distributed under the MIT
license remain governed by the MIT terms that accompanied those revisions.
Third-party dependencies, model weights, and datasets are separately governed
by their respective upstream licenses; see
[third-party notices](THIRD_PARTY_NOTICES.md).

The default FastEmbed model and optional integrations retain their own
upstream license obligations. Auditing a dependency or model license does not
grant rights to the selfmemo source code.



## Phase 1.17 — Optional SQL backend adapters

The core remains dependency-free. Optional DB-API 2.0 adapters are available for PostgreSQL (pg8000, BSD-3-Clause), MySQL (PyMySQL, MIT), and MariaDB (using its MySQL-compatible wire protocol through PyMySQL). Install only the required driver:

- `pip install "selfmemo[sql-postgresql]"`
- `pip install "selfmemo[sql-mysql]"`
- `pip install "selfmemo[sql-all]"`

The adapters implement the `StorageProvider` document and lexical-search contract. PostgreSQL, MySQL, and MariaDB use native idempotent document upsert syntax. Search is portable case-insensitive AND-term matching with literal wildcard escaping and deterministic match-count ranking; it is not equivalent to SQLite FTS5/BM25 ranking.

```python
from selfmemo import BackendDescriptor, BackendRegistry, PostgreSQLStore

store = PostgreSQLStore.connect_postgresql(
    host="db.example.net", port=5432, database="knowledge",
    user="app", password=secret_from_environment, timeout_seconds=8,
    # Supply verified TLS settings through connect_kwargs, e.g. ssl_context.
)
registry = BackendRegistry()
registry.register(BackendDescriptor(
    backend_id="sql-cloud-pg", kind="sql", backend_type="postgresql",
    location="remote", role="primary",
), store)
```

For MySQL or MariaDB, use `MySQLStore.connect_mysql(...)` or `MariaDBStore.connect_mysql(..., dialect="mariadb")`. TLS options are passed through driver `connect_kwargs`; credentials are never retained in backend descriptors. Connection establishment has bounded driver-level timeouts. Each adapter serializes access to one DB-API connection and closes it when requested; connection pooling and automatic retry are not claimed by this phase.

**Consistency boundary:** these remote adapters implement document persistence and lexical retrieval, but do not yet implement the durable vector-sync outbox, active embedding-space inventory, or distributed transactions. For the existing crash-safe local-first vector workflow, keep `SQLiteStore` as the authoritative local corpus/outbox and register remote SQL stores as independent or replica backends until a later phase adds SQL-native outbox/reconciliation semantics. A SQL adapter must not be treated as a drop-in replacement for the full SQLite migration/audit contract.


## Phase 1.17.1 — SQL reliability and consistency

The PostgreSQL, MySQL, and MariaDB stores now support a bounded DB-API
connection pool. The driver factory methods accept `pool_size` and
`acquire_timeout`; `pool_stats` exposes non-secret pool counters. Direct
caller-managed connections remain supported. Pool leases are returned after
each operation, and connections are discarded after an operation raises.
Read-only operations may retry a bounded number of times after classified
transient connection failures. Writes are not blindly retried after an
ambiguous commit outcome.

For pooled connections, `pool_stats` includes cumulative
`acquire_wait_count`, `acquire_wait_seconds_total`,
`acquire_wait_seconds_max`, and `acquire_timeouts`, in addition to current
pool gauges. Wait duration measures time blocked while pool capacity is unavailable,
including time waiting behind another thread's in-progress connection
creation. It does not separately measure factory duration, SQL execution, or
database lock waits. Counters are process-local and cumulative for the pool
lifetime.

The `benchmarks/sql_pool_contention.py` CI benchmark harness exercises the same
bounded pool with synthetic DB-API connections across multiple pool sizes.
It reports wait counters, request latency, throughput, and timeouts. It does
not execute SQL and must not be used to infer a production database's optimal
pool size; validate sizing against the target database and workload.

The SQL stores also implement the durable vector-sync outbox contract used by
`RAGEngine`:

- `upsert_document_with_outbox` commits document/chunk changes and the vector
  upsert intent in one SQL transaction.
- `delete_document_with_outbox` commits deletion and its vector tombstone in
  one SQL transaction.
- `pending_vector_sync`, `complete_vector_sync`, and `fail_vector_sync`
  support at-least-once replay with revision-checked acknowledgements.
- `claim_vector_sync` returns a unique `claim_owner` for each claim batch;
  renewal, release, and fenced completion/failure must use that returned owner.
  This lets a long-lived worker claim successive batches without replaying its
  earlier active claims. The database clock and monotonically increasing
  per-row fencing tokens protect claim ownership across processes.
- Newer intents coalesce older pending intents for the same document and
  embedding space.
- `get_active_embedding_space` / `set_active_embedding_space` persist the
  active coordinate space, and `list_document_chunks` exposes the SQL corpus
  inventory for migration and consistency workflows.

Example:

```python
store = PostgreSQLStore.connect_postgresql(
    host="db.example.net", database="knowledge", user="app",
    password=secret_from_environment, pool_size=8, acquire_timeout=5,
    timeout_seconds=8,
)
print(store.pool_stats)
```

Pool statistics include the current capacity gauges plus cumulative
`acquire_wait_count`, `acquire_wait_seconds_total`,
`acquire_wait_seconds_max`, and `acquire_timeouts`. Wait time measures only
blocking caused by all pool slots being occupied; it excludes connection
creation, SQL execution, and database lock waits. Counters are process-local
and cumulative for the pool lifetime. Correlate sustained pool wait with
database-side connection limits, active sessions, CPU, and lock telemetry
before increasing `pool_size`.

The outbox provides atomicity only inside its owning SQL database. It does not
create a distributed transaction with a remote vector database; vector updates
remain at-least-once and are made idempotent by the vector adapter's upsert and
delete contract. No automatic retry is performed for writes whose commit
outcome is unknown.


## Phase 1.18.1 — Optional Qdrant vector backend

The core remains free of a mandatory vector-database SDK. Install the Qdrant
adapter with `pip install "selfmemo[vector-qdrant]"`. The reviewed
`qdrant-client` dependency is Apache-2.0; the upstream project supports local
embedded mode, self-hosted HTTP/gRPC endpoints, and Qdrant Cloud. The optional
runtime dependency and its transitive packages are audited in CI.

`QdrantVectorStore` implements both `VectorStore` and
`VectorStoreInspection`:

- `connect_local(path)` opens embedded Qdrant; a filesystem path persists data.
- `connect_server(url, api_key=...)` connects to a self-hosted endpoint.
- `connect_cloud(https_url, api_key=...)` requires HTTPS and an explicit key.
- Every complete `EmbeddingSpace` maps to a deterministic, separate collection.
- Point IDs are deterministic UUIDs derived from document/chunk identity.
- Upserts are idempotent and replace obsolete chunks only after new points have
  been accepted; a replay after partial failure is safe.
- Delete operations are scoped to the requested embedding space, or to
  collections owned by this adapter prefix when no space is supplied.
- Read-only inventory supports the existing consistency auditor.
- Retry is limited to transport/timeouts and HTTP 429/5xx; authentication,
  validation, and other client errors are not retried.

Example:

```python
from selfmemo import QdrantVectorStore

# Embedded persistent database:
vectors = QdrantVectorStore.connect_local("~/.local/share/selfmemo/qdrant")

# Self-hosted or cloud:
# vectors = QdrantVectorStore.connect_server("https://qdrant.example.net", api_key=secret)
# vectors = QdrantVectorStore.connect_cloud("https://cluster-id.region.cloud.qdrant.io", api_key=secret)

# Pass vectors to RAGEngine together with an EmbeddingProvider.
```

Qdrant local and server integration tests run in CI. The adapter does not
download embedding models; embedding generation remains the independent
`EmbeddingProvider` responsibility. Qdrant Cloud requires a valid endpoint
and API key supplied by the application. Secrets must not be embedded in URLs
or committed to source control.

This is the first concrete adapter in the Phase 1.18 provider ecosystem.
LanceDB, Milvus/Zilliz, and Weaviate remain separate optional integrations.


### Optional LanceDB vector backend

Install with `pip install "selfmemo[vector-lancedb]"`. The current LanceDB
Python SDK requires Python 3.11 or later; the extra is guarded by a Python
version marker so the dependency-free selfmemo core continues to support
Python 3.10. LanceDB is Apache-2.0, and the optional runtime dependency tree is
audited in CI.

`LanceDBVectorStore` supports:

- LanceDB Embedded on a persistent filesystem path.
- Embedded LanceDB on supported object-storage URIs when the application
  supplies the relevant `storage_options`.
- LanceDB Cloud/Enterprise `db://` endpoints using an API key, region, and
  optional HTTPS host override.
- A separate deterministic table for each complete `EmbeddingSpace`.
- Transactional document-level replacement through LanceDB `merge_insert`,
  including stale-chunk deletion in the same table transaction.
- Cosine search, document deletion, and full vector inventory for consistency
  auditing.

```python
from selfmemo import LanceDBVectorStore

# Open-source Embedded database on local disk:
vectors = LanceDBVectorStore.connect_embedded("~/.local/share/selfmemo/lance")

# Hosted LanceDB Cloud / Enterprise:
# vectors = LanceDBVectorStore.connect_cloud("db://database", api_key=secret)

# Pass vectors to RAGEngine with the selected EmbeddingProvider.
```

LanceDB Embedded local persistence is covered by CI. Cloud/Enterprise
connection construction is implemented, but a live hosted-account test is not
run because it requires user-provided service credentials. Full consistency
inventory reads the table into Arrow memory; use that audit capability
deliberately for large remote tables. LanceDB does not generate embeddings in
this adapter; the independent `EmbeddingProvider` remains responsible.



### Optional Milvus / Zilliz vector backend

Install with `pip install "selfmemo[vector-milvus]"`. The reviewed PyMilvus
3.0.4 SDK and Milvus Lite 3.2.2 runtime are Apache-2.0; their installed
runtime dependency tree is audited in CI. The local extra requires Python
3.10+, matching the project's supported baseline.

`MilvusVectorStore` supports:

- Milvus Lite on a persistent local database directory.
- Self-hosted Milvus over HTTP(S), with optional token authentication.
- Zilliz Cloud over HTTPS with an explicit API token.
- A separate deterministic collection for each complete `EmbeddingSpace`.
- Stable string primary keys and idempotent upserts.
- Document-scoped stale-vector cleanup after successful upsert; interrupted
  multi-request updates are replayable through the SQL outbox.
- Cosine search and paginated full inventory through the SDK query iterator.

```python
from selfmemo import MilvusVectorStore

# Open-source local database:
vectors = MilvusVectorStore.connect_local("~/.local/share/selfmemo/milvus.db")

# Self-hosted Milvus:
# vectors = MilvusVectorStore.connect_server("https://milvus.example.net:19530", token=secret)

# Zilliz Cloud:
# vectors = MilvusVectorStore.connect_cloud("https://cluster.region.zillizcloud.com:19530", token=secret)
```

Milvus Lite 3.2.2 is intended for local development and smaller workloads.
Its storage directory can be owned by only one process at a time, and writes
to the same collection must be serialized; the adapter serializes operations
within one instance but cannot coordinate independent processes. Lite does
not provide authentication or TLS, so it must not be exposed as an untrusted
network service. For production scale, use self-hosted Milvus or Zilliz Cloud.
The local Lite backend is tested in CI; live self-hosted and Zilliz Cloud
endpoints are not tested because they require separately provisioned services
and credentials.



### Optional Weaviate vector backend

Install with `pip install "selfmemo[vector-weaviate]"`. The Weaviate Python
v4 client is BSD-3-Clause and supports Python 3.10+. The adapter uses the
standard Weaviate collection/object/search APIs; it does not depend on
enterprise-only server features. Weaviate's open-source server code outside
its separately licensed `wl` tree is BSD-3-Clause.

`WeaviateVectorStore` supports:

- Embedded Weaviate with a persistent local data directory.
- A local self-hosted instance through HTTP and gRPC.
- Remote self-hosted HTTP(S) endpoints.
- Weaviate Cloud through HTTPS and API-key authentication.
- A separate self-provided-vector collection for each complete
  `EmbeddingSpace`, using cosine distance.
- Deterministic UUIDs, retry-safe object replacement, stale-chunk cleanup,
  vector search, and iterator-based full inventory for consistency audits.

```python
from selfmemo import WeaviateVectorStore

# Embedded local database:
vectors = WeaviateVectorStore.connect_embedded(
    "~/.local/share/selfmemo/weaviate",
    version="1.41.3",
)

# Existing local/self-hosted Weaviate server:
# vectors = WeaviateVectorStore.connect_local(host="127.0.0.1")

# Weaviate Cloud:
# vectors = WeaviateVectorStore.connect_cloud(
#     "cluster-name.weaviate.network", api_key=secret
# )
```

The server integration suite runs against Weaviate 1.41.3 in CI. A live
Weaviate Cloud test is not run because it requires a separately provisioned
cluster and user credentials. Document-scoped replacement/deletion currently
fails closed at 10,000 matching objects rather than silently truncating
cleanup. Embedded Weaviate is documented as an experimental deployment
option by upstream; use a managed or self-hosted server for production
multi-process workloads.

## Federated vector retrieval, routing, and replicas

Phase 1.19 adds dependency-free coordination across the registered open-source
VectorStore adapters. It does not add a new runtime dependency or a commercial
backend SDK.

### Federated search

`FederatedVectorStore` queries selected vector backends concurrently and
combines ranked results with N-way weighted Reciprocal Rank Fusion (RRF).
The default backend set includes primary and independent stores but excludes
replicas, preventing duplicate copies from being counted as independent
relevance signals. Explicit `backend_ids` can override that selection.
`search_with_report` returns backend successes, per-backend failures, and
candidate counts; partial results are returned when at least one backend
succeeds. If every backend fails, `FederatedSearchError.report` preserves
the complete failure report.

The fused score is an RRF rank score, not cosine similarity and not a
calibrated probability. Per-backend weights are optional and must be tuned
against a representative evaluation dataset.

```python
from selfmemo import BackendRegistry, FederatedVectorStore

registry = BackendRegistry()
# Register caller-created VectorStore instances with BackendDescriptor.
federated = FederatedVectorStore(
    registry,
    rrf_k=60,
    backend_weights={"local-qdrant": 1.0, "remote-weaviate": 0.8},
)
results, report = federated.search_with_report(
    query_vector,
    space=embedding_provider.space,
    limit=10,
)
```

### Health-aware routing and read failover

`VectorBackendRouter` reads from the unique highest-priority primary first,
then tries registered replicas in priority order when a read fails. Its
per-backend circuit breaker opens after a configurable number of failures,
waits for a cooldown, then permits a single half-open probe. Health state is
available through `router.health()`.

Writes and deletes are always directed to the configured primary. A failed
primary write is surfaced; the router never silently writes to a replica.
This avoids split-brain writes and implicit promotion without a consensus or
operator-controlled cutover protocol.

### Primary-first replica synchronization

`ReplicatedVectorStore` writes to the primary and then all registered
replicas. Replica failures raise `ReplicaSyncError` with per-replica details
after the primary operation has succeeded. Upserts and deletes are designed
for idempotent replay. When used with the existing SQLite durable outbox,
the pending operation remains retryable and reconciliation can repair
replicas after an outage. This is eventual consistency, not a distributed
transaction. Remote SQL adapters without the durable outbox do not gain
crash-safe retry guarantees merely by wrapping them here.

```python
from selfmemo import ReplicatedVectorStore, VectorBackendRouter

router = VectorBackendRouter(
    registry,
    failure_threshold=2,
    recovery_timeout_seconds=30,
)
vectors = ReplicatedVectorStore(registry, router=router)
# Pass vectors to RAGEngine with the embedding provider and authoritative
# SQLiteStore so vector-sync intent is durably recorded in the local outbox.
```

The coordinator is in-process. Circuit-breaker state is not shared across
processes, replica lag is not independently measured, and there is no
automatic primary promotion. Those guarantees require a distributed control
plane and are intentionally not inferred from local health signals.

## Phase 1.20 — Federated SQL retrieval and distributed coordination

Phase 1.20 adds dependency-free SQL backend federation, primary/replica read
routing, and database-backed cross-process leases. It reuses the existing
PostgreSQL, MySQL, and MariaDB adapters; no new runtime dependency or commercial
service is required.

### Federated lexical retrieval

`FederatedSQLSearch` queries registered SQL stores concurrently and fuses
their ranked lists using N-way weighted Reciprocal Rank Fusion (RRF). Replica
roles are excluded by default so replicated copies do not count as independent
evidence. `search_with_report` returns successful backend IDs, per-backend
errors, candidate counts, and whether the result is partial. All-backend
failure raises `FederatedSQLSearchError` with the same report.

The existing SQL adapter currently implements portable all-terms LIKE matching.
This phase federates that existing lexical contract; it does not claim native
PostgreSQL `tsvector` or MySQL `FULLTEXT` indexing. SQL engine scores are
never compared directly. Fused RRF scores are rank scores, not calibrated
relevance probabilities.

```python
from selfmemo import FederatedSQLSearch

search = FederatedSQLSearch(
    registry,
    rrf_k=60,
    backend_weights={"primary-pg": 1.0, "archive-mysql": 0.8},
)
results, report = search.search_with_report(
    "distributed retrieval", limit=10, candidate_limit=50,
)
```

### SQL primary/replica routing

`SQLBackendRouter` reads from the unique highest-priority primary first and
falls back to registered replicas on classified transient read failures. Its circuit breaker has a
configurable failure threshold and cooldown with a single half-open probe.
`health()` exposes the in-process breaker state.

Mutations always target the configured primary. Optional adapter capabilities (including the durable vector outbox and embedding-space inspection) are delegated to that primary. A replica fallback may return
stale data; the router does not claim synchronous replication, automatic
promotion, or write failover. Breaker state is process-local.

### Cross-process SQL leases

Each DBAPI SQL adapter creates a small `selfmemo_coordination_leases` table.
`SQLLeaseCoordinator` uses row-level locking and the database server clock
to acquire, renew, and release leases across independent processes connected
to the same database. Ownership changes increment a monotonic fencing token.

```python
from selfmemo import SQLLeaseCoordinator

coordinator = SQLLeaseCoordinator(primary_sql_store, owner_id="worker-01")
lease = coordinator.acquire("memory-reconciliation", ttl_seconds=30)
if lease is not None:
    try:
        # The protected resource must reject stale fencing tokens.
        run_reconciliation(fencing_token=lease.fencing_token)
    finally:
        coordinator.release(lease)
```

All workers must coordinate through the same SQL database and use unique owner
IDs. The lease token is a fencing primitive, not automatic fencing: protected
writes must persist and reject older tokens. The library does not claim
distributed consensus, automatic leader promotion, or cross-database atomicity.

## Phase 1.21 — durable SQL replication and native full-text retrieval

DBAPIStorageProvider now supports a durable SQL replication outbox. Primary document upserts/deletes and per-replica replication intents are written in the same SQL transaction. SQLReplicationEngine replays pending intents to registered SQL replicas using idempotent document upsert/delete operations, retains failures for retry, and acknowledges only the matching outbox revision. Delivery is at-least-once: a crash after a replica commit but before acknowledgement can cause a safe replay. This is not a distributed transaction and does not provide automatic primary promotion.

Native lexical retrieval is exposed as search_native(). PostgreSQL uses to_tsvector('simple', ...), plainto_tsquery, ts_rank, and a GIN expression index. MySQL and MariaDB use a FULLTEXT index and MATCH(...) AGAINST(... IN NATURAL LANGUAGE MODE). Tokenization, stopwords, and minimum token lengths remain database-engine-specific. Use FederatedSQLSearch(search_method="search_native") to combine native rankings across independent SQL backends with weighted Reciprocal Rank Fusion; raw engine scores are not compared directly.

The primary's replication outbox is durable, but replica delivery is asynchronous. Replica reads may remain stale until reconciliation succeeds. Delivery is at-least-once, not exactly-once, and no cross-database transaction is claimed. Phase 1.22 adds database-backed worker leases and replica-side fencing for safe concurrent reconciliation.

## Phase 1.22 — fenced SQL replication workers and lag observability

SQLReplicationEngine now coordinates each reconciliation invocation with a unique worker owner and a per-primary/replica lease stored in the primary SQL database. Competing workers connected through separate SQL connections cannot simultaneously own the same target lease. The worker renews the lease before each item and stops processing when renewal fails.

Before applying a batch, the worker advances a monotonically increasing fencing token on the replica. Each replica mutation then locks the corresponding fence row, checks the token, and applies the document upsert/delete in the same SQL transaction. A replica that has accepted a newer token rejects stale worker writes with StaleReplicationTokenError. This closes the stale-writer window after the newer token has been published to the replica; it does not make the lease database and replica database one atomic resource. If a former worker races before the new token is accepted by the replica, operations serialize according to the replica transaction lock.

SQLReplicationEngine.status() reports per-replica pending count, failed count, maximum retry attempts, and oldest pending age (calculated from the database server clock). SQLReplicationReport.lease_skipped distinguishes work skipped because another worker owns the target lease from actual replication failures.

```python
from selfmemo import SQLReplicationEngine

worker = SQLReplicationEngine(
    registry,
    primary_backend_id="primary-pg",
    lease_ttl_seconds=30,
)
report = worker.reconcile_pending(limit=100)
for target in worker.status():
    print(target.target_backend_id, target.pending_count,
          target.failed_count, target.oldest_pending_age_seconds)
print("replicated:", report.replicated, "lease skipped:", report.lease_skipped)
```

Worker IDs are unique per reconciliation invocation by default, including concurrent calls made through one engine instance. Fencing state is persisted on each replica in selfmemo_replication_fences. A replica must remain paired with the same primary/replication-group identity; replacing or restoring a replica from an older database snapshot also restores its fence state and requires operational review before workers resume.

The protocol provides per-target serialization and rejects stale tokens after fence advancement. It does not provide distributed consensus, exactly-once delivery, cross-database atomicity, automatic primary promotion, or zero-lag reads. Replication remains asynchronous and at-least-once; monitor lag and retry counts and alert on persistent failures.


## Phase 1.23 — SQL replica consistency audit and durable repair

DBAPI SQL stores expose `list_documents()` alongside the existing complete
chunk inventory. `SQLReplicationEngine.audit_replica_consistency()` compares
the authoritative primary inventory against each selected replica, including
document text, metadata, chunk IDs, chunk order, chunk text, and chunk metadata.
It reports missing documents, replica-only orphan documents, and documents
whose content or chunk inventory differs. It also flags dangling chunks that refer to no document; dangling chunks on a replica are queued for deletion, while corruption on the authoritative primary is reported for operator intervention. Empty-chunk documents are included.

The audit is read-only by default:

```python
report = worker.audit_replica_consistency()
for target in report.targets:
    print(
        target.target_backend_id,
        target.consistent,
        target.missing_document_ids,
        target.orphan_document_ids,
        target.mismatched_document_ids,
    )
```

With `repair=True`, discrepancies are converted into durable replication
outbox intents on the primary: missing or mismatched documents are queued as
upserts from the authoritative primary snapshot, while replica-only documents
are queued as deletes. This operation does not mutate replicas directly and
does not claim repair completion. The existing fenced worker applies the
intents; run a second audit to verify convergence:

```python
planned = worker.audit_replica_consistency(repair=True)
delivery = worker.reconcile_pending()
verified = worker.audit_replica_consistency()
assert verified.consistent
```

The audit compares complete inventories and therefore uses memory proportional
to the number of documents and chunks on the primary and selected replicas.
Run it as an operational maintenance task on large corpora. A successful audit
is a point-in-time comparison, not a distributed snapshot: concurrent writes
can occur between the primary and replica inventory reads. For authoritative
verification, quiesce writes or repeat the audit after replication catches up.
Repair is idempotently queued through the existing per-document outbox key and
remains subject to asynchronous at-least-once delivery, worker leases, and
replica-side fencing. No cross-database transaction or automatic promotion is
introduced.



### Vector outbox drain benchmark

The synthetic, dependency-free benchmark exercises the real SQLite outbox and
`RAGEngine.reconcile_pending` path while using deterministic embedding and
vector-store adapters:

```bash
python benchmarks/vector_outbox_drain.py --documents 1000 --chunks-per-document 4 --batch-size 16 --chunk-bytes 512
```

Vary `--batch-size`, `--claim-page-size`, `--chunks-per-document`, `--chunk-bytes`,
`--embedding-delay-ms`, and `--vector-delay-ms` to isolate orchestration,
payload-density, and adapter-latency effects. The JSON report includes document
and vector throughput, embedding/upsert call counts, reconciliation outcomes,
and Python-traced peak allocation. Outbox population is excluded from the
measured interval. The reconciler claims and processes bounded pages controlled by `claim_page_size` (default 32), independently of vector upsert `batch_size`, rather than loading the entire `limit` into memory. The effective page size is rounded up to a multiple of `batch_size` to avoid avoidable partial upsert batches. If a page records a failure or superseded acknowledgement, the invocation stops after finishing that page; a later invocation retries the remaining intents without immediately reclaiming the failed page. A single document's chunks remain indivisible. The benchmark is synthetic: it does not predict performance
of a specific embedding model or remote vector database, and tracemalloc does
not include native allocations or total process RSS. Each document remains an
atomic vector-store upsert.

## Phase 1.33 — bounded parallel SQL replica reconciliation

`SQLReplicationEngine.reconcile_pending()` can opt into parallel processing of independent replica targets:

```python
report = worker.reconcile_pending(
    limit=1000,
    parallel_targets=True,
    max_target_workers=4,
)
```

Parallel mode is disabled by default. It requires the primary provider and selected replica providers to be safe for concurrent calls. Work for one replica remains strictly sequential, preserving that target's outbox order, lease ownership, fencing token, and revision-checked acknowledgements. Only different replica targets run concurrently. The worker count is explicitly bounded (1–32) and capped by the number of targets in the current page. A single-replica deployment receives no parallel fan-out benefit.

`benchmarks/sql_replication_fanout.py` compares sequential and parallel reconciliation using deterministic synthetic providers and injected per-apply latency. CI validates full outbox drainage and compares elapsed time across 1, 2, 4, and 8 targets. This measures orchestration behavior, not actual SQL server or network throughput; production gains depend on replica count, provider concurrency safety, pool capacity, and real apply latency.

## Phase 1.34 — bounded transactional SQL replication batching

`SQLReplicationEngine.reconcile_pending()` supports opt-in batching within each replica target:

```python
report = worker.reconcile_pending(
    limit=1000,
    batch_size=16,
    parallel_targets=True,
    max_target_workers=4,
)
```

`batch_size` defaults to 1 and is bounded to 1–256. DB-API SQL providers apply each target batch in one transaction while locking/checking the replica fencing row once; the supplied mutations are applied in their original order. The primary acknowledges matching `(outbox_id, revision)` pairs in one transaction. Delivery remains at-least-once: if a batch commit outcome is ambiguous, replay is idempotent.

A failed atomic batch falls back to sequential per-item application so a poison event does not block valid neighboring events. Providers that implement neither batch method retain sequential behavior; exposing only one half of the batch contract is rejected. Custom batch providers must guarantee all-or-nothing apply semantics and preserve input order. Batch mode is opt-in; the default remains the single-item path.

`benchmarks/sql_replication_batching.py` measures live PostgreSQL-primary to MySQL/MariaDB-replica reconciliation for batch sizes 1, 4, 16, and 64. Document/outbox creation is excluded from the timed interval; fencing, replica apply, and primary acknowledgements are included. CI validates complete drainage and reports throughput rather than enforcing a synthetic speedup threshold. Results depend on the real database versions, hardware, network, pool capacity, payload size, and replica workload.

## Phase 1.35 — SQLite exact vector search versus HNSW benchmark

The current `SQLiteVectorStore.search_vectors()` is an exact full scan: it reads every vector in the selected embedding space, decodes JSON, computes cosine similarity in Python, and sorts the full candidate set. `benchmarks/sqlite_vector_search.py` compares this exact baseline with the Apache-2.0 `hnswlib` HNSW implementation using the exact top-k as ground truth.

Install the optional benchmark dependencies with `pip install numpy hnswlib`, then run:

```bash
python benchmarks/sqlite_vector_search.py --vector-counts 1000,5000,10000 --dimensions 384 --queries 20 --k 10 --ef-values 64,128,256,512,1024 --m-values 16,32 --ef-construction-values 200,400
```

The report includes exact and ANN p50/p95/p99 query latency, HNSW build time and serialized index size, and recall@k for each `ef_search`. This is benchmark-only: no ANN dependency or approximate behavior is added to the production SQLite vector store. An HNSW adapter would also need a durable rebuild/replay strategy because the SQLite rows and a separate native index cannot be committed atomically.

The CI parameter sweep compares `(M=16, ef_construction=200)` and `(M=32, ef_construction=400)` at `ef_search=64,128,256,512,1024`. Higher `ef_search` improves recall at the cost of query latency; higher `M` and `ef_construction` trade build time and index size for graph quality. No single configuration is selected until it meets the required recall on representative embedding distributions.

The benchmark also measures a cached NumPy exact-search path: vectors are decoded once into a float64 matrix, cosine scores are computed with native matrix multiplication, and top-k is selected with `argpartition` plus deterministic tie ordering. This path is exact (`recall@k=1.0`) and reports matrix memory plus the query-count break-even needed to amortize matrix construction. It is a benchmark candidate only; a production cache would need strict invalidation on vector upsert/delete and a bounded memory policy.


### SQLite exact top-k optimization

The SQLite vector store retains exact cosine search and deterministic ranking
(score descending, then chunk ID ascending), but no longer sorts every match.
It streams rows from SQLite and keeps only the requested top-k candidates in a
bounded heap. This reduces ranking work from O(N log N) to O(N log k) and
ranked-candidate memory from O(N) to O(k); the exact scan and O(N·D) similarity
work remain unchanged.

Compare the old full-sort baseline with the production heap path:

```bash
python benchmarks/sqlite_topk_heap.py --vector-counts 1000,5000,10000 --dimensions 64 --queries 20 --k 10
```

The benchmark checks exact ordered top-k parity and reports p50/p95/p99 latency
and Python-traced peak allocation. This is an exact-search optimization, not an
approximate index.


## Phase 1.58 — Batched semantic retrieval

`RAGEngine.search_semantic_batch()` embeds multiple query strings in one provider call and uses the optional `VectorStore.search_vectors_batch()` capability when available. This allows batch-capable stores such as `SQLiteVectorStore` to share one consistent read snapshot and bounded matrix-search pass across queries. Existing custom vector stores remain compatible: stores without the batch capability use the established single-query retrieval method.

```python
results_by_query = rag.search_semantic_batch(
    ["database replication", "vector search", "durable outbox"],
    limit=5,
)
```

The returned outer list preserves input query order; each inner list contains that query's ranked results. Empty input returns an empty list. The API validates query strings, embedding count/dimensions, and the vector store's batch result count.


## Phase 1.61 — Batched hybrid retrieval

`RAGEngine.search_hybrid_batch()` applies weighted Reciprocal Rank Fusion to multiple queries. Lexical retrieval remains query-scoped, while semantic embedding and any batch-capable vector-store search are issued through one semantic batch call. A `weight_resolver` may choose lexical and semantic weights independently for each query.

```python
results_by_query = rag.search_hybrid_batch(
    ["database replication", "vector search"],
    limit=5,
    weight_resolver=lambda query: (2.0, 1.0) if "database" in query else (1.0, 2.0),
)
```

The outer result list follows query order; each inner list contains that query's fused ranking. Existing vector stores without batch support retain the compatible single-query fallback.


## Local browser test console

Install the package, then start the dependency-free test console:

```bash
python -m pip install .
selfmemo-web --host 127.0.0.1 --port 8765 --data-dir ./.selfmemo-console --test-root ./tests
```

Open `http://127.0.0.1:8765`. The console is a technical test surface, not a customer-facing product. It calls the real Python APIs for persistent learning, memory lifecycle, evidence/claims, confidence/abstention, lexical RAG, and provider-neutral learning-augmented generation. Data is written to separate local SQLite databases under the selected data directory.

Security and test boundaries:
- The server accepts loopback bind addresses only, checks loopback clients and same-origin writes, has no CORS allowance, limits JSON request bodies, and exposes an explicit operation allowlist rather than arbitrary Python or filesystem execution.
- The built-in stores are opened locally. No telemetry, model download, or cloud service is started.
- Local generation requires an already-running llama.cpp OpenAI-compatible server on loopback. The console does not launch a model or accept remote inference endpoints.
- Semantic/vector retrieval and optional SQL/vector adapters require explicit provider construction and are marked unavailable until configured.
- Assessor names and correctness labels are caller-supplied values. The console does not authenticate reviewers or turn synthetic/manual inputs into independent truth labels.
- The existing capture/review/replay factuality runner remains the evaluation workflow; Stages 4 and 5 are not replaced by this UI.

The UI intentionally uses plain HTML/JavaScript and the Python standard library. No frontend build chain or additional runtime dependency is required.

Diagnostics are session-only and kept in a bounded in-memory buffer (250 entries);
they are never written to disk or SQLite. The console captures Python operation
failures and tracebacks, operation outcomes/durations, browser JavaScript errors,
unhandled promise rejections, and failed HTTP/network requests. Request IDs correlate
API and browser-side failures. Use **Copy JSON** or **Download JSON** in the
Session diagnostics panel to share a diagnostic bundle for debugging; **Clear**
removes the current in-memory buffer. Common credential fields and bearer tokens
are redacted. Request payloads and successful response bodies are not logged.


### Extended test-console coverage

The console also exposes the local backend/provider registries, raw SQLite vector
operations, retrieval evaluation for documents and memories, deterministic multimodal
pipeline fixtures, and model/runtime manifest creation and integrity checks.

Semantic RAG can be enabled with `rag.configure_fastembed` only when the
optional FastEmbed dependency and the requested model are already available in
the local cache. The console enforces `local_files_only=True`; it does not
download embedding models. Raw vector operations use explicitly supplied
vectors and must not be interpreted as semantic model output.

The multimodal fixture operation tests orchestration, partial failure handling,
and provenance only. It does not open or decode media. Retrieval evaluation
uses operator-supplied relevance IDs and reports retrieval metrics, not
factuality or hallucination rates. Factuality capture/review/replay and
PEFT/QLoRA training remain their existing CLI/operator workflows. Destructive
test-data operations require an explicit browser confirmation.


SQL replication is deliberately not exposed by the local console: the
`SQLReplicationEngine` requires a DBAPI storage provider implementing durable
replication journal, fencing, and lease contracts. The built-in `SQLiteStore`
does not implement that contract. PostgreSQL/MySQL/MariaDB replication must be
tested against an explicitly configured DBAPI backend, not a simulated SQLite
replica.


### Test Center

The browser Test Center can run fixed `unittest` groups from the configured
`--test-root`. It exposes group discovery and test execution without shell
commands or arbitrary module paths. The `all_fast` group combines the
allowlisted unit/contract groups. Live-service integrations, benchmark/stress
tests, network acquisition, the legacy capture workflow, and owner-controlled
review gates are intentionally excluded. Run the console from the repository
root or pass the tests directory explicitly.

### Browser E2E Playground

The console also exposes a browser-launched E2E scenario runner. Unlike the
unit Test Center, each named scenario executes a complete workflow against the
real Selfmemo core APIs using a fresh temporary SQLite workspace. The initial
scenarios cover correction persistence across reopen, memory persistence and
recall, SQLite/FTS RAG ingestion and retrieval, and evidence-gated abstention.
The browser receives per-step results, assertion outcomes, duration, and
failure tracebacks. Temporary scenario databases are removed after each run.

These scenarios validate the browser-to-HTTP-to-core-API path and real local
SQLite behavior. They do not claim to validate local model inference, semantic
embedding quality, physical hardware, independent human factuality review,
or hallucination reduction. Those remain separate owner-controlled validation
tasks. The runner exposes only fixed scenario identifiers; it accepts no
arbitrary code, paths, shell commands, or test module names.


Embedding-space lifecycle is available in the console: prepare a target provider,
dry-run and execute migration, compare two already indexed spaces with a
caller-supplied retrieval dataset, then explicitly cut over or roll back.
Cutover and rollback require browser confirmation. The deterministic
`fixture-hash` provider exists only to exercise this lifecycle; its vectors
are token hashes, not semantic embeddings and must not be used to claim
retrieval quality. For actual semantic retrieval, use a cached FastEmbed model.

Runtime manifest testing includes both manifest-integrity verification and
verification against the current bytes of the model/runtime files
(`runtime_manifest.verify_files`).
