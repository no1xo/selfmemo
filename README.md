# selfmemo

A local-first, provider-independent memory, RAG, context assembly, and multimodal foundation.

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

## Phase 1.8 — Provider registry and capability discovery
- ProviderCapability describes an operation, modalities, supported media types, and optional model identifiers.
- ProviderDescriptor gives each adapter a stable provider ID, display name, version, and declared capabilities.
- ProviderRegistry supports explicit registration, replacement, lookup, removal, and deterministic capability queries.
- Capability discovery can filter by operation, modality, media type, and model ID. Empty media/model constraints mean no advertised restriction, not guaranteed runtime compatibility.
- The registry is thread-safe and never invokes, loads, downloads, or automatically selects a provider.
- Concrete adapters remain optional and are responsible for implementing the existing OCR, document, generation, or multimodal protocols.

### Registry usage

    from selfmemo import ProviderCapability, ProviderDescriptor, ProviderRegistry

    registry = ProviderRegistry()
    descriptor = ProviderDescriptor(
        provider_id="local.tesseract",
        display_name="Tesseract OCR",
        version="5",
        capabilities=(
            ProviderCapability(
                "ocr.extract",
                modalities=("image", "document"),
                media_types=("image/png", "application/pdf"),
            ),
        ),
    )
    registry.register(descriptor, provider=my_ocr_adapter)
    matches = registry.find("ocr.extract", modality="image", media_type="image/png")

my_ocr_adapter is an application-supplied implementation of OCRProvider; the core does not include Tesseract.

### Provider adapter base
- ProviderAdapterBase provides a synchronous execution boundary with explicit open/close lifecycle and context-manager support.
- ProviderExecutionPolicy validates timeout and bounded retry/backoff settings.
- ProviderExecutionError normalizes provider ID, operation, stable error code, retryability, and attempt count.
- TimeoutError and ConnectionError are classified as retryable; unknown exceptions are non-retryable unless an adapter raises ProviderExecutionError with an explicit classification.
- Closing waits for in-flight calls to finish, then releases adapter-owned resources once. Calls after closing begins are rejected.
- The configured timeout is passed to the concrete adapter. Python cannot safely terminate arbitrary blocked synchronous code; each adapter must enforce its timeout in its HTTP client, subprocess, or model runtime.
- The base class does not implement OCR/model protocols, load models, or perform network access. Concrete adapters expose the relevant protocol methods and delegate execution through this base.

### Adapter base usage

    from selfmemo import (
        ProviderAdapterBase, ProviderCapability, ProviderDescriptor,
        ProviderExecutionPolicy,
    )

    class MyAdapter(ProviderAdapterBase):
        def _invoke(self, operation, request, *, timeout_seconds):
            # Dispatch to the backend and enforce timeout_seconds there.
            return backend_call(operation, request, timeout=timeout_seconds)

        def _close(self):
            backend.close()

    descriptor = ProviderDescriptor(
        "local.example", "Example adapter", "1",
        (ProviderCapability("ocr.extract"),),
    )
    adapter = MyAdapter(
        descriptor,
        execution_policy=ProviderExecutionPolicy(
            timeout_seconds=20, max_attempts=2,
        ),
    )
    result = adapter.execute("ocr.extract", request)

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
