"""Built-in RAG orchestration over pluggable lexical and semantic stores."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from collections.abc import Callable, Sequence
from numbers import Real
from uuid import uuid4

from .chunking import chunk_document
from .evaluation import BenchmarkRunner, EvaluationDataset
from .external import normalize_external_results
from .models import Chunk, ConsistencyReport, Document, EmbeddingMigrationReport, EmbeddingSpace, IngestReport, SearchResult, VectorRecord
from .ports import BatchVectorStore, EmbeddingProvider, RAGProvider, StorageProvider, VectorStore


def _validated_embedding_batch(values: object, *, expected_count: int, dimensions: int) -> tuple[tuple[float, ...], ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("embedding provider must return a sequence of vectors")
    if len(values) != expected_count:
        raise ValueError("embedding provider returned an unexpected number of vectors")
    batch: list[tuple[float, ...]] = []
    for index, vector in enumerate(values):
        if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
            raise TypeError(f"embedding vector at index {index} must be a sequence")
        if len(vector) != dimensions:
            raise ValueError(f"embedding vector at index {index} has dimension {len(vector)}; expected {dimensions}")
        converted: list[float] = []
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError("embedding values must be real numbers")
            try:
                finite = math.isfinite(value)
            except (OverflowError, TypeError, ValueError):
                finite = False
            if not finite:
                raise ValueError("embedding values must be finite")
            converted.append(float(value))
        if not any(value != 0.0 for value in converted):
            raise ValueError("zero vectors cannot be returned")
        batch.append(tuple(converted))
    return tuple(batch)


class RAGEngine:
    def __init__(self, store: StorageProvider, *, embedding_provider: EmbeddingProvider | None = None,
                 vector_store: VectorStore | None = None) -> None:
        if (embedding_provider is None) != (vector_store is None):
            raise ValueError("embedding_provider and vector_store must be configured together")
        self.store = store
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        active_reader = getattr(store, "get_active_embedding_space", None)
        active_space = active_reader() if callable(active_reader) else None
        if active_space is not None:
            if embedding_provider is None or embedding_provider.space != active_space:
                raise ValueError(
                    "configured embedding provider does not match the persisted active embedding space"
                )

    def _build_vector_records(self, chunks: Sequence[Chunk]) -> list[VectorRecord]:
        assert self.embedding_provider is not None
        embedded = self.embedding_provider.embed([chunk.text for chunk in chunks])
        vectors = _validated_embedding_batch(embedded, expected_count=len(chunks),
                                             dimensions=self.embedding_provider.space.dimensions)
        return [VectorRecord(chunk.document_id, chunk.id, self.embedding_provider.space,
                             vector, chunk.metadata, chunk.text)
                for chunk, vector in zip(chunks, vectors)]

    def add_document(self, document: Document, *, chunk_size: int = 800,
                     overlap: int = 120) -> IngestReport:
        chunks = chunk_document(document, chunk_size=chunk_size, overlap=overlap)
        succeeded = ["local"]
        errors: dict[str, str] = {}
        if self.embedding_provider is None or self.vector_store is None:
            self.store.upsert_document(document, chunks)
            return IngestReport(document.id, len(chunks), tuple(succeeded), errors)

        enqueue = getattr(self.store, "upsert_document_with_outbox", None)
        complete = getattr(self.store, "complete_vector_sync", None)
        fail = getattr(self.store, "fail_vector_sync", None)
        durable = callable(enqueue) and callable(complete) and callable(fail)
        item_id = revision = None
        if durable:
            item_id, revision = enqueue(document, chunks, self.embedding_provider.space)
        else:
            self.store.upsert_document(document, chunks)
        try:
            records = self._build_vector_records(chunks)
        except Exception as exc:
            errors["embedding"] = f"{type(exc).__name__}: {exc}"
            if durable:
                fail(item_id, revision, errors["embedding"])
        else:
            try:
                self.vector_store.upsert_vectors(records)
            except Exception as exc:
                errors["vector"] = f"{type(exc).__name__}: {exc}"
                if durable:
                    fail(item_id, revision, errors["vector"])
            else:
                succeeded.append("vector")
                if durable:
                    complete(item_id, revision)
        return IngestReport(document.id, len(chunks), tuple(succeeded), errors)

    def get_document(self, document_id: str) -> Document | None:
        return self.store.get_document(document_id)

    def delete_document(self, document_id: str) -> bool:
        if self.embedding_provider is None or self.vector_store is None:
            return self.store.delete_document(document_id)
        enqueue = getattr(self.store, "delete_document_with_outbox", None)
        complete = getattr(self.store, "complete_vector_sync", None)
        fail = getattr(self.store, "fail_vector_sync", None)
        if callable(enqueue) and callable(complete) and callable(fail):
            deleted, item_id, revision = enqueue(document_id, self.embedding_provider.space)
            try:
                self.vector_store.delete_document(document_id, space=self.embedding_provider.space)
            except Exception as exc:
                fail(item_id, revision, f"{type(exc).__name__}: {exc}")
            else:
                complete(item_id, revision)
            return deleted
        deleted = self.store.delete_document(document_id)
        self.vector_store.delete_document(document_id)
        return deleted

    def reconcile_pending(
        self, *, limit: int = 100, space: EmbeddingSpace | None = None,
        batch_size: int = 1, claim_page_size: int = 32,
        lease_seconds: float = 300.0,
    ) -> dict[str, int]:
        """Replay durable vector intents in bounded, ordered claim pages.

        claim_page_size bounds the number of outbox documents loaded at once;
        batch_size bounds the number of adjacent upserts embedded and sent in
        one vector call. The effective page size is rounded up to a multiple
        of batch_size so page boundaries do not create avoidable partial batches.
        Deletes are ordering barriers: an upsert page is flushed before each
        delete, and later upserts never overtake it. A page failure leaves its
        affected intents pending and stops this invocation from reclaiming them
        again; a later reconciliation call retries them. Stores with claim
        support use database-clock leases and monotonically increasing fencing
        tokens. A lease cannot fence late side effects inside vector backends
        without conditional-write support, so delivery remains at-least-once.

        The page bound is document-count based. A single document with a very
        large chunk payload remains indivisible because vector adapters replace
        all vectors for a document atomically.
        """
        if self.embedding_provider is None or self.vector_store is None:
            raise RuntimeError("reconciliation requires an embedding provider and vector store")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if (isinstance(claim_page_size, bool) or not isinstance(claim_page_size, int)
                or claim_page_size <= 0):
            raise ValueError("claim_page_size must be a positive integer")
        try:
            lease_duration = float(lease_seconds)
        except (OverflowError, TypeError, ValueError):
            lease_duration = math.inf
        if (isinstance(lease_seconds, bool) or not isinstance(lease_seconds, (int, float))
                or not math.isfinite(lease_duration) or lease_duration <= 0):
            raise ValueError("lease_seconds must be a positive finite number")
        pending = getattr(self.store, "pending_vector_sync", None)
        complete = getattr(self.store, "complete_vector_sync", None)
        fail = getattr(self.store, "fail_vector_sync", None)
        claim = getattr(self.store, "claim_vector_sync", None)
        renew = getattr(self.store, "renew_vector_sync_claim", None)
        complete_claimed = getattr(self.store, "complete_claimed_vector_sync", None)
        fail_claimed = getattr(self.store, "fail_claimed_vector_sync", None)
        release_claimed = getattr(self.store, "release_claimed_vector_sync", None)
        if not all(callable(method) for method in (pending, complete, fail)):
            raise RuntimeError("the configured document store does not provide a durable outbox")
        claim_methods = (claim, renew, complete_claimed, fail_claimed, release_claimed)
        claimed = all(callable(method) for method in claim_methods)
        if any(callable(method) for method in claim_methods) and not claimed:
            raise RuntimeError(
                "the configured document store provides an incomplete vector outbox claim contract"
            )
        worker_id = uuid4().hex if claimed else None
        report = {"attempted": 0, "succeeded": 0, "failed": 0, "superseded": 0}

        def renew_batch(batch: list[dict[str, object]]) -> bool:
            if not claimed:
                return True
            renewed: list[dict[str, object]] = []
            for item in batch:
                if renew(
                    item["id"], item["revision"], worker_id=item["claim_owner"],
                    fencing_token=item["claim_token"], lease_seconds=lease_duration,
                ):
                    renewed.append(item)
            if len(renewed) != len(batch):
                # Do not strand still-owned members of a batch until lease expiry
                # just because one member was reclaimed by another worker.
                for item in renewed:
                    release_claimed(
                        item["id"], item["revision"], worker_id=item["claim_owner"],
                        fencing_token=item["claim_token"],
                    )
                return False
            return True

        def acknowledge(item: dict[str, object]) -> None:
            if claimed:
                acknowledged = complete_claimed(
                    item["id"], item["revision"], worker_id=item["claim_owner"],
                    fencing_token=item["claim_token"],
                )
            else:
                acknowledged = complete(item["id"], item["revision"])
            if acknowledged:
                report["succeeded"] += 1
            else:
                report["superseded"] += 1

        def fail_items(batch: list[dict[str, object]], exc: Exception) -> None:
            message = f"{type(exc).__name__}: {exc}"
            for item in batch:
                if claimed:
                    failed = fail_claimed(
                        item["id"], item["revision"], message, worker_id=item["claim_owner"],
                        fencing_token=item["claim_token"],
                    )
                else:
                    failed = fail(item["id"], item["revision"], message)
                if failed:
                    report["failed"] += 1
                else:
                    report["superseded"] += 1

        def apply_upsert_batch(batch: list[dict[str, object]]) -> None:
            if not batch:
                return
            try:
                if any(item["space"] != self.embedding_provider.space for item in batch):
                    raise ValueError("outbox embedding space does not match configured provider")
                flattened: list[Chunk] = []
                for item in batch:
                    flattened.extend(
                        Chunk(id=entry["id"], document_id=entry["document_id"],
                              text=entry["text"], ordinal=entry["ordinal"],
                              metadata=entry.get("metadata", {}))
                        for entry in item["payload"]["chunks"]
                    )
                records = self._build_vector_records(flattened)
                if not renew_batch(batch):
                    report["superseded"] += len(batch)
                    return
                self.vector_store.upsert_vectors(records)
            except Exception as exc:
                fail_items(batch, exc)
            else:
                for item in batch:
                    acknowledge(item)

        def process_page(items: list[dict[str, object]]) -> None:
            batch: list[dict[str, object]] = []
            for item in items:
                if item["operation"] == "upsert":
                    if item["space"] != self.embedding_provider.space:
                        if batch:
                            apply_upsert_batch(batch)
                            batch = []
                        fail_items([item], ValueError(
                            "outbox embedding space does not match configured provider"
                        ))
                        continue
                    batch.append(item)
                    if len(batch) >= batch_size:
                        apply_upsert_batch(batch)
                        batch = []
                    continue

                # A delete (or unknown operation) is an ordering barrier. Never
                # let an upsert after it overtake this operation.
                if batch:
                    apply_upsert_batch(batch)
                    batch = []
                try:
                    if item["space"] != self.embedding_provider.space:
                        raise ValueError("outbox embedding space does not match configured provider")
                    if not renew_batch([item]):
                        report["superseded"] += 1
                        continue
                    if item["operation"] == "delete":
                        self.vector_store.delete_document(item["document_id"], space=item["space"])
                    else:
                        raise ValueError(f"unsupported outbox operation: {item['operation']}")
                except Exception as exc:
                    fail_items([item], exc)
                else:
                    acknowledge(item)

            if batch:
                apply_upsert_batch(batch)

        page_size = max(
            batch_size,
            ((claim_page_size + batch_size - 1) // batch_size) * batch_size,
        )
        remaining = limit
        while remaining:
            page_limit = min(page_size, remaining)
            items = (
                claim(worker_id=worker_id, limit=page_limit,
                      lease_seconds=lease_duration, space=space)
                if claimed else pending(limit=page_limit, space=space)
            )
            if not items:
                break
            report["attempted"] += len(items)
            failed_before = report["failed"]
            superseded_before = report["superseded"]
            process_page(items)
            page_count = len(items)
            del items
            remaining -= page_count
            # Failed/superseded rows may become eligible again immediately.
            # Stop after this page rather than retrying the same intent in a
            # tight loop; the next scheduled invocation owns the retry.
            if report["failed"] > failed_before or report["superseded"] > superseded_before:
                break
        return report

    def migrate_embedding_space(self, target_provider: EmbeddingProvider, *,
                                batch_size: int = 32, dry_run: bool = True) -> EmbeddingMigrationReport:
        """Copy the authoritative local corpus into a new namespace without switching search."""
        if self.embedding_provider is None or self.vector_store is None:
            raise RuntimeError("embedding migration requires a configured source embedding provider and vector store")
        if not callable(getattr(target_provider, "embed", None)) or not isinstance(
                getattr(target_provider, "space", None), EmbeddingSpace):
            raise TypeError("target_provider must implement the EmbeddingProvider contract")
        source_space = self.embedding_provider.space
        target_space = target_provider.space
        if source_space == target_space:
            raise ValueError("target embedding space must differ from the source space")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")

        list_chunks = getattr(self.store, "list_document_chunks", None)
        pending_reader = getattr(self.store, "pending_vector_sync", None)
        if not callable(list_chunks) or not callable(pending_reader):
            raise RuntimeError("migration requires local chunk inventory and durable outbox support")
        chunks = list_chunks()
        grouped: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            grouped.setdefault(chunk.document_id, []).append(chunk)
        document_ids = tuple(sorted(grouped))
        pending = pending_reader(limit=2_147_483_647, space=target_space)
        if pending:
            raise RuntimeError("target embedding space has pending outbox work; resolve it before migration")

        if dry_run:
            return EmbeddingMigrationReport(
                source_space, target_space, len(document_ids), len(chunks),
                dry_run=True,
            )

        migrated: list[str] = []
        errors: dict[str, str] = {}
        # A document is the vector-store replacement unit. Keep all its chunks
        # together because SQLiteVectorStore.upsert_vectors replaces that document
        # atomically within the selected embedding namespace.
        for offset in range(0, len(document_ids), batch_size):
            for document_id in document_ids[offset:offset + batch_size]:
                local_chunks = grouped[document_id]
                try:
                    embedded = target_provider.embed([chunk.text for chunk in local_chunks])
                    vectors = _validated_embedding_batch(
                        embedded, expected_count=len(local_chunks),
                        dimensions=target_space.dimensions,
                    )
                    records = [
                        VectorRecord(chunk.document_id, chunk.id, target_space, vector,
                                     chunk.metadata, chunk.text)
                        for chunk, vector in zip(local_chunks, vectors)
                    ]
                    self.vector_store.upsert_vectors(records)
                except Exception as exc:
                    errors[document_id] = f"{type(exc).__name__}: {exc}"
                else:
                    migrated.append(document_id)

        verification = None
        try:
            snapshot = self._inspect_vector_consistency(target_space)
            verification = ConsistencyReport(
                space=target_space,
                documents_checked=snapshot["documents_checked"],
                chunks_checked=len(snapshot["chunks"]),
                vectors_checked=len(snapshot["rows"]),
                missing_vectors=snapshot["missing"],
                orphan_vectors=snapshot["orphan"],
                stale_vectors=snapshot["stale"],
                corrupt_vectors=snapshot["corrupt"],
                pending_sync=len(pending_reader(limit=2_147_483_647, space=target_space)),
                remaining_missing_vectors=snapshot["missing"],
                remaining_orphan_vectors=snapshot["orphan"],
                remaining_stale_vectors=snapshot["stale"],
                remaining_corrupt_vectors=snapshot["corrupt"],
            )
        except Exception as exc:
            errors["verification"] = f"{type(exc).__name__}: {exc}"

        return EmbeddingMigrationReport(
            source_space, target_space, len(document_ids), len(chunks),
            tuple(migrated), errors, verification, dry_run=False, cutover=False,
        )

    def compare_embedding_spaces(self, dataset: EvaluationDataset,
                                 source_provider: EmbeddingProvider,
                                 target_provider: EmbeddingProvider, *,
                                 k: int = 5) -> dict[str, object]:
        """Benchmark two already-indexed spaces on identical relevance judgments."""
        if self.vector_store is None:
            raise RuntimeError("embedding-space comparison requires a vector store")
        if not isinstance(dataset, EvaluationDataset):
            raise TypeError("dataset must be an EvaluationDataset")
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")
        for provider in (source_provider, target_provider):
            if not callable(getattr(provider, "embed", None)) or not isinstance(
                    getattr(provider, "space", None), EmbeddingSpace):
                raise TypeError("both providers must implement the EmbeddingProvider contract")
            snapshot = self._inspect_vector_consistency(provider.space)
            if any(snapshot[key] for key in ("missing", "orphan", "stale", "corrupt")):
                raise RuntimeError(
                    f"embedding space {provider.space.model!r} is not consistent; "
                    "complete migration/repair before benchmarking"
                )
            pending_reader = getattr(self.store, "pending_vector_sync", None)
            if not callable(pending_reader):
                raise RuntimeError("comparison requires durable outbox inspection")
            if pending_reader(limit=1, space=provider.space):
                raise RuntimeError("resolve pending outbox work before benchmarking")

        def retriever(provider: EmbeddingProvider):
            def retrieve(query: str, limit: int):
                embedded = provider.embed([query])
                vector = _validated_embedding_batch(
                    embedded, expected_count=1, dimensions=provider.space.dimensions
                )[0]
                return self.vector_store.search_vectors(
                    vector, space=provider.space, limit=limit
                )
            return retrieve

        return BenchmarkRunner().run(
            dataset,
            {
                f"{source_provider.space.provider}:{source_provider.space.model}:{source_provider.space.version}":
                    retriever(source_provider),
                f"{target_provider.space.provider}:{target_provider.space.model}:{target_provider.space.version}":
                    retriever(target_provider),
            },
            k=k,
        )

    def cutover_embedding_space(self, target_provider: EmbeddingProvider) -> ConsistencyReport:
        """Persist and activate a target space only after a clean full-corpus audit."""
        if self.embedding_provider is None or self.vector_store is None:
            raise RuntimeError("cutover requires an active embedding provider and vector store")
        if not isinstance(getattr(target_provider, "space", None), EmbeddingSpace):
            raise TypeError("target_provider must expose a valid EmbeddingSpace")
        if not callable(getattr(target_provider, "embed", None)):
            raise TypeError("target_provider must implement embed")
        if target_provider.space == self.embedding_provider.space:
            raise ValueError("target embedding space is already active")
        snapshot = self._inspect_vector_consistency(target_provider.space)
        pending_reader = getattr(self.store, "pending_vector_sync", None)
        activate = getattr(self.store, "set_active_embedding_space", None)
        if not callable(pending_reader) or not callable(activate):
            raise RuntimeError("cutover requires persistent active-space and outbox support")
        pending_count = len(pending_reader(limit=2_147_483_647, space=target_provider.space))
        report = ConsistencyReport(
            space=target_provider.space,
            documents_checked=snapshot["documents_checked"],
            chunks_checked=len(snapshot["chunks"]),
            vectors_checked=len(snapshot["rows"]),
            missing_vectors=snapshot["missing"],
            orphan_vectors=snapshot["orphan"],
            stale_vectors=snapshot["stale"],
            corrupt_vectors=snapshot["corrupt"],
            pending_sync=pending_count,
            remaining_missing_vectors=snapshot["missing"],
            remaining_orphan_vectors=snapshot["orphan"],
            remaining_stale_vectors=snapshot["stale"],
            remaining_corrupt_vectors=snapshot["corrupt"],
        )
        if not report.is_consistent:
            raise RuntimeError("cutover refused: target embedding space failed consistency verification")
        activate(target_provider.space)
        self.embedding_provider = target_provider
        return report

    def rollback_embedding_space(self, previous_provider: EmbeddingProvider) -> ConsistencyReport:
        """Switch back only when the previous namespace still matches local documents."""
        if self.embedding_provider is None or self.vector_store is None:
            raise RuntimeError("rollback requires an active embedding provider and vector store")
        if not callable(getattr(previous_provider, "embed", None)) or not isinstance(
                getattr(previous_provider, "space", None), EmbeddingSpace):
            raise TypeError("previous_provider must implement the EmbeddingProvider contract")
        if previous_provider.space == self.embedding_provider.space:
            raise ValueError("previous embedding space is already active")
        snapshot = self._inspect_vector_consistency(previous_provider.space)
        pending_reader = getattr(self.store, "pending_vector_sync", None)
        activate = getattr(self.store, "set_active_embedding_space", None)
        if not callable(pending_reader) or not callable(activate):
            raise RuntimeError("rollback requires persistent active-space and outbox support")
        pending_count = len(pending_reader(limit=2_147_483_647, space=previous_provider.space))
        report = ConsistencyReport(
            space=previous_provider.space,
            documents_checked=snapshot["documents_checked"],
            chunks_checked=len(snapshot["chunks"]),
            vectors_checked=len(snapshot["rows"]),
            missing_vectors=snapshot["missing"],
            orphan_vectors=snapshot["orphan"],
            stale_vectors=snapshot["stale"],
            corrupt_vectors=snapshot["corrupt"],
            pending_sync=pending_count,
            remaining_missing_vectors=snapshot["missing"],
            remaining_orphan_vectors=snapshot["orphan"],
            remaining_stale_vectors=snapshot["stale"],
            remaining_corrupt_vectors=snapshot["corrupt"],
        )
        if not report.is_consistent:
            raise RuntimeError("rollback refused: previous embedding space is not consistent")
        activate(previous_provider.space)
        self.embedding_provider = previous_provider
        return report

    def _inspect_vector_consistency(self, space: EmbeddingSpace) -> dict[str, object]:
        list_chunks = getattr(self.store, "list_document_chunks", None)
        list_vectors = getattr(self.vector_store, "list_vectors", None)
        if not callable(list_chunks) or not callable(list_vectors):
            raise RuntimeError("consistency audit requires list_document_chunks and list_vectors support")

        chunks = list_chunks()
        rows = list_vectors(space=space)
        # Chunk IDs are scoped to their owning document. Keep the same
        # composite identity used by vector stores and retrieval fusion.
        expected = {(chunk.document_id, chunk.id): chunk for chunk in chunks}
        actual = {
            (str(row["document_id"]), str(row["chunk_id"])): row for row in rows
        }
        missing: set[tuple[str, str]] = set()
        orphan: set[tuple[str, str]] = set()
        stale: set[tuple[str, str]] = set()
        corrupt: set[tuple[str, str]] = set()
        affected_documents: set[str] = set()

        for identity, chunk in expected.items():
            row = actual.get(identity)
            if row is None:
                missing.add(identity)
                affected_documents.add(chunk.document_id)
                continue
            row_corrupt = False
            try:
                vector = json.loads(str(row["vector_json"]))
                metadata = json.loads(str(row["metadata_json"]))
                if (not isinstance(vector, list) or len(vector) != space.dimensions
                        or not isinstance(metadata, dict)):
                    row_corrupt = True
                else:
                    numeric = []
                    for value in vector:
                        if isinstance(value, bool) or not isinstance(value, Real):
                            row_corrupt = True
                            break
                        number = float(value)
                        if not math.isfinite(number):
                            row_corrupt = True
                            break
                        numeric.append(number)
                    if not row_corrupt and not any(value != 0.0 for value in numeric):
                        row_corrupt = True
            except (TypeError, ValueError, json.JSONDecodeError, OverflowError):
                row_corrupt = True
            if row_corrupt:
                corrupt.add(identity)
                affected_documents.add(chunk.document_id)
                affected_documents.add(str(row["document_id"]))
                continue
            if (row["document_id"] != chunk.document_id
                    or row["text"] != chunk.text or metadata != chunk.metadata):
                stale.add(identity)
                affected_documents.add(chunk.document_id)
                affected_documents.add(str(row["document_id"]))

        for identity, row in actual.items():
            if identity not in expected:
                orphan.add(identity)
                affected_documents.add(str(row["document_id"]))

        # Public report fields retain their chunk-ID shape. Duplicate IDs are
        # intentionally repeated so issue counts remain accurate across docs.
        def report_chunk_ids(identities: set[tuple[str, str]]) -> tuple[str, ...]:
            return tuple(chunk_id for _, chunk_id in sorted(identities))

        return {
            "chunks": chunks, "rows": rows, "missing": report_chunk_ids(missing),
            "orphan": report_chunk_ids(orphan), "stale": report_chunk_ids(stale),
            "corrupt": report_chunk_ids(corrupt),
            "missing_identities": tuple(sorted(missing)),
            "orphan_identities": tuple(sorted(orphan)),
            "stale_identities": tuple(sorted(stale)),
            "corrupt_identities": tuple(sorted(corrupt)),
            "affected_documents": tuple(sorted(affected_documents)),
            "documents_checked": len({chunk.document_id for chunk in chunks}),
        }

    def audit_vector_consistency(self, *, space: EmbeddingSpace | None = None,
                                 repair: bool = False, limit: int = 1000) -> ConsistencyReport:
        """Audit one embedding namespace; repairs are opt-in and verified by a second scan."""
        if self.embedding_provider is None or self.vector_store is None:
            raise RuntimeError("consistency audit requires an embedding provider and vector store")
        selected_space = space or self.embedding_provider.space
        if not isinstance(selected_space, EmbeddingSpace):
            raise TypeError("space must be an EmbeddingSpace")
        if repair and selected_space != self.embedding_provider.space:
            raise ValueError("repair requires the configured embedding provider to match the audited space")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        pending_reader = getattr(self.store, "pending_vector_sync", None)
        if not callable(pending_reader):
            raise RuntimeError("consistency audit requires durable outbox inspection")

        if repair:
            replay = self.reconcile_pending(limit=limit, space=selected_space)
        else:
            replay = {"failed": 0}
        initial = self._inspect_vector_consistency(selected_space)
        pending_count = len(pending_reader(limit=limit, space=selected_space))
        repaired: list[str] = []
        errors: dict[str, str] = {}

        if repair and pending_count:
            errors["outbox"] = (
                f"{pending_count} pending operation(s) remain; repair was withheld "
                "to avoid racing unresolved synchronization intents"
            )
        elif repair:
            chunks_by_document: dict[str, list[Chunk]] = {}
            for chunk in initial["chunks"]:
                chunks_by_document.setdefault(chunk.document_id, []).append(chunk)
            for document_id in initial["affected_documents"]:
                try:
                    local_chunks = chunks_by_document.get(document_id, [])
                    if local_chunks:
                        records = self._build_vector_records(local_chunks)
                        self.vector_store.upsert_vectors(records)
                    else:
                        self.vector_store.delete_document(document_id, space=selected_space)
                    repaired.append(document_id)
                except Exception as exc:
                    errors[document_id] = f"{type(exc).__name__}: {exc}"

        final = self._inspect_vector_consistency(selected_space) if repair else initial
        final_pending = len(pending_reader(limit=limit, space=selected_space))
        if repair and replay["failed"] and final_pending:
            errors.setdefault("outbox", f"{replay['failed']} pending operation(s) failed reconciliation")

        return ConsistencyReport(
            space=selected_space,
            documents_checked=initial["documents_checked"],
            chunks_checked=len(initial["chunks"]),
            vectors_checked=len(initial["rows"]),
            missing_vectors=initial["missing"],
            orphan_vectors=initial["orphan"],
            stale_vectors=initial["stale"],
            corrupt_vectors=initial["corrupt"],
            pending_sync=final_pending,
            repaired_documents=tuple(repaired),
            repair_errors=errors,
            remaining_missing_vectors=final["missing"],
            remaining_orphan_vectors=final["orphan"],
            remaining_stale_vectors=final["stale"],
            remaining_corrupt_vectors=final["corrupt"],
            repair_requested=repair,
            missing_vector_identities=initial["missing_identities"],
            orphan_vector_identities=initial["orphan_identities"],
            stale_vector_identities=initial["stale_identities"],
            corrupt_vector_identities=initial["corrupt_identities"],
            remaining_missing_vector_identities=final["missing_identities"],
            remaining_orphan_vector_identities=final["orphan_identities"],
            remaining_stale_vector_identities=final["stale_identities"],
            remaining_corrupt_vector_identities=final["corrupt_identities"],
        )

    def vector_sync_status(self) -> dict[str, int]:
        status = getattr(self.store, "vector_sync_status", None)
        if not callable(status):
            raise RuntimeError("the configured document store does not provide a durable outbox")
        return status()

    def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        return self.store.search(query, limit=limit)

    @staticmethod
    def _rrf_fuse(
        lexical: Sequence[SearchResult],
        semantic: Sequence[SearchResult],
        *,
        limit: int,
        lexical_weight: float,
        semantic_weight: float,
        rrf_k: int,
    ) -> list[SearchResult]:
        """Fuse ranked lists without comparing incomparable backend score scales."""
        fused: dict[tuple[str, str], dict[str, object]] = {}

        for source_name, results, weight in (
            ("lexical", lexical, lexical_weight),
            ("semantic", semantic, semantic_weight),
        ):
            seen: set[tuple[str, str]] = set()
            rank = 0
            for result in results:
                key = (result.document_id, result.chunk_id)
                if key in seen:
                    continue
                seen.add(key)
                # RRF ranks unique candidates, not raw backend rows. A repeated
                # chunk must not consume a rank and penalize later candidates.
                rank += 1
                contribution = weight / (rrf_k + rank)
                current = fused.get(key)
                if current is None:
                    fused[key] = {
                        "result": result,
                        "score": contribution,
                        "sources": {source_name},
                        "best_rank": rank,
                    }
                else:
                    current["score"] = float(current["score"]) + contribution
                    current["sources"].add(source_name)
                    current["best_rank"] = min(int(current["best_rank"]), rank)

        ranked = sorted(
            fused.items(),
            key=lambda item: (
                -float(item[1]["score"]),
                int(item[1]["best_rank"]),
                item[0][0],
                item[0][1],
            ),
        )
        output: list[SearchResult] = []
        for (document_id, chunk_id), entry in ranked[:limit]:
            result = entry["result"]
            sources = "+".join(sorted(entry["sources"]))
            output.append(SearchResult(
                document_id=document_id,
                chunk_id=chunk_id,
                text=result.text,
                score=float(entry["score"]),
                metadata=result.metadata,
                source=f"hybrid:{sources}",
            ))
        return output

    def search_hybrid(
        self,
        query: str,
        *,
        limit: int = 5,
        candidate_limit: int | None = None,
        lexical_weight: float = 1.0,
        semantic_weight: float = 1.0,
        rrf_k: int = 60,
        weight_resolver: Callable[[str], tuple[float, float]] | None = None,
        parallel: bool = False,
    ) -> list[SearchResult]:
        """Combine lexical FTS and vector rankings using weighted RRF.

        An optional resolver can select (lexical_weight, semantic_weight) per
        query; applications own and evaluate that query-dependent policy.

        Set parallel=True only when the lexical store, embedding provider, and
        vector store are safe for concurrent calls. The lexical branch and the
        embedding-plus-vector branch then execute concurrently. Sequential
        execution remains the default for thread-affine adapters such as a
        SQLite connection created on another thread.
        """
        if not isinstance(parallel, bool):
            raise TypeError("parallel must be a boolean")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if candidate_limit is None:
            candidate_limit = max(limit * 4, 20)
        if isinstance(candidate_limit, bool) or not isinstance(candidate_limit, int) or candidate_limit < limit:
            raise ValueError("candidate_limit must be an integer greater than or equal to limit")
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer")
        if weight_resolver is not None:
            if not callable(weight_resolver):
                raise TypeError("weight_resolver must be callable")
            resolved = weight_resolver(query)
            if not isinstance(resolved, (tuple, list)) or len(resolved) != 2:
                raise TypeError("weight_resolver must return (lexical_weight, semantic_weight)")
            lexical_weight, semantic_weight = resolved
        for name, weight in (("lexical_weight", lexical_weight),
                             ("semantic_weight", semantic_weight)):
            if isinstance(weight, bool) or not isinstance(weight, Real):
                raise TypeError(f"{name} must be a real number")
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.embedding_provider is None or self.vector_store is None:
            raise RuntimeError("hybrid search requires an embedding provider and vector store")

        if parallel:
            # The two retrieval branches are independent. Keep the executor
            # query-scoped and bounded: one worker per branch, no global pool.
            with ThreadPoolExecutor(
                max_workers=2, thread_name_prefix="selfmemo-hybrid"
            ) as executor:
                lexical_future = executor.submit(
                    self.store.search, query, limit=candidate_limit
                )
                semantic_future = executor.submit(
                    self.search_semantic, query, limit=candidate_limit
                )
                lexical = lexical_future.result()
                semantic = semantic_future.result()
        else:
            lexical = self.store.search(query, limit=candidate_limit)
            semantic = self.search_semantic(query, limit=candidate_limit)
        return self._rrf_fuse(
            lexical, semantic, limit=limit,
            lexical_weight=float(lexical_weight),
            semantic_weight=float(semantic_weight),
            rrf_k=rrf_k,
        )

    def search_hybrid_batch(
        self,
        queries: Sequence[str],
        *,
        limit: int = 5,
        candidate_limit: int | None = None,
        lexical_weight: float = 1.0,
        semantic_weight: float = 1.0,
        rrf_k: int = 60,
        weight_resolver: Callable[[str], tuple[float, float]] | None = None,
    ) -> list[list[SearchResult]]:
        """Fuse lexical and semantic results for multiple queries.

        Lexical retrieval remains query-scoped. Semantic embedding and any
        batch-capable vector-store retrieval are performed through one batch API.
        """
        if self.embedding_provider is None or self.vector_store is None:
            raise RuntimeError("hybrid search requires an embedding provider and vector store")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if candidate_limit is None:
            candidate_limit = max(limit * 4, 20)
        if (isinstance(candidate_limit, bool) or not isinstance(candidate_limit, int)
                or candidate_limit < limit):
            raise ValueError("candidate_limit must be an integer greater than or equal to limit")
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer")
        if isinstance(queries, (str, bytes)):
            raise TypeError("queries must be a sequence of query strings")
        raw_queries = list(queries)
        for index, query in enumerate(raw_queries):
            if not isinstance(query, str) or not query.strip():
                raise ValueError(f"query at index {index} must be a non-empty string")
        if not raw_queries:
            return []
        if weight_resolver is not None and not callable(weight_resolver):
            raise TypeError("weight_resolver must be callable")

        resolved_weights: list[tuple[float, float]] = []
        for query in raw_queries:
            weights: object = (
                weight_resolver(query)
                if weight_resolver is not None
                else (lexical_weight, semantic_weight)
            )
            if not isinstance(weights, (tuple, list)) or len(weights) != 2:
                raise TypeError("weight_resolver must return (lexical_weight, semantic_weight)")
            converted = []
            for name, weight in zip(("lexical_weight", "semantic_weight"), weights):
                if isinstance(weight, bool) or not isinstance(weight, Real):
                    raise TypeError(f"{name} must be a real number")
                if not math.isfinite(weight) or weight <= 0:
                    raise ValueError(f"{name} must be finite and positive")
                converted.append(float(weight))
            resolved_weights.append((converted[0], converted[1]))

        lexical_results = [
            self.store.search(query, limit=candidate_limit)
            for query in raw_queries
        ]
        semantic_results = self.search_semantic_batch(
            raw_queries, limit=candidate_limit
        )
        return [
            self._rrf_fuse(
                lexical, semantic, limit=limit,
                lexical_weight=weights[0], semantic_weight=weights[1],
                rrf_k=rrf_k,
            )
            for lexical, semantic, weights in zip(
                lexical_results, semantic_results, resolved_weights
            )
        ]

    def search_semantic(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        if self.embedding_provider is None or self.vector_store is None:
            raise RuntimeError("semantic search requires an embedding provider and vector store")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        vectors = _validated_embedding_batch(self.embedding_provider.embed([query]),
                                             expected_count=1,
                                             dimensions=self.embedding_provider.space.dimensions)
        return self.vector_store.search_vectors(vectors[0], space=self.embedding_provider.space,
                                                limit=limit)


    def search_semantic_batch(
        self, queries: Sequence[str], *, limit: int = 5
    ) -> list[list[SearchResult]]:
        """Embed and retrieve multiple semantic queries in one bounded batch.

        Vector stores exposing the optional search_vectors_batch capability
        receive one batch call. Other VectorStore implementations remain
        compatible through the existing single-query method.
        """
        if self.embedding_provider is None or self.vector_store is None:
            raise RuntimeError("semantic search requires an embedding provider and vector store")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if isinstance(queries, (str, bytes)):
            raise TypeError("queries must be a sequence of query strings")
        raw_queries = list(queries)
        if not raw_queries:
            return []
        for index, query in enumerate(raw_queries):
            if not isinstance(query, str) or not query.strip():
                raise ValueError(f"query at index {index} must be a non-empty string")

        vectors = _validated_embedding_batch(
            self.embedding_provider.embed(raw_queries),
            expected_count=len(raw_queries),
            dimensions=self.embedding_provider.space.dimensions,
        )
        if isinstance(self.vector_store, BatchVectorStore):
            results = self.vector_store.search_vectors_batch(
                vectors, space=self.embedding_provider.space, limit=limit
            )
            if isinstance(results, (str, bytes)) or not isinstance(results, Sequence):
                raise TypeError("vector store batch search must return a sequence of result lists")
            if len(results) != len(raw_queries):
                raise ValueError("vector store batch search returned an unexpected result count")
            return [list(result_set) for result_set in results]

        return [
            self.vector_store.search_vectors(
                vector, space=self.embedding_provider.space, limit=limit
            )
            for vector in vectors
        ]

    @staticmethod
    def search_external(provider: RAGProvider, query: str, *, limit: int = 5) -> list[SearchResult]:
        return normalize_external_results(provider.retrieve(query, limit=limit))
