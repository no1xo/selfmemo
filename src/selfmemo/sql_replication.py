"""Fenced, crash-safe SQL primary-to-replica replication.

Primary mutations and outbox intents share one transaction. Workers coordinate
through database-backed leases, publish monotonically increasing fencing
tokens to each replica before applying work, and use target-side atomic checks.
Delivery remains at-least-once and cross-database transactions are not claimed.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Real
from typing import Sequence
from uuid import uuid4

from .backends import BackendRegistry
from .models import Chunk, Document
from .sql_federation import SQLLeaseCoordinator


@dataclass(frozen=True, slots=True)
class SQLReplicationFailure:
    item_id: int
    target_backend_id: str
    error: str


@dataclass(frozen=True, slots=True)
class SQLReplicationTargetStatus:
    target_backend_id: str
    pending_count: int
    failed_count: int
    max_attempts: int
    oldest_pending_age_seconds: float


@dataclass(frozen=True, slots=True)
class SQLReplicationReport:
    scanned: int
    replicated: int
    failed: int
    superseded: int
    failures: tuple[SQLReplicationFailure, ...]
    lease_skipped: int = 0


@dataclass(frozen=True, slots=True)
class SQLReplicationBootstrapReport:
    run_id: str
    target_backend_id: str
    status: str
    phase: str
    verification_watermark: int | None
    consistent: bool


@dataclass(frozen=True, slots=True)
class SQLReplicaConsistencyStatus:
    target_backend_id: str
    checked_documents: int
    missing_document_ids: tuple[str, ...]
    orphan_document_ids: tuple[str, ...]
    mismatched_document_ids: tuple[str, ...]
    primary_dangling_chunk_document_ids: tuple[str, ...] = ()
    replica_dangling_chunk_document_ids: tuple[str, ...] = ()
    queued_upserts: int = 0
    queued_deletes: int = 0

    @property
    def consistent(self) -> bool:
        return not (
            self.missing_document_ids or self.orphan_document_ids
            or self.mismatched_document_ids
            or self.primary_dangling_chunk_document_ids
            or self.replica_dangling_chunk_document_ids
        )


@dataclass(frozen=True, slots=True)
class SQLReplicaConsistencyReport:
    targets: tuple[SQLReplicaConsistencyStatus, ...]
    repair_requested: bool

    @property
    def consistent(self) -> bool:
        return all(item.consistent for item in self.targets)

    @property
    def queued_upserts(self) -> int:
        return sum(item.queued_upserts for item in self.targets)

    @property
    def queued_deletes(self) -> int:
        return sum(item.queued_deletes for item in self.targets)


class SQLReplicationEngine:
    """Replicate SQL primary mutations using per-target leases and fencing.

    A worker lease is acquired on the primary. Its token is first advanced on
    the replica, then checked in the same replica transaction as each document
    mutation. Once a newer token is accepted by that replica, older workers
    cannot apply further mutations. A crash after replica commit but before
    primary acknowledgement causes a safe at-least-once replay.
    """

    def __init__(
        self,
        registry: BackendRegistry,
        *,
        primary_backend_id: str | None = None,
        worker_id: str | None = None,
        lease_ttl_seconds: float = 30.0,
    ) -> None:
        if not isinstance(registry, BackendRegistry):
            raise TypeError("registry must be a BackendRegistry")
        if (isinstance(lease_ttl_seconds, bool) or not isinstance(lease_ttl_seconds, Real)
                or not math.isfinite(lease_ttl_seconds) or lease_ttl_seconds <= 0):
            raise ValueError("lease_ttl_seconds must be finite and positive")
        if worker_id is None:
            worker_id = "sql-repl-" + uuid4().hex
        if not isinstance(worker_id, str) or not worker_id.strip() or len(worker_id) > 255:
            raise ValueError("worker_id must be a non-empty string of at most 255 characters")
        primary = registry.resolve("sql", primary_backend_id)
        for name in (
            "upsert_document_with_replication_outbox",
            "delete_document_with_replication_outbox",
            "pending_replication", "complete_replication", "fail_replication",
            "acquire_coordination_lease", "renew_coordination_lease",
            "release_coordination_lease", "replication_status",
        ):
            if not callable(getattr(primary.provider, name, None)):
                raise TypeError(f"primary backend does not support {name}")
        self.registry = registry
        self.primary_backend_id = primary.descriptor.backend_id
        self.primary = primary.provider
        self.worker_id = worker_id.strip()
        self.lease_ttl_seconds = float(lease_ttl_seconds)

    def _targets(self, target_backend_ids: Sequence[str] | None = None) -> tuple[str, ...]:
        if target_backend_ids is None:
            ids = tuple(item.descriptor.backend_id for item in self.registry.list(kind="sql", role="replica"))
        else:
            if isinstance(target_backend_ids, (str, bytes)):
                raise TypeError("target_backend_ids must be a sequence")
            ids = tuple(target_backend_ids)
        if not ids:
            raise ValueError("at least one SQL replica must be registered or selected")
        if any(not isinstance(backend_id, str) or not backend_id.strip() for backend_id in ids):
            raise ValueError("target_backend_ids must contain non-empty strings")
        resolved = []
        for backend_id in ids:
            entry = self.registry.require("sql", backend_id)
            canonical_id = entry.descriptor.backend_id
            if canonical_id == self.primary_backend_id or entry.descriptor.role != "replica":
                raise ValueError(f"target {backend_id!r} is not a distinct SQL replica")
            for name in ("advance_replication_fence", "apply_replication_fenced"):
                if not callable(getattr(entry.provider, name, None)):
                    raise TypeError(f"replica {canonical_id!r} does not support {name}")
            resolved.append(canonical_id)
        if len(set(resolved)) != len(resolved):
            raise ValueError("target_backend_ids must not contain duplicate backend identities")
        return tuple(resolved)

    def upsert(self, document: Document, chunks: Sequence[Chunk],
               *, target_backend_ids: Sequence[str] | None = None):
        targets = self._targets(target_backend_ids)
        return self.primary.upsert_document_with_replication_outbox(document, chunks, targets)

    def delete(self, document_id: str, *, target_backend_ids: Sequence[str] | None = None):
        targets = self._targets(target_backend_ids)
        return self.primary.delete_document_with_replication_outbox(document_id, targets)

    def _replication_group(self, target_backend_id: str) -> str:
        digest = hashlib.sha256(
            (self.primary_backend_id + "\\0" + target_backend_id).encode("utf-8")
        ).hexdigest()
        return "sql-replication-" + digest

    def _lease_name(self, target_backend_id: str) -> str:
        return self._replication_group(target_backend_id)

    def _record_failure(self, item: dict[str, object], exc: Exception,
                        failures: list[SQLReplicationFailure]) -> None:
        item_id = int(item["id"])
        revision = int(item["revision"])
        target_id = str(item["target_backend_id"])
        message = f"{type(exc).__name__}: {exc}"
        try:
            self.primary.fail_replication(item_id, revision, message)
        except Exception as persist_exc:
            message += f"; failed to persist retry state: {type(persist_exc).__name__}: {persist_exc}"
        failures.append(SQLReplicationFailure(item_id, target_id, message))

    def reconcile_pending(
        self, *, limit: int = 100, parallel_targets: bool = False,
        max_target_workers: int = 4, batch_size: int = 1,
    ) -> SQLReplicationReport:
        """Replay pending intents with optional bounded batching and target fan-out.

        Batch mode is opt-in. A provider batch must be atomic and preserve the
        supplied mutation order. If a batch apply fails, the worker retries its
        members individually to isolate poison events. Parallelism remains
        restricted to independent replica targets; events within one target
        are always sequential.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if not isinstance(parallel_targets, bool):
            raise TypeError("parallel_targets must be a bool")
        if (isinstance(max_target_workers, bool) or not isinstance(max_target_workers, int)
                or not 1 <= max_target_workers <= 32):
            raise ValueError("max_target_workers must be an integer from 1 to 32")
        if (isinstance(batch_size, bool) or not isinstance(batch_size, int)
                or not 1 <= batch_size <= 256):
            raise ValueError("batch_size must be an integer from 1 to 256")
        pending = self.primary.pending_replication(limit=limit)
        by_target: dict[str, list[dict[str, object]]] = {}
        for item in pending:
            by_target.setdefault(str(item["target_backend_id"]), []).append(item)

        batch_ack_method = getattr(self.primary, "complete_replication_batch", None)
        batch_ack_available = callable(batch_ack_method)
        if batch_size > 1:
            for target_id in by_target:
                target_entry = self.registry.require("sql", target_id)
                batch_apply_available = callable(
                    getattr(target_entry.provider, "apply_replication_fenced_batch", None)
                )
                if batch_ack_available != batch_apply_available:
                    raise TypeError(
                        "the configured SQL replication providers expose an incomplete batch contract"
                    )

        # Every invocation gets a distinct owner, including concurrent calls
        # made by the same engine instance. Each target has an independent lease.
        coordinator = SQLLeaseCoordinator(
            self.primary, owner_id=(self.worker_id[:190] + "-" + uuid4().hex)
        )

        def reconcile_target(
            target_id: str, items: list[dict[str, object]],
        ) -> tuple[int, int, int, int, list[SQLReplicationFailure]]:
            replicated = failed = superseded = lease_skipped = 0
            failures: list[SQLReplicationFailure] = []
            processed_item_ids: set[int] = set()
            try:
                target = self.registry.require("sql", target_id)
                if target.descriptor.role != "replica":
                    raise ValueError("outbox target is no longer registered as a replica")
                active_bootstrap = getattr(self.primary, "claimed_replication_bootstrap_run", None)
                if callable(active_bootstrap) and active_bootstrap(target_id) is not None:
                    return 0, 0, 0, len(items), failures
                lease = coordinator.acquire(
                    self._lease_name(target_id), ttl_seconds=self.lease_ttl_seconds
                )
                if lease is None:
                    return 0, 0, 0, len(items), failures
                try:
                    # The initial scan only discovers targets. Refresh this
                    # target's queue after acquiring its lease: another worker
                    # may have acknowledged newer events between the scan and
                    # lease acquisition, and replaying that stale snapshot can
                    # regress the replica.
                    items = self.primary.pending_replication(
                        limit=len(items), target_backend_id=target_id
                    )
                    if not items:
                        return 0, 0, 0, 0, failures
                    group = self._replication_group(target_id)
                    if not target.provider.advance_replication_fence(group, lease.fencing_token):
                        raise RuntimeError(
                            "replica has already accepted a higher fencing token; refusing stale worker"
                        )
                    batch_apply = getattr(target.provider, "apply_replication_fenced_batch", None)
                    use_batch = batch_size > 1 and callable(batch_apply) and batch_ack_available

                    def apply_one(item: dict[str, object]) -> None:
                        nonlocal replicated, failed, superseded
                        try:
                            applied = target.provider.apply_replication_fenced(
                                group, lease.fencing_token, str(item["document_id"]),
                                str(item["operation"]), item["payload"],
                            )
                            if applied is not True:
                                raise RuntimeError("replica did not confirm the fenced mutation")
                            if self.primary.complete_replication(
                                int(item["id"]), int(item["revision"])
                            ):
                                replicated += 1
                            else:
                                superseded += 1
                        except Exception as exc:
                            failed += 1
                            self._record_failure(item, exc, failures)
                        finally:
                            processed_item_ids.add(int(item["id"]))

                    def acknowledge_one(item: dict[str, object]) -> None:
                        nonlocal replicated, failed, superseded
                        try:
                            if self.primary.complete_replication(
                                int(item["id"]), int(item["revision"])
                            ):
                                replicated += 1
                            else:
                                superseded += 1
                        except Exception as exc:
                            failed += 1
                            self._record_failure(item, exc, failures)
                        finally:
                            processed_item_ids.add(int(item["id"]))

                    # The outer loop preserves order. A bounded batch is one
                    # target-side transaction; failed batches fall back to
                    # ordered single-item replay so one poison event cannot
                    # block unrelated documents in the same page.
                    for offset in range(0, len(items), batch_size):
                        batch = items[offset:offset + batch_size]
                        if use_batch:
                            if not coordinator.renew(
                                lease, ttl_seconds=self.lease_ttl_seconds
                            ):
                                lease_skipped += len(items) - offset
                                break
                            mutations = [
                                (str(item["document_id"]), str(item["operation"]), item["payload"])
                                for item in batch
                            ]
                            try:
                                applied = batch_apply(group, lease.fencing_token, mutations)
                                if applied is not True:
                                    raise RuntimeError("replica did not confirm the fenced batch")
                            except Exception:
                                for batch_index, item in enumerate(batch):
                                    if batch_index and not coordinator.renew(
                                        lease, ttl_seconds=self.lease_ttl_seconds
                                    ):
                                        lease_skipped += len(items) - (offset + batch_index)
                                        break
                                    apply_one(item)
                                if lease_skipped:
                                    break
                                continue
                            try:
                                acknowledged = batch_ack_method([
                                    (int(item["id"]), int(item["revision"])) for item in batch
                                ])
                                if (isinstance(acknowledged, bool)
                                        or not isinstance(acknowledged, int)
                                        or not 0 <= acknowledged <= len(batch)):
                                    raise RuntimeError("primary returned an invalid batch acknowledgement count")
                                replicated += acknowledged
                                superseded += len(batch) - acknowledged
                                processed_item_ids.update(
                                    int(item["id"]) for item in batch
                                )
                            except Exception:
                                # The replica batch has committed. Retry only
                                # primary acknowledgements, never reapply writes.
                                for item in batch:
                                    acknowledge_one(item)
                        else:
                            for index, item in enumerate(batch):
                                if not coordinator.renew(
                                    lease, ttl_seconds=self.lease_ttl_seconds
                                ):
                                    lease_skipped += len(items) - (offset + index)
                                    break
                                apply_one(item)
                            if lease_skipped:
                                break
                finally:
                    # Lease expiry is the recovery path if release itself fails.
                    try:
                        coordinator.release(lease)
                    except Exception:
                        pass
            except Exception as exc:
                # A lease/coordination error can occur after earlier items
                # were already applied and acknowledged. Do not report those
                # completed rows as failed or attempt to persist retry state
                # for outbox entries that no longer exist.
                for item in items:
                    if int(item["id"]) in processed_item_ids:
                        continue
                    failed += 1
                    self._record_failure(item, exc, failures)
            return replicated, failed, superseded, lease_skipped, failures

        target_items = list(by_target.items())
        if parallel_targets and len(target_items) > 1:
            worker_count = min(max_target_workers, len(target_items))
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                results = list(executor.map(
                    lambda pair: reconcile_target(pair[0], pair[1]), target_items
                ))
        else:
            results = [reconcile_target(target_id, items) for target_id, items in target_items]

        replicated = sum(result[0] for result in results)
        failed = sum(result[1] for result in results)
        superseded = sum(result[2] for result in results)
        lease_skipped = sum(result[3] for result in results)
        failures = [failure for result in results for failure in result[4]]
        return SQLReplicationReport(
            len(pending), replicated, failed, superseded, tuple(failures), lease_skipped
        )

    def bootstrap_replica(
        self, target_backend_id: str, run_id: str, *, batch_size: int = 100,
    ) -> SQLReplicationBootstrapReport:
        """Create or resume a fenced, bounded-memory SQL replica bootstrap."""
        if not isinstance(target_backend_id, str) or not target_backend_id.strip():
            raise ValueError("target_backend_id must be a non-empty string")
        if not isinstance(run_id, str) or not run_id.strip() or len(run_id) > 64:
            raise ValueError("run_id must be a non-empty string of at most 64 characters")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 10000:
            raise ValueError("batch_size must be an integer from 1 to 10000")
        target_backend_id, run_id = target_backend_id.strip(), run_id.strip()
        target = self.registry.require("sql", target_backend_id)
        target_backend_id = target.descriptor.backend_id
        if target_backend_id == self.primary_backend_id or target.descriptor.role != "replica":
            raise ValueError("target_backend_id must identify a distinct registered SQL replica")

        primary_methods = (
            "create_replication_bootstrap_run", "get_replication_bootstrap_run",
            "claimed_replication_bootstrap_run",
            "list_documents_page", "list_document_chunks_page",
            "stage_bootstrap_document_page", "stage_bootstrap_chunk_page",
            "list_bootstrap_documents_page", "list_bootstrap_chunks_page",
            "record_bootstrap_fencing_token", "transition_replication_bootstrap_phase",
            "advance_replication_bootstrap_replica_cursor",
            "set_replication_bootstrap_verification_watermark",
            "replication_journal_high_watermark", "read_replication_journal_headers",
            "read_replication_journal_chunks_page", "apply_bootstrap_journal_event",
            "finish_replication_bootstrap_run",
        )
        target_methods = (
            "advance_replication_fence", "stage_replication_bootstrap_documents_fenced",
            "stage_replication_bootstrap_chunks_fenced",
            "finalize_replication_bootstrap_document_fenced",
            "delete_replication_bootstrap_orphan_page_fenced",
            "begin_replication_bootstrap_document_fenced",
            "audit_replication_bootstrap_staging_fenced",
            "clear_replication_bootstrap_target_staging_fenced",
            "repair_replication_bootstrap_chunk_drift_fenced",
            "list_replication_bootstrap_target_documents_page",
            "list_replication_bootstrap_target_chunks_page",
        )
        for name in primary_methods:
            if not callable(getattr(self.primary, name, None)):
                raise TypeError(f"primary backend does not support {name}")
        for name in target_methods:
            if not callable(getattr(target.provider, name, None)):
                raise TypeError(f"replica backend does not support {name}")

        run = self.primary.get_replication_bootstrap_run(run_id)
        if run is None:
            run = self.primary.create_replication_bootstrap_run(run_id, target_backend_id)
        elif run["target_backend_id"] != target_backend_id:
            raise ValueError("bootstrap run belongs to a different replica")
        elif run["status"] == "complete":
            return SQLReplicationBootstrapReport(
                run_id, target_backend_id, "complete", "complete",
                run["verification_watermark"], True,
            )
        elif run["status"] != "active":
            raise RuntimeError("bootstrap run is not active and cannot be resumed")
        if self.primary.claimed_replication_bootstrap_run(target_backend_id) != run_id:
            raise RuntimeError("bootstrap run does not own the durable target claim")

        coordinator = SQLLeaseCoordinator(
            self.primary, owner_id=(self.worker_id[:190] + "-bootstrap-" + uuid4().hex)
        )
        lease = coordinator.acquire(
            self._lease_name(target_backend_id), ttl_seconds=self.lease_ttl_seconds
        )
        if lease is None:
            raise RuntimeError("replica is currently leased by another replication worker")

        group = self._replication_group(target_backend_id)
        try:
            if not target.provider.advance_replication_fence(group, lease.fencing_token):
                raise RuntimeError("replica rejected the bootstrap fencing token")
            if not self.primary.record_bootstrap_fencing_token(run_id, lease.fencing_token):
                raise RuntimeError("primary rejected a stale bootstrap fencing token")

            def renew() -> None:
                if not coordinator.renew(lease, ttl_seconds=self.lease_ttl_seconds):
                    raise TimeoutError("bootstrap lease renewal failed; resume with a new worker")

            run = self.primary.get_replication_bootstrap_run(run_id)
            while run["phase"] == "baseline":
                if not run["documents_complete"]:
                    renew()
                    cursor = run["document_cursor"]
                    page = self.primary.list_documents_page(
                        after_document_id=cursor, limit=batch_size
                    )
                    next_cursor = page[-1].id if page else cursor
                    self.primary.stage_bootstrap_document_page(
                        run_id, page, next_cursor, complete=len(page) < batch_size
                    )
                    run = self.primary.get_replication_bootstrap_run(run_id)
                    continue
                if not run["chunks_complete"]:
                    renew()
                    cursor = run["chunk_cursor"]
                    page = self.primary.list_document_chunks_page(
                        after_chunk_id=cursor, limit=batch_size
                    )
                    next_cursor = page[-1].id if page else cursor
                    self.primary.stage_bootstrap_chunk_page(
                        run_id, page, next_cursor, complete=len(page) < batch_size
                    )
                    run = self.primary.get_replication_bootstrap_run(run_id)
                    continue
                self.primary.transition_replication_bootstrap_phase(
                    run_id, "baseline", "target-documents"
                )
                run = self.primary.get_replication_bootstrap_run(run_id)

            while run["phase"] == "target-documents":
                renew()
                cursor = run["replica_cursor"]
                page = self.primary.list_bootstrap_documents_page(
                    run_id, after_document_id=cursor, limit=batch_size
                )
                if not page:
                    self.primary.transition_replication_bootstrap_phase(
                        run_id, "target-documents", "target-chunks"
                    )
                    run = self.primary.get_replication_bootstrap_run(run_id)
                    continue
                target.provider.stage_replication_bootstrap_documents_fenced(
                    group, lease.fencing_token, run_id, page
                )
                if not self.primary.advance_replication_bootstrap_replica_cursor(
                    run_id, "target-documents", cursor, page[-1].id
                ):
                    raise RuntimeError("document transfer checkpoint changed concurrently")
                run = self.primary.get_replication_bootstrap_run(run_id)

            while run["phase"] == "target-chunks":
                renew()
                cursor = run["replica_cursor"]
                page = self.primary.list_bootstrap_chunks_page(
                    run_id, after_chunk_id=cursor, limit=batch_size
                )
                if not page:
                    self.primary.transition_replication_bootstrap_phase(
                        run_id, "target-chunks", "target-finalize"
                    )
                    run = self.primary.get_replication_bootstrap_run(run_id)
                    continue
                target.provider.stage_replication_bootstrap_chunks_fenced(
                    group, lease.fencing_token, run_id, page
                )
                if not self.primary.advance_replication_bootstrap_replica_cursor(
                    run_id, "target-chunks", cursor, page[-1].id
                ):
                    raise RuntimeError("chunk transfer checkpoint changed concurrently")
                run = self.primary.get_replication_bootstrap_run(run_id)

            while run["phase"] == "target-finalize":
                renew()
                cursor = run["replica_cursor"]
                page = self.primary.list_bootstrap_documents_page(
                    run_id, after_document_id=cursor, limit=batch_size
                )
                if not page:
                    self.primary.transition_replication_bootstrap_phase(
                        run_id, "target-finalize", "target-orphans"
                    )
                    run = self.primary.get_replication_bootstrap_run(run_id)
                    continue
                for document in page:
                    renew()
                    applied = target.provider.finalize_replication_bootstrap_document_fenced(
                        group, lease.fencing_token, run_id, document.id
                    )
                    if applied is not True:
                        raise RuntimeError("replica did not confirm bootstrap document finalization")
                if not self.primary.advance_replication_bootstrap_replica_cursor(
                    run_id, "target-finalize", cursor, page[-1].id
                ):
                    raise RuntimeError("document finalization checkpoint changed concurrently")
                run = self.primary.get_replication_bootstrap_run(run_id)

            while run["phase"] == "target-orphans":
                renew()
                cursor = run["replica_cursor"]
                result = target.provider.delete_replication_bootstrap_orphan_page_fenced(
                    group, lease.fencing_token, run_id,
                    after_document_id=cursor, limit=batch_size,
                )
                next_cursor = result["next_cursor"]
                if next_cursor != cursor and next_cursor is not None:
                    if not self.primary.advance_replication_bootstrap_replica_cursor(
                        run_id, "target-orphans", cursor, next_cursor
                    ):
                        raise RuntimeError("orphan cleanup checkpoint changed concurrently")
                    run = self.primary.get_replication_bootstrap_run(run_id)
                if result["complete"]:
                    watermark = self.primary.replication_journal_high_watermark()
                    self.primary.set_replication_bootstrap_verification_watermark(
                        run_id, watermark
                    )
                    run = self.primary.get_replication_bootstrap_run(run_id)

            while run["phase"] == "journal-replay":
                watermark = int(run["verification_watermark"])
                renew()
                events = self.primary.read_replication_journal_headers(
                    after_sequence=int(run["journal_cursor"]),
                    through_sequence=watermark,
                    limit=batch_size,
                )
                if not events:
                    self.primary.transition_replication_bootstrap_phase(
                        run_id, "journal-replay", "verify"
                    )
                    run = self.primary.get_replication_bootstrap_run(run_id)
                    continue
                for event in events:
                    renew()
                    if event["operation"] == "delete":
                        applied = target.provider.begin_replication_bootstrap_document_fenced(
                            group, lease.fencing_token, run_id,
                            str(event["document_id"]), "delete", {},
                        )
                        if applied is not True:
                            raise RuntimeError("replica did not confirm journal delete")
                    else:
                        applied = target.provider.begin_replication_bootstrap_document_fenced(
                            group, lease.fencing_token, run_id,
                            str(event["document_id"]), "upsert", event["payload"],
                        )
                        if applied is not True:
                            raise RuntimeError("replica did not begin journal upsert")
                        chunk_cursor = None
                        while True:
                            renew()
                            chunks = self.primary.read_replication_journal_chunks_page(
                                int(event["sequence"]), after_chunk_id=chunk_cursor,
                                limit=batch_size,
                            )
                            if not chunks:
                                break
                            target.provider.stage_replication_bootstrap_chunks_fenced(
                                group, lease.fencing_token, run_id, chunks
                            )
                            chunk_cursor = chunks[-1].id
                            if len(chunks) < batch_size:
                                break
                        applied = target.provider.finalize_replication_bootstrap_document_fenced(
                            group, lease.fencing_token, run_id, str(event["document_id"])
                        )
                        if applied is not True:
                            raise RuntimeError("replica did not finalize journal upsert")
                    if not self.primary.apply_bootstrap_journal_event(run_id, event):
                        refreshed = self.primary.get_replication_bootstrap_run(run_id)
                        if int(refreshed["journal_cursor"]) < int(event["sequence"]):
                            raise RuntimeError("bootstrap journal checkpoint did not advance")
                    run = self.primary.get_replication_bootstrap_run(run_id)

            if run["phase"] == "verify":
                def compare_staging() -> bool:
                    document_cursor = None
                    while True:
                        renew()
                        expected_documents = self.primary.list_bootstrap_documents_page(
                            run_id, after_document_id=document_cursor, limit=batch_size
                        )
                        target_documents = target.provider.list_replication_bootstrap_target_documents_page(
                            run_id, after_document_id=document_cursor, limit=batch_size
                        )
                        if expected_documents != target_documents:
                            return False
                        if not expected_documents:
                            break
                        document_cursor = expected_documents[-1].id

                    chunk_cursor = None
                    while True:
                        renew()
                        expected_chunks = self.primary.list_bootstrap_chunks_page(
                            run_id, after_chunk_id=chunk_cursor, limit=batch_size
                        )
                        target_chunks = target.provider.list_replication_bootstrap_target_chunks_page(
                            run_id, after_chunk_id=chunk_cursor, limit=batch_size
                        )
                        if expected_chunks != target_chunks:
                            return False
                        if not expected_chunks:
                            break
                        chunk_cursor = expected_chunks[-1].id
                    return True

                def rebuild_target_from_primary_staging() -> None:
                    renew()
                    target.provider.clear_replication_bootstrap_target_staging_fenced(
                        group, lease.fencing_token, run_id
                    )
                    document_cursor = None
                    while True:
                        renew()
                        page = self.primary.list_bootstrap_documents_page(
                            run_id, after_document_id=document_cursor, limit=batch_size
                        )
                        if not page:
                            break
                        target.provider.stage_replication_bootstrap_documents_fenced(
                            group, lease.fencing_token, run_id, page
                        )
                        document_cursor = page[-1].id

                    chunk_cursor = None
                    while True:
                        renew()
                        page = self.primary.list_bootstrap_chunks_page(
                            run_id, after_chunk_id=chunk_cursor, limit=batch_size
                        )
                        if not page:
                            break
                        target.provider.stage_replication_bootstrap_chunks_fenced(
                            group, lease.fencing_token, run_id, page
                        )
                        chunk_cursor = page[-1].id

                    document_cursor = None
                    while True:
                        renew()
                        page = self.primary.list_bootstrap_documents_page(
                            run_id, after_document_id=document_cursor, limit=batch_size
                        )
                        if not page:
                            break
                        for document in page:
                            renew()
                            target.provider.finalize_replication_bootstrap_document_fenced(
                                group, lease.fencing_token, run_id, document.id
                            )
                        document_cursor = page[-1].id

                    orphan_cursor = None
                    while True:
                        renew()
                        orphan_result = target.provider.delete_replication_bootstrap_orphan_page_fenced(
                            group, lease.fencing_token, run_id,
                            after_document_id=orphan_cursor, limit=batch_size,
                        )
                        orphan_cursor = orphan_result["next_cursor"]
                        if orphan_result["complete"]:
                            break

                if not compare_staging():
                    rebuild_target_from_primary_staging()
                    if not compare_staging():
                        raise RuntimeError(
                            "replica bootstrap staging still differs from primary after rebuild"
                        )

                renew()
                audit = target.provider.audit_replication_bootstrap_staging_fenced(
                    group, lease.fencing_token, run_id
                )
                if audit.get("consistent") is not True:
                    if int(audit.get("dangling_staged_chunks", 0)):
                        raise RuntimeError(
                            f"primary expected staging is internally inconsistent: {audit}"
                        )
                    target.provider.repair_replication_bootstrap_chunk_drift_fenced(
                        group, lease.fencing_token, run_id
                    )
                    orphan_cursor = None
                    while True:
                        renew()
                        orphan_result = target.provider.delete_replication_bootstrap_orphan_page_fenced(
                            group, lease.fencing_token, run_id,
                            after_document_id=orphan_cursor, limit=batch_size,
                        )
                        orphan_cursor = orphan_result["next_cursor"]
                        if orphan_result["complete"]:
                            break
                    document_cursor = None
                    while True:
                        renew()
                        expected_documents = self.primary.list_bootstrap_documents_page(
                            run_id, after_document_id=document_cursor, limit=batch_size
                        )
                        if not expected_documents:
                            break
                        for expected_document in expected_documents:
                            renew()
                            target.provider.finalize_replication_bootstrap_document_fenced(
                                group, lease.fencing_token, run_id, expected_document.id
                            )
                        document_cursor = expected_documents[-1].id
                    renew()
                    audit = target.provider.audit_replication_bootstrap_staging_fenced(
                        group, lease.fencing_token, run_id
                    )
                    if audit.get("consistent") is not True:
                        raise RuntimeError(
                            f"replica bootstrap consistency verification failed after repair: {audit}"
                        )
                watermark = int(run["verification_watermark"])
                renew()
                self.primary.finish_replication_bootstrap_run(
                    run_id, watermark, consistent=True, fencing_token=lease.fencing_token
                )
                run = self.primary.get_replication_bootstrap_run(run_id)

            return SQLReplicationBootstrapReport(
                run_id, target_backend_id, str(run["status"]), str(run["phase"]),
                run["verification_watermark"], run["status"] == "complete",
            )
        finally:
            try:
                coordinator.release(lease)
            except Exception:
                pass

    @staticmethod
    def _document_inventory(provider):
        for name in ("list_documents", "list_document_chunks"):
            if not callable(getattr(provider, name, None)):
                raise TypeError(f"SQL backend does not support {name}")
        documents = provider.list_documents()
        chunks = provider.list_document_chunks()
        if not isinstance(documents, (list, tuple)) or not isinstance(chunks, (list, tuple)):
            raise TypeError("SQL inventory methods must return lists or tuples")
        document_map = {}
        for document in documents:
            if not isinstance(document, Document):
                raise TypeError("list_documents must return Document instances")
            if document.id in document_map:
                raise ValueError(f"SQL inventory contains duplicate document ID {document.id!r}")
            document_map[document.id] = document
        chunk_map = {document_id: [] for document_id in document_map}
        seen_chunk_identities = set()
        for chunk in chunks:
            if not isinstance(chunk, Chunk):
                raise TypeError("list_document_chunks must return Chunk instances")
            identity = (chunk.document_id, chunk.id)
            if identity in seen_chunk_identities:
                raise ValueError(
                    "SQL inventory contains duplicate chunk identity "
                    f"({chunk.document_id!r}, {chunk.id!r})"
                )
            seen_chunk_identities.add(identity)
            chunk_map.setdefault(chunk.document_id, []).append(chunk)
        return document_map, chunk_map

    @staticmethod
    def _document_fingerprint(document, chunks) -> str:
        value = {
            "document": {
                "id": document.id,
                "text": document.text,
                "metadata": document.metadata,
            },
            "chunks": [
                {
                    "id": item.id,
                    "document_id": item.document_id,
                    "text": item.text,
                    "ordinal": item.ordinal,
                    "metadata": item.metadata,
                }
                for item in sorted(chunks, key=lambda chunk: (chunk.ordinal, chunk.id))
            ],
        }
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False,
        )

    def audit_replica_consistency(
        self, *, target_backend_ids: Sequence[str] | None = None, repair: bool = False,
    ) -> SQLReplicaConsistencyReport:
        """Compare complete primary/replica document inventories.

        Dry-run is the default. With repair=True, discrepancies are converted
        into durable primary outbox intents; this method never writes directly
        to a replica or claims the repair is complete. Run reconcile_pending()
        afterwards, then audit again to verify convergence.
        """
        if type(repair) is not bool:
            raise TypeError("repair must be a boolean")
        targets = self._targets(target_backend_ids)
        primary_docs, primary_chunks = self._document_inventory(self.primary)
        primary_fingerprints = {
            document_id: self._document_fingerprint(
                document, primary_chunks.get(document_id, ())
            )
            for document_id, document in primary_docs.items()
        }
        statuses = []
        for target_id in targets:
            target = self.registry.require("sql", target_id)
            replica_docs, replica_chunks = self._document_inventory(target.provider)
            replica_fingerprints = {
                document_id: self._document_fingerprint(
                    document, replica_chunks.get(document_id, ())
                )
                for document_id, document in replica_docs.items()
            }
            primary_ids = set(primary_docs)
            replica_ids = set(replica_docs)
            missing = tuple(sorted(primary_ids - replica_ids))
            orphaned = tuple(sorted(replica_ids - primary_ids))
            mismatched = tuple(sorted(
                document_id for document_id in primary_ids & replica_ids
                if primary_fingerprints[document_id] != replica_fingerprints[document_id]
            ))
            primary_dangling = tuple(sorted(set(primary_chunks) - primary_ids))
            replica_dangling = tuple(sorted(set(replica_chunks) - replica_ids))
            discrepancies = tuple(sorted(
                set(missing) | set(orphaned) | set(mismatched)
                | set(primary_dangling) | set(replica_dangling)
            ))
            queued_upserts = queued_deletes = 0
            if repair:
                for document_id in discrepancies:
                    if document_id in primary_docs:
                        self.primary.upsert_document_with_replication_outbox(
                            primary_docs[document_id], primary_chunks.get(document_id, ()),
                            [target_id],
                        )
                        queued_upserts += 1
                    else:
                        self.primary.delete_document_with_replication_outbox(
                            document_id, [target_id]
                        )
                        queued_deletes += 1
            statuses.append(SQLReplicaConsistencyStatus(
                target_backend_id=target_id,
                checked_documents=len(primary_ids | replica_ids | set(primary_chunks) | set(replica_chunks)),
                missing_document_ids=missing,
                orphan_document_ids=orphaned,
                mismatched_document_ids=mismatched,
                primary_dangling_chunk_document_ids=primary_dangling,
                replica_dangling_chunk_document_ids=replica_dangling,
                queued_upserts=queued_upserts,
                queued_deletes=queued_deletes,
            ))
        return SQLReplicaConsistencyReport(tuple(statuses), repair)

    def status(self) -> tuple[SQLReplicationTargetStatus, ...]:
        rows = self.primary.replication_status()
        return tuple(SQLReplicationTargetStatus(
            target_backend_id=str(row["target_backend_id"]),
            pending_count=int(row["pending_count"]),
            failed_count=int(row["failed_count"]),
            max_attempts=int(row["max_attempts"]),
            oldest_pending_age_seconds=float(row["oldest_pending_age_seconds"]),
        ) for row in rows)
