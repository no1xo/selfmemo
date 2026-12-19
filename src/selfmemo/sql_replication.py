"""Fenced, crash-safe SQL primary-to-replica replication.

Primary mutations and outbox intents share one transaction. Workers coordinate
through database-backed leases, publish monotonically increasing fencing
tokens to each replica before applying work, and use target-side atomic checks.
Delivery remains at-least-once and cross-database transactions are not claimed.
"""
from __future__ import annotations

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
        if len(set(ids)) != len(ids):
            raise ValueError("target_backend_ids must not contain duplicates")
        for backend_id in ids:
            entry = self.registry.require("sql", backend_id)
            if backend_id == self.primary_backend_id or entry.descriptor.role != "replica":
                raise ValueError(f"target {backend_id!r} is not a distinct SQL replica")
            for name in ("advance_replication_fence", "apply_replication_fenced"):
                if not callable(getattr(entry.provider, name, None)):
                    raise TypeError(f"replica {backend_id!r} does not support {name}")
        return ids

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

    def reconcile_pending(self, *, limit: int = 100) -> SQLReplicationReport:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        pending = self.primary.pending_replication(limit=limit)
        by_target: dict[str, list[dict[str, object]]] = {}
        for item in pending:
            by_target.setdefault(str(item["target_backend_id"]), []).append(item)

        replicated = failed = superseded = lease_skipped = 0
        failures: list[SQLReplicationFailure] = []
        # Every invocation gets a distinct owner, including concurrent calls
        # made by the same engine instance.
        coordinator = SQLLeaseCoordinator(
            self.primary, owner_id=(self.worker_id[:190] + "-" + uuid4().hex)
        )
        for target_id, items in by_target.items():
            try:
                target = self.registry.require("sql", target_id)
                if target.descriptor.role != "replica":
                    raise ValueError("outbox target is no longer registered as a replica")
                lease = coordinator.acquire(
                    self._lease_name(target_id), ttl_seconds=self.lease_ttl_seconds
                )
                if lease is None:
                    lease_skipped += len(items)
                    continue
                try:
                    group = self._replication_group(target_id)
                    if not target.provider.advance_replication_fence(group, lease.fencing_token):
                        raise RuntimeError(
                            "replica has already accepted a higher fencing token; refusing stale worker"
                        )
                    for index, item in enumerate(items):
                        if not coordinator.renew(
                            lease, ttl_seconds=self.lease_ttl_seconds
                        ):
                            lease_skipped += len(items) - index
                            break
                        try:
                            operation = str(item["operation"])
                            applied = target.provider.apply_replication_fenced(
                                group, lease.fencing_token, str(item["document_id"]),
                                operation, item["payload"],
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
                    # Lease expiry is the recovery path if the release call
                    # itself fails; do not reclassify already-committed replica
                    # writes as failed deliveries.
                    try:
                        coordinator.release(lease)
                    except Exception:
                        pass
            except Exception as exc:
                for item in items:
                    failed += 1
                    self._record_failure(item, exc, failures)

        return SQLReplicationReport(
            len(pending), replicated, failed, superseded, tuple(failures), lease_skipped
        )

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
        for chunk in chunks:
            if not isinstance(chunk, Chunk):
                raise TypeError("list_document_chunks must return Chunk instances")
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
                set(missing) | set(orphaned) | set(mismatched) | set(replica_dangling)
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
