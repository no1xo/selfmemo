"""Fenced, crash-safe SQL primary-to-replica replication.

Primary mutations and outbox intents share one transaction. Workers coordinate
through database-backed leases, publish monotonically increasing fencing
tokens to each replica before applying work, and use target-side atomic checks.
Delivery remains at-least-once and cross-database transactions are not claimed.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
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

    def status(self) -> tuple[SQLReplicationTargetStatus, ...]:
        rows = self.primary.replication_status()
        return tuple(SQLReplicationTargetStatus(
            target_backend_id=str(row["target_backend_id"]),
            pending_count=int(row["pending_count"]),
            failed_count=int(row["failed_count"]),
            max_attempts=int(row["max_attempts"]),
            oldest_pending_age_seconds=float(row["oldest_pending_age_seconds"]),
        ) for row in rows)
