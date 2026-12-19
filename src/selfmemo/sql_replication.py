"""Crash-safe SQL primary-to-replica replication using a transactional outbox.

The primary document mutation and its per-replica intent are committed in one
SQL transaction. Delivery is at-least-once; replica upsert/delete operations
are idempotent, and revision-checked acknowledgements preserve newer intents.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .backends import BackendRegistry
from .models import Chunk, Document


@dataclass(frozen=True, slots=True)
class SQLReplicationFailure:
    item_id: int
    target_backend_id: str
    error: str


@dataclass(frozen=True, slots=True)
class SQLReplicationReport:
    scanned: int
    replicated: int
    failed: int
    superseded: int
    failures: tuple[SQLReplicationFailure, ...]


class SQLReplicationEngine:
    """Replicate primary SQL mutations to registered SQL replicas.

    The engine never promotes a replica and never claims cross-database
    atomicity. A crash after replica commit but before acknowledgement causes
    a safe idempotent replay (at-least-once delivery).
    """

    def __init__(self, registry: BackendRegistry, *, primary_backend_id: str | None = None) -> None:
        if not isinstance(registry, BackendRegistry):
            raise TypeError("registry must be a BackendRegistry")
        primary = registry.resolve("sql", primary_backend_id)
        for name in ("upsert_document_with_replication_outbox",
                     "delete_document_with_replication_outbox",
                     "pending_replication", "complete_replication", "fail_replication"):
            if not callable(getattr(primary.provider, name, None)):
                raise TypeError(f"primary backend does not support {name}")
        self.registry = registry
        self.primary_backend_id = primary.descriptor.backend_id
        self.primary = primary.provider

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
            if not callable(getattr(entry.provider, "upsert_document", None)) or not callable(
                getattr(entry.provider, "delete_document", None)
            ):
                raise TypeError(f"replica {backend_id!r} lacks document mutation methods")
        return ids

    def upsert(self, document: Document, chunks: Sequence[Chunk],
               *, target_backend_ids: Sequence[str] | None = None):
        targets = self._targets(target_backend_ids)
        return self.primary.upsert_document_with_replication_outbox(document, chunks, targets)

    def delete(self, document_id: str, *, target_backend_ids: Sequence[str] | None = None):
        targets = self._targets(target_backend_ids)
        return self.primary.delete_document_with_replication_outbox(document_id, targets)

    def reconcile_pending(self, *, limit: int = 100) -> SQLReplicationReport:
        pending = self.primary.pending_replication(limit=limit)
        replicated = failed = superseded = 0
        failures: list[SQLReplicationFailure] = []
        for item in pending:
            item_id = int(item["id"])
            target_id = str(item["target_backend_id"])
            revision = int(item["revision"])
            try:
                target = self.registry.require("sql", target_id)
                if target.descriptor.role != "replica":
                    raise ValueError("outbox target is no longer registered as a replica")
                operation = item["operation"]
                if operation == "delete":
                    target.provider.delete_document(str(item["document_id"]))
                elif operation == "upsert":
                    payload = item["payload"]
                    raw_doc = payload["document"]
                    document = Document(raw_doc["id"], raw_doc["text"], raw_doc.get("metadata", {}))
                    chunks = [Chunk(
                        raw["id"], raw["document_id"], raw["text"], raw["ordinal"],
                        raw.get("metadata", {}),
                    ) for raw in payload["chunks"]]
                    target.provider.upsert_document(document, chunks)
                else:
                    raise ValueError(f"unsupported replication operation: {operation!r}")
                if self.primary.complete_replication(item_id, revision):
                    replicated += 1
                else:
                    superseded += 1
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                try:
                    self.primary.fail_replication(item_id, revision, message)
                except Exception as persist_exc:
                    message += f"; failed to persist retry state: {type(persist_exc).__name__}: {persist_exc}"
                failed += 1
                failures.append(SQLReplicationFailure(item_id, target_id, message))
        return SQLReplicationReport(len(pending), replicated, failed, superseded, tuple(failures))
