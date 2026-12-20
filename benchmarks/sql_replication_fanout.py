"""Synthetic benchmark for bounded SQL replica reconciliation.

This exercises SQLReplicationEngine's real lease/fence/outbox orchestration with
thread-safe deterministic providers. It measures target-level fan-out only;
the synthetic providers do not predict any database or network's throughput.
"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
from typing import Sequence
from uuid import uuid4

from selfmemo import BackendDescriptor, BackendRegistry, Document, SQLReplicationEngine


class SyntheticSQL:
    def __init__(self, *, apply_delay_seconds: float = 0.0) -> None:
        self.lock = threading.RLock()
        self.apply_delay_seconds = apply_delay_seconds
        self.outbox: list[dict[str, object]] = []
        self.documents: dict[str, Document] = {}
        self.next_id = 1
        self.leases: dict[str, dict[str, object]] = {}
        self.fences: dict[str, int] = {}
        self.applied = 0

    def upsert_document(self, document, chunks):
        with self.lock:
            self.documents[document.id] = document

    def get_document(self, document_id):
        with self.lock:
            return self.documents.get(document_id)

    def delete_document(self, document_id):
        with self.lock:
            return self.documents.pop(document_id, None) is not None

    def search(self, query, *, limit=5):
        return []

    def upsert_document_with_replication_outbox(self, document, chunks, target_backend_ids):
        self.upsert_document(document, chunks)
        payload = {
            "document": {"id": document.id, "text": document.text, "metadata": document.metadata},
            "chunks": [
                {"id": chunk.id, "document_id": chunk.document_id, "text": chunk.text,
                 "ordinal": chunk.ordinal, "metadata": chunk.metadata}
                for chunk in chunks
            ],
        }
        queued = []
        with self.lock:
            for target_id in target_backend_ids:
                item = {"id": self.next_id, "target_backend_id": target_id,
                        "document_id": document.id, "operation": "upsert",
                        "revision": 1, "payload": payload}
                self.next_id += 1
                self.outbox.append(item)
                queued.append((target_id, item["id"], item["revision"]))
        return queued

    def delete_document_with_replication_outbox(self, document_id, target_backend_ids):
        self.delete_document(document_id)
        queued = []
        with self.lock:
            for target_id in target_backend_ids:
                item = {"id": self.next_id, "target_backend_id": target_id,
                        "document_id": document_id, "operation": "delete",
                        "revision": 1, "payload": {}}
                self.next_id += 1
                self.outbox.append(item)
                queued.append((target_id, item["id"], item["revision"]))
        return True, queued

    def pending_replication(self, *, limit=100, target_backend_id=None):
        with self.lock:
            rows = [dict(item) for item in self.outbox
                    if target_backend_id is None or item["target_backend_id"] == target_backend_id]
            return rows[:limit]

    def complete_replication(self, item_id, revision):
        with self.lock:
            for index, item in enumerate(self.outbox):
                if item["id"] == item_id and item["revision"] == revision:
                    del self.outbox[index]
                    return True
        return False

    def fail_replication(self, item_id, revision, error):
        return False

    def acquire_coordination_lease(self, lease_name, owner_id, *, ttl_seconds):
        now = time.monotonic()
        with self.lock:
            current = self.leases.get(lease_name)
            if current and current["until"] > now and current["owner_id"] != owner_id:
                return None
            token = 1 if current is None else int(current["token"]) + (1 if current["until"] <= now else 0)
            self.leases[lease_name] = {
                "owner_id": owner_id, "token": token, "until": now + ttl_seconds,
            }
            return {"lease_name": lease_name, "owner_id": owner_id, "fencing_token": token}

    def renew_coordination_lease(self, lease_name, owner_id, fencing_token, *, ttl_seconds):
        with self.lock:
            current = self.leases.get(lease_name)
            if (current is None or current["owner_id"] != owner_id
                    or current["token"] != fencing_token or current["until"] <= time.monotonic()):
                return False
            current["until"] = time.monotonic() + ttl_seconds
            return True

    def release_coordination_lease(self, lease_name, owner_id, fencing_token):
        with self.lock:
            current = self.leases.get(lease_name)
            if current is None or current["owner_id"] != owner_id or current["token"] != fencing_token:
                return False
            current["until"] = 0.0
            return True

    def advance_replication_fence(self, replication_group, fencing_token):
        with self.lock:
            current = self.fences.get(replication_group, 0)
            if fencing_token < current:
                return False
            self.fences[replication_group] = max(current, fencing_token)
            return True

    def apply_replication_fenced(self, replication_group, fencing_token,
                                 document_id, operation, payload):
        if self.apply_delay_seconds:
            time.sleep(self.apply_delay_seconds)
        with self.lock:
            if fencing_token < self.fences.get(replication_group, 0):
                return False
            self.fences[replication_group] = fencing_token
            if operation == "upsert":
                raw = payload["document"]
                self.documents[document_id] = Document(
                    raw["id"], raw["text"], raw.get("metadata", {})
                )
            elif operation == "delete":
                self.documents.pop(document_id, None)
            else:
                raise ValueError("unsupported operation")
            self.applied += 1
        return True

    def replication_status(self):
        with self.lock:
            return []


def _run_case(*, documents: int, targets: int, delay_seconds: float,
              parallel: bool, max_workers: int) -> dict[str, object]:
    registry = BackendRegistry()
    primary = SyntheticSQL()
    registry.register(BackendDescriptor(
        "primary", "sql", "postgresql", "remote", role="primary", priority=1,
    ), primary)
    replica_providers = []
    target_ids = []
    for index in range(targets):
        target_id = f"replica-{index:03d}"
        provider = SyntheticSQL(apply_delay_seconds=delay_seconds)
        registry.register(BackendDescriptor(
            target_id, "sql", "postgresql", "remote", role="replica", priority=index + 2,
        ), provider)
        target_ids.append(target_id)
        replica_providers.append(provider)

    engine = SQLReplicationEngine(registry, worker_id="benchmark-" + uuid4().hex)
    for index in range(documents):
        document_id = f"bench-{index:08d}"
        engine.upsert(Document(document_id, "synthetic replication payload"), [],
                      target_backend_ids=target_ids)

    started = time.perf_counter()
    report = engine.reconcile_pending(
        limit=documents * targets, parallel_targets=parallel,
        max_target_workers=max_workers,
    )
    elapsed = time.perf_counter() - started
    expected = documents * targets
    pending = len(primary.pending_replication(limit=expected + 1))
    applied = sum(provider.applied for provider in replica_providers)
    if (report.scanned != expected or report.replicated != expected or report.failed
            or report.superseded or report.lease_skipped or pending or applied != expected):
        raise RuntimeError(
            f"benchmark correctness invariant failed: report={report}, "
            f"pending={pending}, applied={applied}, expected={expected}"
        )
    return {
        "mode": "parallel-targets" if parallel else "sequential-targets",
        "documents": documents,
        "replica_targets": targets,
        "replication_operations": expected,
        "elapsed_seconds": round(elapsed, 6),
        "operations_per_second": round(expected / elapsed, 3) if elapsed else None,
        "configured_max_target_workers": max_workers,
        "applied_operations": applied,
        "pending_after": pending,
        "failed": report.failed,
        "lease_skipped": report.lease_skipped,
    }


def run_benchmark(args: argparse.Namespace) -> dict[str, object]:
    if isinstance(args.documents, bool) or not isinstance(args.documents, int) or not 1 <= args.documents <= 100000:
        raise ValueError("documents must be an integer from 1 to 100000")
    if isinstance(args.targets, bool) or not isinstance(args.targets, int) or not 1 <= args.targets <= 32:
        raise ValueError("targets must be an integer from 1 to 32")
    if (isinstance(args.max_workers, bool) or not isinstance(args.max_workers, int)
            or not 1 <= args.max_workers <= 32):
        raise ValueError("max_workers must be an integer from 1 to 32")
    if (isinstance(args.apply_delay_ms, bool) or not isinstance(args.apply_delay_ms, (int, float))
            or not math.isfinite(args.apply_delay_ms) or not 0 <= args.apply_delay_ms <= 1000):
        raise ValueError("apply_delay_ms must be finite and between 0 and 1000")
    delay = args.apply_delay_ms / 1000.0
    return {
        "benchmark": "sql-replication-target-fanout",
        "synthetic": True,
        "documents": args.documents,
        "replica_targets": args.targets,
        "apply_delay_ms": args.apply_delay_ms,
        "results": [
            _run_case(documents=args.documents, targets=args.targets, delay_seconds=delay,
                      parallel=False, max_workers=args.max_workers),
            _run_case(documents=args.documents, targets=args.targets, delay_seconds=delay,
                      parallel=True, max_workers=args.max_workers),
        ],
        "limitations": [
            "Synthetic providers exercise SQLReplicationEngine orchestration, not a real SQL driver or network.",
            "Injected delay models per-replica apply latency; database lock, query, serialization, and network behavior are not represented.",
            "Parallelism is across replica targets only; operations within each target remain sequential.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=int, default=100)
    parser.add_argument("--targets", type=int, default=4)
    parser.add_argument("--apply-delay-ms", type=float, default=2.0)
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()
    try:
        report = run_benchmark(args)
    except (TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
