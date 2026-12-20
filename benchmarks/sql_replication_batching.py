"""Live SQL benchmark for bounded transactional replica outbox batching.

Run against disposable PostgreSQL + MySQL/MariaDB databases. Setup and document
creation are excluded from the timed interval; benchmark journal rows remain.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from uuid import uuid4

from selfmemo import (
    BackendDescriptor, BackendRegistry, Chunk, Document, MariaDBStore,
    MySQLStore, PostgreSQLStore, SQLReplicationEngine,
)


def parse_batch_sizes(raw: str) -> tuple[int, ...]:
    try:
        values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError("batch_sizes must be comma-separated positive integers") from exc
    if not values or any(value < 1 or value > 256 for value in values):
        raise ValueError("batch_sizes must contain integers from 1 to 256")
    if len(values) != len(set(values)):
        raise ValueError("batch_sizes must not contain duplicates")
    return tuple(sorted(values))


def _connect(args: argparse.Namespace):
    database = os.environ.get("SELFMEMO_BENCHMARK_DATABASE")
    user = os.environ.get("SELFMEMO_BENCHMARK_USER")
    password = os.environ.get("SELFMEMO_BENCHMARK_PASSWORD")
    if not all((database, user, password)):
        raise ValueError(
            "set SELFMEMO_BENCHMARK_DATABASE, SELFMEMO_BENCHMARK_USER, "
            "and SELFMEMO_BENCHMARK_PASSWORD"
        )
    host = os.environ.get("SELFMEMO_BENCHMARK_HOST", "127.0.0.1")
    timeout = float(os.environ.get("SELFMEMO_BENCHMARK_TIMEOUT", "10"))
    primary = PostgreSQLStore.connect_postgresql(
        host=host, port=int(os.environ.get("SELFMEMO_BENCHMARK_PORT", "5432")),
        database=database, user=user, password=password,
        timeout_seconds=timeout, pool_size=args.pool_size,
        connect_kwargs={"ssl_context": False},
    )
    replica_database = os.environ.get("SELFMEMO_BENCHMARK_REPLICA_DATABASE", database)
    replica_user = os.environ.get("SELFMEMO_BENCHMARK_REPLICA_USER", user)
    replica_password = os.environ.get("SELFMEMO_BENCHMARK_REPLICA_PASSWORD", password)
    replica_port = int(os.environ.get(
        "SELFMEMO_BENCHMARK_REPLICA_PORT",
        "3307" if args.replica_dialect == "mariadb" else "3306",
    ))
    try:
        if args.replica_dialect == "mysql":
            replica = MySQLStore.connect_mysql(
                host=host, port=replica_port, database=replica_database,
                user=replica_user, password=replica_password,
                timeout_seconds=timeout, pool_size=args.pool_size,
            )
        else:
            replica = MariaDBStore.connect_mysql(
                host=host, port=replica_port, database=replica_database,
                user=replica_user, password=replica_password,
                timeout_seconds=timeout, pool_size=args.pool_size, dialect="mariadb",
            )
    except Exception:
        primary.close()
        raise
    return primary, replica


def run_benchmark(args: argparse.Namespace) -> dict[str, object]:
    batch_sizes = parse_batch_sizes(args.batch_sizes)
    if isinstance(args.documents, bool) or not isinstance(args.documents, int) or not 1 <= args.documents <= 100000:
        raise ValueError("documents must be an integer from 1 to 100000")
    if isinstance(args.chunks_per_document, bool) or not isinstance(args.chunks_per_document, int) or not 0 <= args.chunks_per_document <= 256:
        raise ValueError("chunks_per_document must be an integer from 0 to 256")
    if isinstance(args.payload_bytes, bool) or not isinstance(args.payload_bytes, int) or not 1 <= args.payload_bytes <= 1_000_000:
        raise ValueError("payload_bytes must be an integer from 1 to 1000000")
    if isinstance(args.pool_size, bool) or not isinstance(args.pool_size, int) or not 1 <= args.pool_size <= 64:
        raise ValueError("pool_size must be an integer from 1 to 64")
    if args.replica_dialect not in {"mysql", "mariadb"}:
        raise ValueError("replica_dialect must be mysql or mariadb")

    primary, replica = _connect(args)
    run_id = uuid4().hex
    target_id = "replica-bench-" + run_id[:24]
    registry = BackendRegistry()
    registry.register(BackendDescriptor(
        "primary-bench", "sql", "postgresql", "remote", role="primary", priority=1,
    ), primary)
    registry.register(BackendDescriptor(
        target_id, "sql", args.replica_dialect, "remote", role="replica", priority=2,
    ), replica)
    engine = SQLReplicationEngine(
        registry, primary_backend_id="primary-bench",
        worker_id="replication-batch-bench-" + run_id, lease_ttl_seconds=120,
    )
    payload = "x" * args.payload_bytes
    results = []
    try:
        for batch_size in batch_sizes:
            document_ids = []
            for index in range(args.documents):
                document_id = f"sql-repl-batch-{run_id}-{batch_size}-{index}"
                document_ids.append(document_id)
                document = Document(document_id, payload, {"benchmark": True})
                chunks = [
                    Chunk(
                        f"{document_id}-chunk-{chunk_index}", document_id,
                        payload, chunk_index, {"benchmark": True},
                    )
                    for chunk_index in range(args.chunks_per_document)
                ]
                engine.upsert(document, chunks, target_backend_ids=(target_id,))

            started = time.perf_counter()
            report = engine.reconcile_pending(
                limit=args.documents, batch_size=batch_size,
            )
            elapsed = time.perf_counter() - started
            pending = primary.pending_replication(
                limit=args.documents + 1, target_backend_id=target_id,
            )
            if (report.scanned != args.documents or report.replicated != args.documents
                    or report.failed or report.superseded or report.lease_skipped or pending):
                raise RuntimeError(
                    f"batch correctness invariant failed for batch_size={batch_size}: "
                    f"report={report}, pending={len(pending)}"
                )
            results.append({
                "batch_size": batch_size,
                "documents": args.documents,
                "chunks_per_document": args.chunks_per_document,
                "replication_operations": report.scanned,
                "elapsed_seconds": round(elapsed, 6),
                "documents_per_second": round(args.documents / elapsed, 3) if elapsed else None,
                "replicated": report.replicated,
                "failed": report.failed,
                "superseded": report.superseded,
                "lease_skipped": report.lease_skipped,
                "pending_after": len(pending),
            })
            for document_id in document_ids:
                primary.delete_document(document_id)
                replica.delete_document(document_id)
    finally:
        replica.close()
        primary.close()

    return {
        "benchmark": "live-sql-replication-batching",
        "primary_dialect": "postgresql",
        "replica_dialect": args.replica_dialect,
        "documents_per_batch_size": args.documents,
        "payload_bytes": args.payload_bytes,
        "pool_size": args.pool_size,
        "results": results,
        "limitations": [
            "Uses live SQL adapters and CI service databases, but not production hardware or network topology.",
            "Document/outbox creation is excluded from timed intervals; reconciliation, fencing, and acknowledgements are included.",
            "Journal events are retained in the disposable primary database; benchmark documents are removed after each run.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica-dialect", choices=("mysql", "mariadb"), default="mysql")
    parser.add_argument("--documents", type=int, default=256)
    parser.add_argument("--chunks-per-document", type=int, default=2)
    parser.add_argument("--payload-bytes", type=int, default=512)
    parser.add_argument("--batch-sizes", default="1,4,16,64")
    parser.add_argument("--pool-size", type=int, default=8)
    args = parser.parse_args()
    try:
        report = run_benchmark(args)
    except (ValueError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
