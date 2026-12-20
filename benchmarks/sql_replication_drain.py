"""Live SQL primary-to-replica outbox drain benchmark.

Run only against disposable PostgreSQL/MySQL/MariaDB databases. Benchmark
documents and their replication journal history are intentionally retained;
the harness never prunes or silently deletes data.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from argparse import Namespace
from typing import Sequence
from uuid import uuid4


def _positive_int(value: int, name: str, maximum: int = 100_000) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer between 1 and {maximum}")
    return value


def percentile(samples_ns: Sequence[int], quantile: float) -> float | None:
    """Nearest-rank latency percentile in milliseconds."""
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between zero and one")
    if not samples_ns:
        return None
    ordered = sorted(samples_ns)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index] / 1_000_000.0


def summarize(samples_ns: Sequence[int]) -> dict[str, float | int | None]:
    return {
        "count": len(samples_ns),
        "p50": percentile(samples_ns, 0.50),
        "p95": percentile(samples_ns, 0.95),
        "p99": percentile(samples_ns, 0.99),
        "mean": round(statistics.fmean(samples_ns) / 1_000_000.0, 3)
        if samples_ns else None,
    }


def _connect_primary(pool_size: int):
    from selfmemo import PostgreSQLStore

    database = os.environ.get("SELFMEMO_BENCHMARK_DATABASE")
    user = os.environ.get("SELFMEMO_BENCHMARK_USER")
    password = os.environ.get("SELFMEMO_BENCHMARK_PASSWORD")
    if not all((database, user, password)):
        raise ValueError(
            "set SELFMEMO_BENCHMARK_DATABASE, SELFMEMO_BENCHMARK_USER, "
            "and SELFMEMO_BENCHMARK_PASSWORD"
        )
    return PostgreSQLStore.connect_postgresql(
        host=os.environ.get("SELFMEMO_BENCHMARK_HOST", "127.0.0.1"),
        port=int(os.environ.get("SELFMEMO_BENCHMARK_PORT", "5432")),
        database=database, user=user, password=password,
        timeout_seconds=float(os.environ.get("SELFMEMO_BENCHMARK_TIMEOUT", "10")),
        pool_size=pool_size, connect_kwargs={"ssl_context": False},
    )


def _connect_replica(dialect: str, pool_size: int):
    database = os.environ.get("SELFMEMO_REPLICA_DATABASE", os.environ.get("SELFMEMO_BENCHMARK_DATABASE"))
    user = os.environ.get("SELFMEMO_REPLICA_USER")
    password = os.environ.get("SELFMEMO_REPLICA_PASSWORD")
    if not all((database, user, password)):
        raise ValueError(
            "set SELFMEMO_REPLICA_DATABASE, SELFMEMO_REPLICA_USER, "
            "and SELFMEMO_REPLICA_PASSWORD"
        )
    host = os.environ.get("SELFMEMO_REPLICA_HOST", "127.0.0.1")
    timeout = float(os.environ.get("SELFMEMO_BENCHMARK_TIMEOUT", "10"))
    port = int(os.environ.get(
        "SELFMEMO_REPLICA_PORT", "3306" if dialect == "mysql" else "3307"
    ))
    if dialect == "mysql":
        from selfmemo import MySQLStore
        return MySQLStore.connect_mysql(
            host=host, port=port, database=database, user=user, password=password,
            timeout_seconds=timeout, pool_size=pool_size,
        )
    from selfmemo import MariaDBStore
    return MariaDBStore.connect_mysql(
        host=host, port=port, database=database, user=user, password=password,
        timeout_seconds=timeout, pool_size=pool_size, dialect="mariadb",
    )


def run_benchmark(args: Namespace) -> dict[str, object]:
    from selfmemo import BackendDescriptor, BackendRegistry, Chunk, Document, SQLReplicationEngine

    documents = _positive_int(args.documents, "documents")
    chunks_per_document = _positive_int(args.chunks_per_document, "chunks_per_document", 10_000)
    payload_bytes = _positive_int(args.payload_bytes, "payload_bytes", 1_000_000)
    pool_size = _positive_int(args.pool_size, "pool_size", 128)
    batch_size = _positive_int(args.batch_size, "batch_size", 1000)
    if args.replica_dialect not in {"mysql", "mariadb"}:
        raise ValueError("replica_dialect must be mysql or mariadb")

    primary = _connect_primary(pool_size)
    replica = _connect_replica(args.replica_dialect, pool_size)
    run_id = uuid4().hex
    replica_id = "benchmark-replica-" + args.replica_dialect
    registry = BackendRegistry()
    registry.register(BackendDescriptor(
        "benchmark-primary", "sql", "postgresql", "remote",
        role="primary", priority=1,
    ), primary)
    registry.register(BackendDescriptor(
        replica_id, "sql", args.replica_dialect, "remote",
        role="replica", priority=2,
    ), replica)
    engine = SQLReplicationEngine(
        registry, worker_id="replication-benchmark-" + run_id,
        lease_ttl_seconds=120.0,
    )

    samples: dict[str, list[int]] = {
        "lease_acquire": [], "lease_renew": [], "replica_fence": [],
        "replica_apply_single": [], "replica_apply_batch": [], "primary_ack": [],
    }
    counters = {name: 0 for name in samples}
    counters["replica_mutations_applied"] = 0

    def instrument(provider, method_name, metric_name, *, mutation_count=False):
        original = getattr(provider, method_name)

        def measured(*call_args, **call_kwargs):
            started = time.perf_counter_ns()
            try:
                return original(*call_args, **call_kwargs)
            finally:
                samples[metric_name].append(time.perf_counter_ns() - started)
                counters[metric_name] += 1
                if mutation_count:
                    counters["replica_mutations_applied"] += len(call_args[2])

        setattr(provider, method_name, measured)

    instrument(primary, "acquire_coordination_lease", "lease_acquire")
    instrument(primary, "renew_coordination_lease", "lease_renew")
    instrument(primary, "complete_replication", "primary_ack")
    instrument(replica, "advance_replication_fence", "replica_fence")
    instrument(replica, "apply_replication_fenced", "replica_apply_single")
    instrument(replica, "apply_replication_fenced_batch", "replica_apply_batch",
               mutation_count=True)

    text = "x" * payload_bytes
    try:
        # Queueing is deliberately excluded from the drain interval.
        for index in range(documents):
            document_id = f"sql-repl-bench-{run_id}-{index}"
            document = Document(document_id, text, {"benchmark_run": run_id})
            chunks = [
                Chunk(
                    f"{document_id}-chunk-{chunk_index}", document_id, text,
                    chunk_index, {"benchmark_run": run_id},
                )
                for chunk_index in range(chunks_per_document)
            ]
            engine.upsert(document, chunks, target_backend_ids=[replica_id])

        pending = primary.pending_replication(limit=documents + 1)
        if len(pending) != documents or any(
            item["target_backend_id"] != replica_id for item in pending
        ):
            raise RuntimeError(
                "benchmark database contains unrelated pending replication intents; "
                "use a clean disposable database"
            )

        started = time.perf_counter()
        report = engine.reconcile_pending(limit=documents, batch_size=batch_size)
        elapsed = time.perf_counter() - started
        if (report.scanned != documents or report.replicated != documents
                or report.failed or report.superseded or report.lease_skipped):
            raise RuntimeError(f"replication drain incomplete: {report}")

        return {
            "benchmark": "sql-replication-outbox-drain",
            "run_id": run_id,
            "primary_dialect": "postgresql",
            "replica_dialect": args.replica_dialect,
            "configuration": {
                "documents": documents,
                "chunks_per_document": chunks_per_document,
                "payload_bytes_per_document_and_chunk": payload_bytes,
                "pool_size_per_database": pool_size,
                "batch_size_documents": batch_size,
                "lease_ttl_seconds": 120.0,
            },
            "result": {
                "scanned": report.scanned,
                "replicated": report.replicated,
                "failed": report.failed,
                "superseded": report.superseded,
                "lease_skipped": report.lease_skipped,
                "elapsed_seconds": round(elapsed, 6),
                "documents_per_second": round(documents / elapsed, 3) if elapsed else None,
                "operation_counts": counters,
                "operation_latency_ms": {
                    name: summarize(values) for name, values in samples.items()
                },
            },
            "measurement_notes": [
                "Uses the real SQLReplicationEngine and live PostgreSQL plus replica SQL adapters.",
                "Queue population is excluded; drain includes primary lease acquisition, per-item lease renewals, fenced replica mutations, and primary acknowledgements.",
                "With batch_size=1, the compatibility path renews the lease and applies one fenced mutation per item; larger sizes use one lease renewal and one atomic replica transaction per bounded batch when supported.",
                "Benchmark documents and journal records are retained. Use disposable databases and do not run against production data.",
                "This is a single-worker drain measurement; it does not claim parallel replication throughput.",
            ],
        }
    finally:
        primary.close()
        replica.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica-dialect", choices=("mysql", "mariadb"), required=True)
    parser.add_argument("--documents", type=int, default=256)
    parser.add_argument("--chunks-per-document", type=int, default=2)
    parser.add_argument("--payload-bytes", type=int, default=256)
    parser.add_argument("--pool-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    try:
        report = run_benchmark(args)
    except (ValueError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
