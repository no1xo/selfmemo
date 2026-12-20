"""Opt-in SQL replication-journal contention benchmark.

Run only against a disposable database: each measured write intentionally
creates a document and an immutable journal event. The harness does not
silently prune journal history or delete benchmark data.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
import statistics
import time
from typing import Sequence
from uuid import uuid4


def parse_worker_levels(raw: str) -> tuple[int, ...]:
    """Parse a stable, ascending list of distinct positive worker counts."""
    try:
        values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError("workers must be comma-separated positive integers") from exc
    if not values or any(value <= 0 for value in values):
        raise ValueError("workers must contain at least one positive integer")
    if len(values) != len(set(values)):
        raise ValueError("workers must not contain duplicates")
    if max(values) > 64:
        raise ValueError("workers cannot exceed 64")
    return tuple(sorted(values))


def percentile(values: Sequence[int], quantile: float) -> float | None:
    """Return a nearest-rank percentile in milliseconds, or None for no samples."""
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between zero and one")
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index] / 1_000_000.0


def _provider(dialect: str, pool_size: int):
    host = os.environ.get("SELFMEMO_BENCHMARK_HOST", "127.0.0.1")
    database = os.environ.get("SELFMEMO_BENCHMARK_DATABASE")
    user = os.environ.get("SELFMEMO_BENCHMARK_USER")
    password = os.environ.get("SELFMEMO_BENCHMARK_PASSWORD")
    if not all((database, user, password)):
        raise ValueError(
            "set SELFMEMO_BENCHMARK_DATABASE, SELFMEMO_BENCHMARK_USER, "
            "and SELFMEMO_BENCHMARK_PASSWORD"
        )
    timeout = float(os.environ.get("SELFMEMO_BENCHMARK_TIMEOUT", "10"))
    if dialect == "postgresql":
        from selfmemo import PostgreSQLStore
        return PostgreSQLStore.connect_postgresql(
            host=host, port=int(os.environ.get("SELFMEMO_BENCHMARK_PORT", "5432")),
            database=database, user=user, password=password,
            timeout_seconds=timeout, pool_size=pool_size,
            connect_kwargs={"ssl_context": False},
        )
    if dialect == "mysql":
        from selfmemo import MySQLStore
        return MySQLStore.connect_mysql(
            host=host, port=int(os.environ.get("SELFMEMO_BENCHMARK_PORT", "3306")),
            database=database, user=user, password=password,
            timeout_seconds=timeout, pool_size=pool_size,
        )
    from selfmemo import MariaDBStore
    return MariaDBStore.connect_mysql(
        host=host, port=int(os.environ.get("SELFMEMO_BENCHMARK_PORT", "3307")),
        database=database, user=user, password=password,
        timeout_seconds=timeout, pool_size=pool_size, dialect="mariadb",
    )


def _summarize(samples_ns: list[int], elapsed_seconds: float) -> dict[str, object]:
    successful = len(samples_ns)
    return {
        "successful_writes": successful,
        "elapsed_seconds": round(elapsed_seconds, 6),
        "throughput_writes_per_second": round(successful / elapsed_seconds, 3)
        if elapsed_seconds > 0 else None,
        "latency_ms": {
            "p50": percentile(samples_ns, 0.50),
            "p95": percentile(samples_ns, 0.95),
            "p99": percentile(samples_ns, 0.99),
            "mean": round(statistics.fmean(samples_ns) / 1_000_000.0, 3)
            if samples_ns else None,
        },
    }


def _journal_statement_kind(sql: str) -> str | None:
    """Classify SQL statements that expose journal-clock wait and append costs."""
    normalized = " ".join(sql.strip().upper().split())
    if normalized.startswith("UPDATE SELFMEMO_REPLICATION_CLOCK "):
        return "clock_update"
    if normalized.startswith("SELECT SEQUENCE_VALUE FROM SELFMEMO_REPLICATION_CLOCK "):
        return "clock_select"
    if normalized.startswith("INSERT INTO SELFMEMO_REPLICATION_JOURNAL("):
        return "journal_header_insert"
    if normalized.startswith("INSERT INTO SELFMEMO_REPLICATION_JOURNAL_CHUNKS "):
        return "journal_chunk_insert"
    return None


def _validate_clock_mode(dialect: str, clock_mode: str) -> None:
    if clock_mode not in {"default", "postgresql-update-returning"}:
        raise ValueError("unsupported clock mode")
    if clock_mode == "postgresql-update-returning" and dialect != "postgresql":
        raise ValueError("postgresql-update-returning is supported only for PostgreSQL")


def _validate_transaction_hold_ms(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("transaction_hold_ms must be finite and non-negative")
    return float(value)


def _record_replication_change_postgresql_returning(
    provider, connection, document_id: str, operation: str,
    payload: dict[str, object],
) -> int:
    """Benchmark-only equivalent using UPDATE RETURNING to avoid the follow-up SELECT."""
    if operation not in {"upsert", "delete"}:
        raise ValueError("journal operation must be 'upsert' or 'delete'")
    rows, _ = provider._execute(
        connection,
        "UPDATE selfmemo_replication_clock "
        "SET sequence_value=sequence_value+1 WHERE singleton=1 "
        "RETURNING sequence_value",
    )
    if not rows:
        raise RuntimeError("replication journal clock row is missing")
    sequence = int(rows[0]["sequence_value"])
    header = {"document": payload.get("document")} if operation == "upsert" else {}
    provider._execute(
        connection,
        "INSERT INTO selfmemo_replication_journal(sequence_value, document_id, operation, payload_json) "
        "VALUES (%s, %s, %s, %s)",
        (sequence, document_id, operation, json.dumps(header, ensure_ascii=False)),
    )
    chunks = payload.get("chunks", []) if operation == "upsert" else []
    if not isinstance(chunks, list):
        raise ValueError("journal upsert chunks must be a list")
    for raw in chunks:
        provider._execute(
            connection,
            "INSERT INTO selfmemo_replication_journal_chunks "
            "(sequence_value, chunk_id, document_id, text, ordinal, metadata_json) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (sequence, raw["id"], raw["document_id"], raw["text"], raw["ordinal"],
             json.dumps(raw.get("metadata", {}), ensure_ascii=False)),
        )
    return sequence


def _statement_summary(samples_ns: list[int]) -> dict[str, object]:
    return {
        "count": len(samples_ns),
        "p50": percentile(samples_ns, 0.50),
        "p95": percentile(samples_ns, 0.95),
        "p99": percentile(samples_ns, 0.99),
    }


def run_benchmark(args: argparse.Namespace) -> dict[str, object]:
    from selfmemo import Chunk, Document

    levels = parse_worker_levels(args.workers)
    _validate_clock_mode(args.dialect, args.clock_mode)
    args.transaction_hold_ms = _validate_transaction_hold_ms(args.transaction_hold_ms)
    if (args.iterations <= 0 or args.warmup < 0 or args.payload_bytes <= 0
            or args.chunks < 0 or args.transaction_hold_ms < 0):
        raise ValueError("iterations/payload_bytes must be positive; warmup/chunks/transaction_hold_ms must be non-negative")
    provider = _provider(args.dialect, max(levels))
    journal_samples: list[int] = []
    statement_samples: dict[str, list[int]] = {
        "clock_update": [],
        "clock_select": [],
        "journal_header_insert": [],
        "journal_chunk_insert": [],
    }
    original_execute = provider._execute
    original_record = provider._record_replication_change
    record_impl = original_record
    if args.clock_mode == "postgresql-update-returning":
        record_impl = lambda connection, document_id, operation, payload: (
            _record_replication_change_postgresql_returning(
                provider, connection, document_id, operation, payload
            )
        )

    def timed_execute(connection, sql, params=()):
        kind = _journal_statement_kind(sql)
        started = time.perf_counter_ns() if kind else 0
        try:
            return original_execute(connection, sql, params)
        finally:
            if kind:
                statement_samples[kind].append(time.perf_counter_ns() - started)

    def timed_record(*record_args, **record_kwargs):
        started = time.perf_counter_ns()
        try:
            result = record_impl(*record_args, **record_kwargs)
        finally:
            journal_samples.append(time.perf_counter_ns() - started)
        # Deliberately extend the primary transaction after journal append to
        # model application work performed before commit. This isolates the
        # effect of lock-hold duration without changing production code.
        if args.transaction_hold_ms:
            time.sleep(args.transaction_hold_ms / 1000.0)
        return result

    # Instrument only this benchmark instance; production code is untouched.
    # The clock UPDATE duration includes database-side row-lock waiting.
    provider._execute = timed_execute
    provider._record_replication_change = timed_record
    run_id = uuid4().hex
    payload = "x" * args.payload_bytes
    results = []
    try:
        for workers in levels:
            def write(index: int, phase: str) -> int:
                document_id = f"journal-bench-{run_id}-{workers}-{phase}-{index}"
                document = Document(document_id, payload, {"benchmark": True})
                chunks = [
                    Chunk(f"{document_id}-chunk-{chunk_index}", document_id,
                          payload, chunk_index, {"benchmark": True})
                    for chunk_index in range(args.chunks)
                ]
                started = time.perf_counter_ns()
                provider.upsert_document(document, chunks)
                return time.perf_counter_ns() - started

            if args.warmup:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    list(executor.map(lambda index: write(index, "warmup"),
                                      range(args.warmup)))

            journal_samples.clear()
            for samples in statement_samples.values():
                samples.clear()
            started = time.perf_counter()
            samples_ns: list[int] = []
            errors: list[str] = []
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(write, index, "measure")
                           for index in range(args.iterations)]
                for future in as_completed(futures):
                    try:
                        samples_ns.append(future.result())
                    except Exception as exc:
                        errors.append(f"{type(exc).__name__}: {exc}")
            elapsed = time.perf_counter() - started
            results.append({
                "workers": workers,
                **_summarize(samples_ns, elapsed),
                "journal_append_ms": {
                    "p50": percentile(journal_samples, 0.50),
                    "p95": percentile(journal_samples, 0.95),
                    "p99": percentile(journal_samples, 0.99),
                },
                "journal_statement_ms": {
                    name: _statement_summary(samples)
                    for name, samples in statement_samples.items()
                },
                "errors": errors,
            })
    finally:
        provider.close()

    return {
        "benchmark": "sql-replication-journal-contention",
        "run_id": run_id,
        "dialect": args.dialect,
        "clock_mode": args.clock_mode,
        "iterations_per_worker_level": args.iterations,
        "warmup_writes_per_worker_level": args.warmup,
        "payload_bytes_per_document_and_chunk": args.payload_bytes,
        "chunks_per_document": args.chunks,
        "post_journal_transaction_hold_ms": args.transaction_hold_ms,
        "worker_levels": list(levels),
        "results": results,
        "data_policy": (
            "Benchmark documents and journal events are intentionally retained. "
            "Use a disposable database; no journal pruning or cleanup is performed."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dialect", choices=("postgresql", "mysql", "mariadb"),
                        default=os.environ.get("SELFMEMO_BENCHMARK_DIALECT", "postgresql"))
    parser.add_argument("--workers", default="1,2,4,8")
    parser.add_argument("--clock-mode", choices=("default", "postgresql-update-returning"), default="default")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--payload-bytes", type=int, default=256)
    parser.add_argument("--chunks", type=int, default=0)
    parser.add_argument("--transaction-hold-ms", type=float, default=0.0,
                        help="artificial delay after journal append and before transaction commit")
    args = parser.parse_args()
    try:
        report = run_benchmark(args)
    except (ValueError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 1 if any(item["errors"] for item in report["results"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
