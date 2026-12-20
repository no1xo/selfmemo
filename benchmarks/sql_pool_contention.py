"""Synthetic SQL connection-pool contention benchmark.

Exercises DBAPIConnectionPool with deterministic DB-API stand-ins. It measures
pool acquisition contention and lease throughput, not database query latency.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import statistics
import threading
import time
from argparse import Namespace
from typing import Sequence


def _positive_int(value: int, name: str, maximum: int = 1_000_000) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0 or value > maximum:
        raise ValueError(f"{name} must be an integer between 1 and {maximum}")
    return value


def _non_negative_ms(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or value > 60_000:
        raise ValueError(f"{name} must be finite and between 0 and 60000 milliseconds")
    return float(value)


def percentile(samples_ns: Sequence[int], quantile: float) -> float | None:
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between zero and one")
    if not samples_ns:
        return None
    ordered = sorted(samples_ns)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index] / 1_000_000.0


class SyntheticConnection:
    def cursor(self):
        return object()

    def close(self):
        pass


def run_benchmark(args: Namespace) -> dict[str, object]:
    from selfmemo.sql_pool import DBAPIConnectionPool

    workers = _positive_int(args.workers, "workers", 256)
    pool_size = _positive_int(args.pool_size, "pool_size", 256)
    requests_per_worker = _positive_int(args.requests_per_worker, "requests_per_worker", 100_000)
    hold_ms = _non_negative_ms(args.hold_ms, "hold_ms")
    factory_delay_ms = _non_negative_ms(args.factory_delay_ms, "factory_delay_ms")
    acquire_timeout_ms = _non_negative_ms(args.acquire_timeout_ms, "acquire_timeout_ms")
    if acquire_timeout_ms <= 0:
        raise ValueError("acquire_timeout_ms must be positive")

    created = 0
    created_lock = threading.Lock()

    def factory():
        nonlocal created
        if factory_delay_ms:
            time.sleep(factory_delay_ms / 1000.0)
        with created_lock:
            created += 1
        return SyntheticConnection()

    pool = DBAPIConnectionPool(
        factory, max_size=pool_size, acquire_timeout=acquire_timeout_ms / 1000.0
    )
    start = threading.Barrier(workers)
    samples: list[int] = []
    samples_lock = threading.Lock()
    failures: list[str] = []
    failures_lock = threading.Lock()

    def worker(worker_id: int) -> None:
        local_samples: list[int] = []
        local_failures: list[str] = []
        start.wait(timeout=30)
        for _ in range(requests_per_worker):
            started = time.perf_counter_ns()
            try:
                with pool.connection():
                    if hold_ms:
                        time.sleep(hold_ms / 1000.0)
                local_samples.append(time.perf_counter_ns() - started)
            except TimeoutError:
                local_failures.append("TimeoutError")
        with samples_lock:
            samples.extend(local_samples)
        with failures_lock:
            failures.extend(local_failures)

    started = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(worker, worker_id) for worker_id in range(workers)]
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    failures.append(f"{type(exc).__name__}: {exc}")
        elapsed = time.perf_counter() - started
        stats = pool.stats
        attempted = workers * requests_per_worker
        succeeded = len(samples)
        timed_out = sum(item == "TimeoutError" for item in failures)
        if succeeded + timed_out != attempted or len(failures) != timed_out:
            raise RuntimeError(
                f"benchmark worker failure: attempted={attempted}, succeeded={succeeded}, "
                f"timeouts={timed_out}, errors={failures[:5]}"
            )
        if stats["created"] > pool_size or stats["leased"] != 0:
            raise RuntimeError(f"pool invariant violated after benchmark: {stats}")
        return {
            "benchmark": "sql-pool-contention",
            "configuration": {
                "workers": workers,
                "pool_size": pool_size,
                "requests_per_worker": requests_per_worker,
                "hold_ms": hold_ms,
                "factory_delay_ms": factory_delay_ms,
                "acquire_timeout_ms": acquire_timeout_ms,
            },
            "result": {
                "attempted": attempted,
                "succeeded": succeeded,
                "timeouts": timed_out,
                "elapsed_seconds": round(elapsed, 6),
                "throughput_requests_per_second": round(succeeded / elapsed, 3) if elapsed else None,
                "request_latency_ms": {
                    "p50": percentile(samples, 0.50),
                    "p95": percentile(samples, 0.95),
                    "p99": percentile(samples, 0.99),
                    "mean": round(statistics.fmean(samples) / 1_000_000.0, 3) if samples else None,
                },
                "connections_created": created,
                "pool": stats,
                "mean_wait_ms_per_contended_acquisition": round(
                    stats["acquire_wait_seconds_total"] * 1000 / stats["acquire_wait_count"], 3
                ) if stats["acquire_wait_count"] else 0.0,
            },
            "measurement_notes": [
                "Synthetic DB-API connections do not execute SQL and do not predict PostgreSQL, MySQL, or MariaDB performance.",
                "Request latency includes pool acquisition plus the synthetic lease hold; pool wait counters isolate capacity-unavailable blocking.",
                "Capacity wait includes time blocked behind leased connections or another thread's in-progress connection-factory reservation; it does not measure the creating thread's factory duration separately.",
                "No automatic retry is performed after acquisition timeout.",
            ],
        }
    finally:
        pool.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--pool-size", type=int, default=4)
    parser.add_argument("--requests-per-worker", type=int, default=100)
    parser.add_argument("--hold-ms", type=float, default=2.0)
    parser.add_argument("--factory-delay-ms", type=float, default=0.0)
    parser.add_argument("--acquire-timeout-ms", type=float, default=10000.0)
    args = parser.parse_args()
    try:
        report = run_benchmark(args)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
