#!/usr/bin/env python3
"""Benchmark the opt-in bounded NumPy exact cache against SQLite JSON exact search."""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
from selfmemo import EmbeddingSpace, SQLiteVectorStore, VectorRecord


def summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    def percentile(fraction: float) -> float:
        return round(ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))] * 1000, 4)
    return {
        "p50_ms": percentile(0.50),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
        "mean_ms": round(statistics.mean(values) * 1000, 4),
    }


def run_case(count: int, dimensions: int, query_count: int, k: int, cache_bytes: int, seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed + count)
    vectors = rng.standard_normal((count, dimensions), dtype=np.float64)
    queries = rng.standard_normal((query_count, dimensions), dtype=np.float64)
    space = EmbeddingSpace("benchmark", "numpy-cache", "1", dimensions)

    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "vectors.db"
        with SQLiteVectorStore(database) as writer:
            for start in range(0, count, 256):
                records = [
                    VectorRecord(
                        f"doc-{index:08d}", f"chunk-{index:08d}", space,
                        tuple(float(value) for value in vectors[index]),
                        metadata={"ordinal": index}, text=f"synthetic document {index}",
                    )
                    for index in range(start, min(count, start + 256))
                ]
                writer.upsert_vectors(records)

        with SQLiteVectorStore(database) as baseline, SQLiteVectorStore(
            database, numpy_cache_max_bytes=cache_bytes
        ) as cached:
            baseline_latencies = []
            cached_latencies = []
            parity = 0
            cold_started = time.perf_counter()
            first_expected = baseline.search_vectors(tuple(queries[0]), space=space, limit=k)
            first_baseline_seconds = time.perf_counter() - cold_started
            cold_started = time.perf_counter()
            first_actual = cached.search_vectors(tuple(queries[0]), space=space, limit=k)
            cold_seconds = time.perf_counter() - cold_started
            parity += [item.chunk_id for item in first_actual] == [item.chunk_id for item in first_expected]
            baseline_latencies.append(first_baseline_seconds)
            cached_latencies.append(cold_seconds)

            for query in queries[1:]:
                started = time.perf_counter()
                expected = baseline.search_vectors(tuple(query), space=space, limit=k)
                baseline_latencies.append(time.perf_counter() - started)
                started = time.perf_counter()
                actual = cached.search_vectors(tuple(query), space=space, limit=k)
                cached_latencies.append(time.perf_counter() - started)
                parity += [item.chunk_id for item in actual] == [item.chunk_id for item in expected]

            # Commit through a third connection; the cached reader must detect it.
            new_record = VectorRecord(
                "doc-external", "chunk-external", space,
                tuple(float(value) for value in rng.standard_normal(dimensions)),
                metadata={"external": True}, text="external writer probe",
            )
            with SQLiteVectorStore(database) as external_writer:
                external_writer.upsert_vectors([new_record])
            started = time.perf_counter()
            after_external_write = cached.search_vectors(tuple(queries[0]), space=space, limit=k)
            invalidation_rebuild_seconds = time.perf_counter() - started
            expected_after_write = baseline.search_vectors(tuple(queries[0]), space=space, limit=k)
            invalidation_parity = [item.chunk_id for item in after_external_write] == [
                item.chunk_id for item in expected_after_write
            ]

            return {
                "vectors": count,
                "dimensions": dimensions,
                "queries": query_count,
                "k": k,
                "baseline_sqlite_json": summary(baseline_latencies),
                "numpy_cache_warm_including_first_cold_query": summary(cached_latencies),
                "cache_first_query_ms": round(cold_seconds * 1000, 4),
                "external_write_invalidation_rebuild_ms": round(invalidation_rebuild_seconds * 1000, 4),
                "cache_bytes": cached._numpy_cache_bytes,
                "cache_budget_bytes": cache_bytes,
                "exact_top_k_matches": parity,
                "external_write_invalidation_parity": invalidation_parity,
            }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", default="1000,5000,10000")
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--cache-mib", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    counts = tuple(int(value) for value in args.counts.split(","))
    if not counts or any(value <= 0 for value in counts):
        parser.error("--counts must contain positive integers")
    if min(args.dimensions, args.queries, args.k, args.cache_mib) <= 0:
        parser.error("dimensions, queries, k, and cache-mib must be positive")
    report = {
        "benchmark": "sqlite-bounded-numpy-exact-cache",
        "synthetic": True,
        "seed": args.seed,
        "results": [
            run_case(count, args.dimensions, args.queries, args.k, args.cache_mib * 1024 * 1024, args.seed)
            for count in counts
        ],
        "limitations": [
            "Synthetic Gaussian vectors do not model all production embedding distributions.",
            "Cache memory reports retained NumPy array bytes; Python and SQLite allocator overhead is excluded.",
            "The cold query includes snapshot validation, cache build, and the first exact query.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
