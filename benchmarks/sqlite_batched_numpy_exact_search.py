#!/usr/bin/env python3
"""Evaluate batched exact NumPy retrieval against repeated single-query search.

Research-only: this benchmark does not change SQLiteVectorStore production behavior.
"""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from selfmemo import EmbeddingSpace, SQLiteVectorStore, VectorRecord
from selfmemo.models import SearchResult


def percentile(samples: list[float], fraction: float) -> float:
    values = sorted(samples)
    return round(values[min(len(values) - 1, int((len(values) - 1) * fraction))] * 1000, 4)


def summary(samples: list[float]) -> dict[str, float]:
    return {
        "p50_ms": percentile(samples, .50),
        "p95_ms": percentile(samples, .95),
        "p99_ms": percentile(samples, .99),
        "mean_ms": round(statistics.mean(samples) * 1000, 4),
    }


def make_records(matrix: np.ndarray, space: EmbeddingSpace):
    for start in range(0, len(matrix), 500):
        yield [
            VectorRecord(
                document_id=f"doc-{i:08d}",
                chunk_id=f"chunk-{i:08d}",
                space=space,
                values=tuple(float(v) for v in matrix[i]),
                metadata={"ordinal": i},
                text=f"synthetic text {i}",
            )
            for i in range(start, min(start + 500, len(matrix)))
        ]


def batch_search(
    store: SQLiteVectorStore,
    queries,
    *,
    space: EmbeddingSpace,
    limit: int,
    vector_count: int,
) -> tuple[list[list[SearchResult]], int, int]:
    """Measure the public batch API and its bounded score-matrix footprint."""
    results = store.search_vectors_batch(queries, space=space, limit=limit)
    block_size = 32
    score_bytes = vector_count * min(len(queries), block_size) * 8
    hydration_queries = 0
    for offset in range(0, len(results), block_size):
        union = {
            item.chunk_id
            for row in results[offset:offset + block_size]
            for item in row
        }
        hydration_queries += (len(union) + 899) // 900
    return results, score_bytes, hydration_queries


def run_case(
    count: int,
    dimensions: int,
    batch_sizes: list[int],
    repeats: int,
    seed: int,
    limit: int,
) -> dict[str, object]:
    rng = np.random.default_rng(seed + count + dimensions)
    vectors = rng.standard_normal((count, dimensions), dtype=np.float64)
    queries = rng.standard_normal((max(batch_sizes), dimensions), dtype=np.float64)
    space = EmbeddingSpace("benchmark", f"sqlite-batch-{count}", "1", dimensions)

    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "vectors.sqlite"
        with SQLiteVectorStore(database) as writer:
            for batch in make_records(vectors, space):
                writer.upsert_vectors(batch)

        store = SQLiteVectorStore(database, numpy_cache_max_bytes=512 * 1024 * 1024)
        try:
            # Build the exact cache once before measuring warm retrieval.
            store.search_vectors(tuple(float(v) for v in queries[0]), space=space, limit=limit)
            results = []
            for batch_size in batch_sizes:
                query_batch = queries[:batch_size]
                query_tuples = [
                    tuple(float(v) for v in query) for query in query_batch
                ]
                expected = [
                    store.search_vectors(query, space=space, limit=limit)
                    for query in query_tuples
                ]
                actual, score_bytes, hydration_queries = batch_search(
                    store, query_tuples, space=space, limit=limit, vector_count=count
                )
                for expected_row, actual_row in zip(expected, actual):
                    assert [item.chunk_id for item in actual_row] == [
                        item.chunk_id for item in expected_row
                    ]
                    assert all(
                        abs(left.score - right.score) <= 1e-12
                        for left, right in zip(actual_row, expected_row)
                    )

                repeated_samples: list[float] = []
                batch_samples: list[float] = []
                for _ in range(repeats):
                    started = time.perf_counter()
                    for query in query_tuples:
                        store.search_vectors(query, space=space, limit=limit)
                    repeated_samples.append(time.perf_counter() - started)

                    started = time.perf_counter()
                    batch_search(store, query_tuples, space=space, limit=limit, vector_count=count)
                    batch_samples.append(time.perf_counter() - started)

                repeated = summary(repeated_samples)
                batched = summary(batch_samples)
                results.append({
                    "batch_size": batch_size,
                    "exact_top_k_matches": len(actual),
                    "exact_top_k_total": batch_size,
                    "score_matrix_bytes": score_bytes,
                    "selected_id_union_size": len({
                        item.chunk_id for row in actual for item in row
                    }),
                    "batch_hydration_queries": hydration_queries,
                    "repeated_single_query": repeated,
                    "batched_exact_search": batched,
                    "throughput_speedup_p50": round(
                        repeated["p50_ms"] / max(batched["p50_ms"], 1e-9), 4
                    ),
                    "all_queries_exact": True,
                })

            # A separate connection commits a write; the next batch must rebuild its snapshot.
            extra = VectorRecord(
                "external-doc", "external-batch-vector", space,
                tuple(float(v) for v in queries[0]),
                metadata={"external": True}, text="external write",
            )
            with SQLiteVectorStore(database) as writer:
                writer.upsert_vectors([extra])
            external_queries = [
                tuple(float(v) for v in query)
                for query in queries[:min(4, max(batch_sizes))]
            ]
            external_actual, _, _ = batch_search(
                store, external_queries, space=space, limit=limit, vector_count=count
            )
            external_expected = [
                store.search_vectors(query, space=space, limit=limit)
                for query in external_queries
            ]
            external_parity = all(
                [x.chunk_id for x in left] == [x.chunk_id for x in right]
                and all(abs(a.score - b.score) <= 1e-12 for a, b in zip(left, right))
                for left, right in zip(external_actual, external_expected)
            )
            return {
                "vectors": count,
                "dimensions": dimensions,
                "k": limit,
                "results": results,
                "external_write_invalidation_parity": external_parity,
                "all_batches_exact": all(item["all_queries_exact"] for item in results)
                and external_parity,
            }
        finally:
            store.close()


def adversarial_ties(dimensions: int, seed: int, limit: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    query = np.zeros(dimensions, dtype=np.float64)
    query[0] = 1.0
    values = 0.5 + np.arange(128, dtype=np.float64) * 1e-9
    values[-2] = values[-1]
    vectors = np.zeros((len(values), dimensions), dtype=np.float64)
    vectors[:, 0] = values
    vectors[:, 1] = np.sqrt(1.0 - values * values)
    space = EmbeddingSpace("benchmark", "sqlite-batch-ties", "1", dimensions)
    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "ties.sqlite"
        with SQLiteVectorStore(database) as writer:
            for batch in make_records(vectors, space):
                writer.upsert_vectors(batch)
        store = SQLiteVectorStore(database, numpy_cache_max_bytes=16 * 1024 * 1024)
        try:
            expected = store.search_vectors(tuple(query), space=space, limit=limit)
            actual, _, _ = batch_search(
                store, [tuple(float(v) for v in query)], space=space, limit=limit, vector_count=len(vectors)
            )
            expected_ids = [item.chunk_id for item in expected]
            actual_ids = [item.chunk_id for item in actual[0]]
            return {
                "exact_top_k_match": actual_ids == expected_ids,
                "exact_duplicate_tie_order": actual_ids[:2] == [
                    "chunk-00000126", "chunk-00000127"
                ],
                "top_k": limit,
            }
        finally:
            store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", default="1000,5000,10000")
    parser.add_argument("--batch-sizes", default="1,4,16,32")
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=147)
    args = parser.parse_args()
    counts = [int(value) for value in args.counts.split(",")]
    batch_sizes = [int(value) for value in args.batch_sizes.split(",")]
    if (
        not counts or not batch_sizes or any(value <= 0 for value in counts + batch_sizes)
        or min(args.dimensions, args.k, args.repeats) <= 0
        or len(set(counts)) != len(counts) or len(set(batch_sizes)) != len(batch_sizes)
    ):
        parser.error("counts, batch sizes, dimensions, k and repeats must be positive and unique")
    if max(counts) * args.dimensions > 10_000_000:
        parser.error("counts * dimensions exceeds the 10,000,000 element safety bound")
    if max(batch_sizes) * args.dimensions > 1_000_000:
        parser.error("batch-sizes * dimensions exceeds the 1,000,000 element safety bound")

    report = {
        "benchmark": "sqlite-batched-numpy-exact-search",
        "synthetic": True,
        "seed": args.seed,
        "results": [
            run_case(count, args.dimensions, batch_sizes, args.repeats, args.seed, args.k)
            for count in counts
        ],
        "adversarial_ties": adversarial_ties(args.dimensions, args.seed, args.k),
        "limitations": [
            "Synthetic Gaussian vectors and constructed exact ties; production query distributions may differ.",
            "The benchmark exercises the public SQLiteVectorStore.search_vectors_batch API.",
            "NumPy score-matrix memory is bounded by vector_count * min(batch_size, 32) float64 values.",
            "Synthetic results do not establish production workload performance.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
