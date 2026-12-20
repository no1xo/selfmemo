"""Compare exact SQLite cosine search with HNSW ANN using exact results as ground truth.

Optional benchmark dependencies: numpy and hnswlib. The benchmark does not
change the production SQLiteVectorStore implementation.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import tempfile
import time
from pathlib import Path

from selfmemo import EmbeddingSpace, SQLiteVectorStore, VectorRecord


def parse_int_list(raw: str, *, name: str, minimum: int, maximum: int) -> tuple[int, ...]:
    try:
        values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"{name} must be comma-separated integers") from exc
    if not values or any(value < minimum or value > maximum for value in values):
        raise ValueError(f"{name} values must be from {minimum} to {maximum}")
    if len(values) != len(set(values)):
        raise ValueError(f"{name} must not contain duplicates")
    return tuple(sorted(values))


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def _latency_summary(latencies: list[float]) -> dict[str, float]:
    return {
        "p50_ms": round(statistics.median(latencies) * 1000, 4),
        "p95_ms": round(_percentile(latencies, 0.95) * 1000, 4),
        "p99_ms": round(_percentile(latencies, 0.99) * 1000, 4),
        "mean_ms": round(statistics.fmean(latencies) * 1000, 4),
        "queries_per_second": round(len(latencies) / sum(latencies), 3) if sum(latencies) else 0.0,
    }


def _run_case(*, vector_count: int, dimensions: int, query_count: int,
              neighbors: int, ef_values: tuple[int, ...], seed: int) -> dict[str, object]:
    try:
        import hnswlib
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "install benchmark dependencies with: pip install numpy hnswlib"
        ) from exc

    rng = np.random.default_rng(seed + vector_count)
    vectors = rng.standard_normal((vector_count, dimensions), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    queries = rng.standard_normal((query_count, dimensions), dtype=np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    space = EmbeddingSpace("benchmark", "sqlite-exact-vs-hnsw", "1", dimensions)
    store = SQLiteVectorStore(":memory:")
    records = [
        VectorRecord(
            document_id=f"doc-{index:08d}",
            chunk_id=f"chunk-{index:08d}",
            space=space,
            values=tuple(float(value) for value in vector),
            text=f"synthetic vector {index}",
        )
        for index, vector in enumerate(vectors)
    ]
    started = time.perf_counter()
    store.upsert_vectors(records)
    sqlite_build_seconds = time.perf_counter() - started
    del records

    exact_ids: list[list[int]] = []
    exact_latencies: list[float] = []
    store.search_vectors(queries[0].tolist(), space=space, limit=neighbors)
    for query in queries:
        started = time.perf_counter()
        results = store.search_vectors(query.tolist(), space=space, limit=neighbors)
        exact_latencies.append(time.perf_counter() - started)
        exact_ids.append([int(result.chunk_id.removeprefix("chunk-")) for result in results])

    index = hnswlib.Index(space="cosine", dim=dimensions)
    index.init_index(
        max_elements=vector_count, M=16, ef_construction=200, random_seed=seed,
    )
    started = time.perf_counter()
    index.add_items(vectors, ids=np.arange(vector_count, dtype=np.int64), num_threads=1)
    hnsw_build_seconds = time.perf_counter() - started
    index.set_num_threads(1)

    hnsw_results = []
    for ef in ef_values:
        index.set_ef(max(ef, neighbors))
        # Warm up native code paths outside the measured query sample.
        index.knn_query(queries[:1], k=neighbors, num_threads=1)
        latencies = []
        recalls = []
        for query_index, query in enumerate(queries):
            started = time.perf_counter()
            labels, _ = index.knn_query(query.reshape(1, -1), k=neighbors, num_threads=1)
            latencies.append(time.perf_counter() - started)
            returned = set(int(value) for value in labels[0])
            recalls.append(len(returned.intersection(exact_ids[query_index])) / neighbors)
        hnsw_results.append({
            "ef_search": max(ef, neighbors),
            **_latency_summary(latencies),
            "recall_at_k": round(statistics.fmean(recalls), 6),
        })

    with tempfile.TemporaryDirectory() as directory:
        index_path = Path(directory) / "hnsw.index"
        index.save_index(str(index_path))
        hnsw_index_bytes = index_path.stat().st_size
    page_count = store._connection.execute("PRAGMA page_count").fetchone()[0]
    page_size = store._connection.execute("PRAGMA page_size").fetchone()[0]
    sqlite_storage_bytes = int(page_count) * int(page_size)
    store.close()

    exact_summary = _latency_summary(exact_latencies)
    return {
        "vector_count": vector_count,
        "dimensions": dimensions,
        "query_count": query_count,
        "k": neighbors,
        "sqlite_exact": {
            "build_seconds": round(sqlite_build_seconds, 6),
            **exact_summary,
            "storage_bytes": sqlite_storage_bytes,
        },
        "hnsw": {
            "build_seconds": round(hnsw_build_seconds, 6),
            "serialized_index_bytes": hnsw_index_bytes,
            "results_by_ef": hnsw_results,
        },
        "estimated_raw_vector_bytes_float32": vector_count * dimensions * 4,
    }


def run_benchmark(args: argparse.Namespace) -> dict[str, object]:
    vector_counts = parse_int_list(
        args.vector_counts, name="vector_counts", minimum=100, maximum=100000,
    )
    ef_values = parse_int_list(args.ef_values, name="ef_values", minimum=1, maximum=100000)
    if isinstance(args.dimensions, bool) or not isinstance(args.dimensions, int) or not 2 <= args.dimensions <= 4096:
        raise ValueError("dimensions must be an integer from 2 to 4096")
    if isinstance(args.queries, bool) or not isinstance(args.queries, int) or not 5 <= args.queries <= 1000:
        raise ValueError("queries must be an integer from 5 to 1000")
    if isinstance(args.k, bool) or not isinstance(args.k, int) or not 1 <= args.k <= 1000:
        raise ValueError("k must be an integer from 1 to 1000")
    if any(args.k > count for count in vector_counts):
        raise ValueError("k cannot exceed any vector_count")
    if isinstance(args.seed, bool) or not isinstance(args.seed, int) or args.seed < 0:
        raise ValueError("seed must be a non-negative integer")
    return {
        "benchmark": "sqlite-exact-vs-hnsw",
        "synthetic": True,
        "distance": "cosine",
        "hnsw_parameters": {"M": 16, "ef_construction": 200, "ef_values": ef_values},
        "results": [
            _run_case(
                vector_count=count, dimensions=args.dimensions, query_count=args.queries,
                neighbors=args.k, ef_values=ef_values, seed=args.seed,
            )
            for count in vector_counts
        ],
        "limitations": [
            "Synthetic normalized Gaussian vectors; embedding distributions and metadata filters may change recall.",
            "Exact SQLite search is the ground-truth reference; HNSW results are approximate.",
            "HNSW serialized index size is reported, not total process RSS or peak native allocator usage.",
            "Index build time excludes vector generation and SQLite persistence setup.",
            "This benchmark evaluates search/index tradeoffs only; it does not implement crash-safe SQLite/HNSW dual-store persistence.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vector-counts", default="1000,5000,10000")
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--ef-values", default="32,64,128")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        report = run_benchmark(args)
    except (ValueError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
