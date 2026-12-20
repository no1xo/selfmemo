"""Compare SQLite full-sort exact search with the bounded-heap implementation."""
from __future__ import annotations

import argparse
import json
import random
import time
import tracemalloc

from selfmemo import EmbeddingSpace, SQLiteVectorStore, VectorRecord
from selfmemo.vector_store import SearchResult, _cosine_similarity


def parse_int_list(value: str, *, minimum: int) -> list[int]:
    parts = value.split(",")
    if not parts or any(not part.strip() for part in parts):
        raise argparse.ArgumentTypeError("expected a comma-separated integer list")
    try:
        values = [int(part) for part in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("values must be integers") from exc
    if any(item < minimum for item in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(f"values must be unique and >= {minimum}")
    return values


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * fraction))))
    return ordered[index]


def full_sort_search(store: SQLiteVectorStore, query: tuple[float, ...], *,
                     space: EmbeddingSpace, limit: int) -> list[SearchResult]:
    rows = store._connection.execute(
        """SELECT document_id, chunk_id, vector_json, metadata_json, text FROM vectors
           WHERE provider=? AND model=? AND version=? AND dimensions=?""",
        (space.provider, space.model, space.version, space.dimensions),
    ).fetchall()
    ranked = [
        (_cosine_similarity(query, json.loads(row["vector_json"])), row)
        for row in rows
    ]
    ranked.sort(key=lambda item: (-item[0], item[1]["chunk_id"]))
    return [
        SearchResult(
            document_id=row["document_id"],
            chunk_id=row["chunk_id"],
            text=row["text"],
            score=score,
            metadata=json.loads(row["metadata_json"]),
            source="sqlite-vector",
        )
        for score, row in ranked[:limit]
    ]

def measure_peak_bytes(function) -> int:
    tracemalloc.start()
    try:
        function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def run_case(vector_count: int, dimensions: int, query_count: int, k: int) -> dict[str, object]:
    rng = random.Random(20261220 + vector_count + dimensions)
    space = EmbeddingSpace("benchmark", "sqlite-topk", "1", dimensions)
    store = SQLiteVectorStore()
    try:
        records = []
        for index in range(vector_count):
            values = tuple(rng.uniform(-1.0, 1.0) for _ in range(dimensions))
            records.append(VectorRecord("doc", f"chunk-{index:08d}", space, values))
        started = time.perf_counter()
        store.upsert_vectors(records)
        build_seconds = time.perf_counter() - started
        queries = [
            tuple(rng.uniform(-1.0, 1.0) for _ in range(dimensions))
            for _ in range(query_count)
        ]

        # Warm both code paths before collecting latency samples.
        expected = [item.chunk_id for item in full_sort_search(store, queries[0], space=space, limit=k)]
        actual = [item.chunk_id for item in store.search_vectors(queries[0], space=space, limit=k)]
        if actual != expected:
            raise AssertionError("heap top-k differs from full-sort exact results")

        baseline_ms: list[float] = []
        heap_ms: list[float] = []
        exact_matches = 0
        for query in queries:
            start = time.perf_counter_ns()
            baseline = [item.chunk_id for item in full_sort_search(store, query, space=space, limit=k)]
            baseline_ms.append((time.perf_counter_ns() - start) / 1_000_000)
            start = time.perf_counter_ns()
            heap = [item.chunk_id for item in store.search_vectors(query, space=space, limit=k)]
            heap_ms.append((time.perf_counter_ns() - start) / 1_000_000)
            exact_matches += baseline == heap

        baseline_peak = measure_peak_bytes(
            lambda: full_sort_search(store, queries[0], space=space, limit=k)
        )
        heap_peak = measure_peak_bytes(
            lambda: store.search_vectors(queries[0], space=space, limit=k)
        )
        baseline_p50 = percentile(baseline_ms, 0.50)
        heap_p50 = percentile(heap_ms, 0.50)
        return {
            "vector_count": vector_count,
            "dimensions": dimensions,
            "query_count": query_count,
            "k": k,
            "sqlite_build_seconds": build_seconds,
            "exact_matches": exact_matches,
            "baseline_full_sort": {
                "p50_ms": baseline_p50,
                "p95_ms": percentile(baseline_ms, 0.95),
                "p99_ms": percentile(baseline_ms, 0.99),
                "peak_traced_bytes": baseline_peak,
            },
            "bounded_heap": {
                "p50_ms": heap_p50,
                "p95_ms": percentile(heap_ms, 0.95),
                "p99_ms": percentile(heap_ms, 0.99),
                "peak_traced_bytes": heap_peak,
                "p50_speedup_vs_full_sort": baseline_p50 / heap_p50 if heap_p50 else None,
            },
        }
    finally:
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vector-counts", type=lambda value: parse_int_list(value, minimum=1),
                        default=[1000, 5000, 10000])
    parser.add_argument("--dimensions", type=int, default=64)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    if args.dimensions < 1 or args.queries < 1 or args.k < 1:
        parser.error("dimensions, queries, and k must be positive")
    if max(args.vector_counts) * args.dimensions > 10_000_000:
        parser.error("vector-counts * dimensions exceeds the 10,000,000 element safety bound")
    if args.queries * args.dimensions > 4_000_000:
        parser.error("queries * dimensions exceeds the 4,000,000 element safety bound")
    results = [
        run_case(count, args.dimensions, args.queries, min(args.k, count))
        for count in args.vector_counts
    ]
    print(json.dumps({
        "benchmark": "sqlite-exact-full-sort-vs-bounded-heap",
        "ranking": "cosine-descending_then_chunk_id-ascending",
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
