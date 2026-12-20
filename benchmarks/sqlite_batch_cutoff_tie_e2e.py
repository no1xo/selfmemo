#!/usr/bin/env python3
"""End-to-end SQLite batch retrieval benchmark for exact cutoff candidate selection.

The candidate is installed only as a single-threaded benchmark monkeypatch. It
reuses argpartition's k indices when exactly k rows meet the cutoff, and falls
back to the production full candidate scan when cutoff ties expand the set.
No production code or defaults are changed.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from selfmemo import EmbeddingSpace, SQLiteVectorStore, VectorRecord


def summary(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    return {
        "p50_ms": round(statistics.median(samples) * 1000, 4),
        "p95_ms": round(ordered[min(len(ordered) - 1, math.ceil(len(ordered) * .95) - 1)] * 1000, 4),
        "mean_ms": round(statistics.mean(samples) * 1000, 4),
    }


def records(matrix: np.ndarray, space: EmbeddingSpace):
    for start in range(0, len(matrix), 500):
        yield [
            VectorRecord(
                document_id=f"doc-{index:08d}",
                chunk_id=f"chunk-{index:08d}",
                space=space,
                values=tuple(float(value) for value in matrix[index]),
                metadata={"ordinal": index},
                text=f"synthetic text {index}",
            )
            for index in range(start, min(start + 500, len(matrix)))
        ]


@contextmanager
def count_first_candidate_selection():
    """Benchmark-only interception of the exact production NumPy call sequence."""
    original_argpartition = np.argpartition
    original_flatnonzero = np.flatnonzero
    state = {"partial": None, "fast_path_queries": 0, "tie_fallback_queries": 0}

    def tracked_argpartition(values, kth, *args, **kwargs):
        partial = original_argpartition(values, kth, *args, **kwargs)
        take = len(values) - int(kth)
        state["partial"] = np.asarray(partial[-take:]).copy()
        return partial

    def count_first_flatnonzero(mask):
        partial = state["partial"]
        state["partial"] = None
        if partial is not None and int(np.count_nonzero(mask)) == len(partial):
            state["fast_path_queries"] += 1
            return partial
        state["tie_fallback_queries"] += 1
        return original_flatnonzero(mask)

    np.argpartition = tracked_argpartition
    np.flatnonzero = count_first_flatnonzero
    try:
        yield state
    finally:
        np.argpartition = original_argpartition
        np.flatnonzero = original_flatnonzero


def assert_exact(expected, actual, label: str):
    assert len(expected) == len(actual), f"{label}: query count differs"
    for query_index, (left, right) in enumerate(zip(expected, actual)):
        left_ids = [item.chunk_id for item in left]
        right_ids = [item.chunk_id for item in right]
        assert left_ids == right_ids, f"{label}: IDs differ at query {query_index}"
        for a, b in zip(left, right):
            assert a.score == b.score, f"{label}: score differs for {a.chunk_id}"


def run_case(count: int, dimensions: int, queries_count: int, repeats: int, seed: int, k: int):
    rng = np.random.default_rng(seed + count)
    vectors = rng.standard_normal((count, dimensions), dtype=np.float64)
    query_matrix = rng.standard_normal((queries_count, dimensions), dtype=np.float64)
    query_tuples = [tuple(float(value) for value in query) for query in query_matrix]
    space = EmbeddingSpace("benchmark", f"cutoff-e2e-{count}", "1", dimensions)

    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "vectors.sqlite"
        with SQLiteVectorStore(database) as writer:
            for batch in records(vectors, space):
                writer.upsert_vectors(batch)

        store = SQLiteVectorStore(database, numpy_cache_max_bytes=512 * 1024 * 1024)
        try:
            store.search_vectors(query_tuples[0], space=space, limit=k)
            expected = store.search_vectors_batch(query_tuples, space=space, limit=k)

            with count_first_candidate_selection() as state:
                candidate_check = store.search_vectors_batch(query_tuples, space=space, limit=k)
            assert_exact(expected, candidate_check, "candidate correctness")
            assert state["fast_path_queries"] == queries_count
            assert state["tie_fallback_queries"] == 0

            baseline_samples: list[float] = []
            candidate_samples: list[float] = []
            total_fast_path = 0
            total_fallback = 0
            for repeat in range(repeats):
                if repeat % 2 == 0:
                    started = time.perf_counter()
                    baseline_result = store.search_vectors_batch(query_tuples, space=space, limit=k)
                    baseline_samples.append(time.perf_counter() - started)

                    started = time.perf_counter()
                    with count_first_candidate_selection() as measured:
                        candidate_result = store.search_vectors_batch(query_tuples, space=space, limit=k)
                    candidate_samples.append(time.perf_counter() - started)
                else:
                    started = time.perf_counter()
                    with count_first_candidate_selection() as measured:
                        candidate_result = store.search_vectors_batch(query_tuples, space=space, limit=k)
                    candidate_samples.append(time.perf_counter() - started)

                    started = time.perf_counter()
                    baseline_result = store.search_vectors_batch(query_tuples, space=space, limit=k)
                    baseline_samples.append(time.perf_counter() - started)

                assert_exact(baseline_result, candidate_result, f"repeat {repeat}")
                total_fast_path += measured["fast_path_queries"]
                total_fallback += measured["tie_fallback_queries"]

            baseline = summary(baseline_samples)
            candidate = summary(candidate_samples)
            return {
                "vectors": count,
                "dimensions": dimensions,
                "queries": queries_count,
                "k": k,
                "baseline_production_path": baseline,
                "candidate_count_first_path": candidate,
                "end_to_end_speedup_p50": round(
                    baseline["p50_ms"] / max(candidate["p50_ms"], 1e-9), 4
                ),
                "candidate_fast_path_queries": total_fast_path,
                "candidate_tie_fallback_queries": total_fallback,
                "exact_ids_and_scores_match": True,
            }
        finally:
            store.close()


def validate_tie_fallback(dimensions: int, k: int):
    query = np.zeros(dimensions, dtype=np.float64)
    query[0] = 1.0
    values = np.ones(257, dtype=np.float64)
    vectors = np.zeros((len(values), dimensions), dtype=np.float64)
    vectors[:, 0] = values
    vectors[:, 1] = 0.0
    space = EmbeddingSpace("benchmark", "cutoff-e2e-duplicate-ties", "1", dimensions)

    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "ties.sqlite"
        with SQLiteVectorStore(database) as writer:
            for batch in records(vectors, space):
                writer.upsert_vectors(batch)
        store = SQLiteVectorStore(database, numpy_cache_max_bytes=16 * 1024 * 1024)
        try:
            queries = [tuple(float(value) for value in query)]
            expected = store.search_vectors_batch(queries, space=space, limit=k)
            with count_first_candidate_selection() as state:
                actual = store.search_vectors_batch(queries, space=space, limit=k)
            assert_exact(expected, actual, "duplicate cutoff tie")
            assert state["tie_fallback_queries"] == 1
            assert state["fast_path_queries"] == 0
            return {
                "exact_ids_and_scores_match": True,
                "duplicate_cutoff_forced_fallback": True,
                "deterministic_chunk_id_order": [
                    item.chunk_id for item in actual[0]
                ] == [f"chunk-{index:08d}" for index in range(k)],
            }
        finally:
            store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", default="1000,5000,10000")
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=154)
    args = parser.parse_args()
    counts = [int(value) for value in args.counts.split(",")]
    if (
        not counts or any(value <= 0 for value in counts)
        or min(args.dimensions, args.queries, args.repeats, args.k) <= 0
        or len(set(counts)) != len(counts)
        or max(counts) * args.dimensions > 10_000_000
        or args.queries * args.dimensions > 1_000_000
    ):
        parser.error("counts, dimensions, queries, repeats and k must be positive and within safety bounds")

    report = {
        "benchmark": "sqlite-batch-cutoff-tie-e2e",
        "synthetic": True,
        "seed": args.seed,
        "methodology": [
            "Both variants call the public SQLiteVectorStore.search_vectors_batch API over the same warm SQLite snapshot.",
            "The candidate intercepts only NumPy argpartition/flatnonzero in a single-threaded benchmark process; when exactly k values meet the cutoff it reuses argpartition indices, otherwise it falls back to the original full scan.",
            "Measurements include score computation, cutoff selection, SQL hydration, metadata decoding and SearchResult construction.",
            "Measurement order alternates between baseline and candidate to reduce systematic order bias.",
            "No production code, dependencies or defaults are changed.",
        ],
        "duplicate_tie_validation": validate_tie_fallback(args.dimensions, args.k),
        "results": [
            run_case(count, args.dimensions, args.queries, args.repeats, args.seed, args.k)
            for count in counts
        ],
        "limitations": [
            "Synthetic Gaussian vectors and constructed duplicate ties; production score distributions may differ.",
            "The benchmark-only NumPy monkeypatch is single-threaded and must not be used in application code.",
            "Results measure one local SQLite/NumPy configuration and do not establish production workload performance.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
